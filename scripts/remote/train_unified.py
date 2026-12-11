#!/usr/bin/env python3
"""Unified RSCD launcher; default local batch32 and stable GPU discovery."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = 'configs/fsf.py'
DEFAULT_RESUME_CONFIG = 'configs/fsf_resume.py'
DATA = DEFAULT_ROOT / 'datasets/ht_illegal'
PRETRAIN = DEFAULT_ROOT / 'weights/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth'
LOCAL_BATCH = 32
HT_VAL_BATCH = 8
BASE_GPUS = 2
PATHS = ('scripts/eval/_wos_patch', 'src', 'project_code', 'else/vendor/python',
         'else/vendor/env_code/mm_segmentation', 'else/vendor/env_code/opencd',
         'else/vendor/env_code/mmpretain')
EARLY_STOP_POLICY = 'any_three_iou_v1'
EARLY_STOP_METRICS = ['mIoU', 'changed_pixel_IoU', 'changed_image_IoU']


def configure_any_iou_early_stop(hooks):
    """Replace the scalar hook once; retain other hooks and their ordering."""
    configured = []
    found = 0
    for hook in hooks:
        if hook.get('type') in ('R0EarlyStoppingHook', 'AnyIoUEarlyStoppingHook'):
            found += 1
            replacement = dict(type='AnyIoUEarlyStoppingHook', patience=5, min_delta=0.0)
            if 'priority' in hook:
                replacement['priority'] = hook['priority']
            if hook.get('type') == 'AnyIoUEarlyStoppingHook' and 'min_stop_epoch' in hook:
                replacement['min_stop_epoch'] = hook['min_stop_epoch']
            configured.append(replacement)
        else:
            configured.append(dict(hook))
    if found > 1:
        raise ValueError('Multiple early-stop hooks configured')
    if not found:
        configured.append(dict(type='AnyIoUEarlyStoppingHook', patience=5, min_delta=0.0))
    return configured

def sample_gpus():
    cmd = ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
           '--format=csv,noheader,nounits']
    result = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=15)
    cards = {}
    for line in result.stdout.strip().splitlines():
        fields = [v.strip() for v in line.split(',')]
        if len(fields) != 4 or not fields[0].isdigit():
            raise RuntimeError('Unexpected nvidia-smi output: ' + line)
        index, uuid, memory, util = fields
        cards[index] = {'uuid': uuid, 'memory_mib': int(memory), 'util_pct': int(util)}
    if not cards: raise RuntimeError('No GPUs reported by nvidia-smi')
    return cards

def discover_gpus(checks, interval, max_memory, max_util):
    eligible = None
    reports = []
    for i in range(checks):
        cards = sample_gpus()
        available = {idx for idx, item in cards.items()
                     if item['memory_mib'] <= max_memory and item['util_pct'] <= max_util}
        eligible = available if eligible is None else eligible & available
        reports.append({'at': datetime.now().isoformat(timespec='seconds'), 'cards': cards})
        print(f'GPU check {i+1}/{checks}: {json.dumps(cards)}', flush=True)
        if i + 1 < checks: time.sleep(interval)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        allowed = set()
        first = reports[0]['cards']
        for token in (part.strip() for part in visible.split(',') if part.strip()):
            matches = [idx for idx, item in first.items() if token == idx or item['uuid'].startswith(token)]
            if len(matches) != 1:
                raise RuntimeError('Cannot map inherited CUDA_VISIBLE_DEVICES token: ' + token)
            allowed.add(matches[0])
        eligible = (eligible or set()) & allowed
    ids = sorted(eligible or (), key=int)
    if not ids: raise RuntimeError('No GPU remained available throughout the checks')
    # A physical device replaced between checks must not be treated as the same GPU.
    for idx in ids:
        if len({r['cards'][idx]['uuid'] for r in reports}) != 1:
            raise RuntimeError('GPU identity changed during checks: ' + idx)
    return ids, reports

def source_digest(root):
    digest = hashlib.sha256()
    for directory in ('configs', 'src', 'project_code', 'else/vendor', 'scripts'):
        base = root/directory
        if not base.exists():
            continue
        for path in sorted(base.rglob('*.py')):
            if '__pycache__' in path.parts:
                continue
            digest.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()

def monitor_gpus(work, ids, stop):
    with (work/'gpu_monitor.log').open('a', buffering=1) as log:
        while not stop.is_set():
            try:
                cards = sample_gpus()
                log.write(json.dumps({'at':datetime.now().isoformat(timespec='seconds'),
                                      'cards':{i:cards.get(i) for i in ids}})+'\n')
            except Exception as error:
                log.write(json.dumps({'at':datetime.now().isoformat(timespec='seconds'),
                                      'error':str(error)})+'\n')
            stop.wait(30)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--config', default=DEFAULT_CONFIG)
    p.add_argument('--resume-config', default=None)
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--pretrained', type=Path, default=PRETRAIN)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--min-gpus', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=LOCAL_BATCH,
                   help='per-GPU batch (default32); LR still scales by GPU count only')
    p.add_argument('--val-batch-size', type=int,
                   help='per-GPU validation batch; fresh whole-image HT runs default to 8')
    p.add_argument('--checks', type=int, default=3)
    p.add_argument('--check-interval', type=float, default=5)
    p.add_argument('--max-used-mib', type=int, default=100)
    p.add_argument('--max-util-pct', type=int, default=5)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke-only', action='store_true', help='run smoke training and validation, then exit')
    p.add_argument('--smoke-first', action='store_true', help='run a two-step DDP smoke test then automatically train')
    a = p.parse_args()
    if a.smoke_only and (a.smoke_first or a.resume or a.dry_run):
        p.error('--smoke-only cannot be used with --smoke-first, --resume or --dry-run')
    local_batch = a.batch_size
    if local_batch < 1: p.error('batch-size must be positive')
    if a.val_batch_size is not None and a.val_batch_size < 1:
        p.error('val-batch-size must be positive')
    if a.min_gpus < 1: p.error('min-gpus must be positive')
    if a.resume and a.smoke_first: p.error('--smoke-first supports new runs only')
    if a.checks < 2 or a.check_interval <= 0: p.error('at least two checks with positive interval required')
    if a.max_used_mib < 0 or not 0 <= a.max_util_pct <= 100: p.error('invalid GPU thresholds')
    root = a.source_root.resolve(); data = a.data_root.resolve(); weight = a.pretrained.resolve(); work = a.work_dir.resolve()
    original_config = (root/a.config).resolve()
    if not original_config.is_file(): p.error('missing config: ' + str(original_config))
    if a.resume:
        if not a.resume_config and a.config != DEFAULT_CONFIG:
            p.error('custom configurations require their matching --resume-config')
        resume_config = a.resume_config or DEFAULT_RESUME_CONFIG
        config = (root/resume_config).resolve()
        if not config.is_file(): p.error('missing resume config: ' + str(config))
        if not (work/'last_checkpoint').is_file(): p.error('resume requires last_checkpoint')
        if not (work/'run_contract.json').is_file(): p.error('resume requires run_contract.json')
    else:
        config = original_config
        if work.exists() and any(work.iterdir()): p.error('work directory must be new or empty')
    for part in ('train/A','train/B','train/label','val/A','val/B','val/label'):
        if not (data/part).is_dir(): p.error('missing dataset directory: ' + str(data/part))
    if not weight.is_file(): p.error('missing pretrained checkpoint: ' + str(weight))
    from mmengine.config import Config
    base_cfg = Config.fromfile(str(original_config), import_custom_modules=False)
    try:
        baseline_lr = float(base_cfg.optim_wrapper.optimizer.lr)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise RuntimeError('Configuration must define an optimizer learning rate') from error
    if not math.isfinite(baseline_lr) or baseline_lr <= 0:
        raise RuntimeError('Optimizer learning rate must be finite and positive')
    # New runs use the three-IoU union policy. Historical resume contracts keep
    # their original policy; a resumed new-policy run must retain it.
    old_contract = json.loads((work/'run_contract.json').read_text()) if a.resume else {}
    configured_val_batch = base_cfg.get('val_dataloader', {}).get('batch_size')
    val_batch = a.val_batch_size
    if val_batch is None:
        val_batch = old_contract.get('val_batch_size', configured_val_batch)
        whole_ht = (data == DATA.resolve()
                    and base_cfg.model.get('test_cfg', {}).get('mode', 'whole') == 'whole')
        if not a.resume and whole_ht and configured_val_batch == 1:
            val_batch = HT_VAL_BATCH
    unique_iou = not a.resume or old_contract.get('checkpoint_policy') == 'unique_three_iou_v1'
    any_iou_early_stop = not a.resume or old_contract.get('early_stopping_policy') == EARLY_STOP_POLICY
    if unique_iou and not (root/'src/modules/hooks/unique_iou_checkpoint.py').is_file():
        p.error('source snapshot lacks src/modules/hooks/unique_iou_checkpoint.py')
    if any_iou_early_stop and not (root/'src/modules/hooks/any_iou_early_stop.py').is_file():
        p.error('source snapshot lacks src/modules/hooks/any_iou_early_stop.py')
    code_hash = source_digest(root)
    ids, reports = discover_gpus(a.checks, a.check_interval, a.max_used_mib, a.max_util_pct)
    count = len(ids)
    if count < a.min_gpus: raise RuntimeError(f'Only {count} GPUs available; {a.min_gpus} required')
    factor = count / BASE_GPUS; lr = baseline_lr * factor
    if a.resume:
        previous = json.loads((work/'run_contract.json').read_text())
        # Optimizer and scheduler states restored from a checkpoint override CLI LR.
        if (len(previous.get('gpus', [])) != count or previous.get('local_batch') != local_batch
            or previous.get('base_lr') is None or abs(float(previous['base_lr'])-lr) > 1e-12
            or previous.get('config_sha256') != hashlib.sha256(original_config.read_bytes()).hexdigest()
            or previous.get('source_sha256') != code_hash or previous.get('source_root') != str(root)
            or previous.get('dataset') != str(data) or previous.get('pretrained') != str(weight)):
            p.error('checkpoint contract differs in GPU count, LR or source config; start a new run')
    opts = [f'train_dataloader.dataset.data_root={data}', f'val_dataloader.dataset.data_root={data}',
            f'test_dataloader.dataset.data_root={data}', f'train_dataloader.batch_size={local_batch}',
            'optim_wrapper.type=AmpOptimWrapper', 'optim_wrapper.loss_scale=dynamic',
            f'optim_wrapper.optimizer.lr={lr:.12g}', f'model.backbone.pretrained={weight}', 'load_from=None']
    if val_batch is not None:
        opts.append(f'val_dataloader.batch_size={val_batch}')
    runtime_text = None
    execution_config = config
    if unique_iou:
        selected_cfg = Config.fromfile(str(config), import_custom_modules=False)
        imports = list(selected_cfg.get('custom_imports', {}).get('imports', []))
        module = 'modules.hooks.unique_iou_checkpoint'
        if module not in imports: imports.append(module)
        if any_iou_early_stop:
            if 'modules.hooks.any_iou_early_stop' not in imports:
                imports.append('modules.hooks.any_iou_early_stop')
        if a.resume:
            if not any((root/rel/'r0_resume_validation.py').is_file()
                       for rel in ('src','project_code')):
                p.error('source snapshot lacks r0_resume_validation.py')
            if 'r0_resume_validation' not in imports:
                imports.append('r0_resume_validation')
        # OpenCD imports Config.custom_imports BEFORE merging CLI options.
        # Put the import in a real config, not only in --cfg-options.
        execution_config = work/'runtime_checkpoint_policy.py'
        runtime_text = (f'_base_ = {[str(config)]!r}\n'
                        f'custom_imports = dict(imports={imports!r}, allow_failed_imports=False)\n'
                        "default_hooks = dict(checkpoint=dict(type='UniqueIoUCheckpointHook', "
                        "save_best=['mIoU','changed_image_IoU','changed_pixel_IoU'], rule='greater'))\n")
        hooks = (configure_any_iou_early_stop(selected_cfg.get('custom_hooks', []))
                 if any_iou_early_stop else list(selected_cfg.get('custom_hooks', [])))
        if a.resume:
            replay = [h for h in hooks if h.get('type') == 'R0ResumeValidationHook']
            if len(replay) > 1:
                p.error('multiple resume-validation hooks configured')
            if not replay:
                hooks.append(dict(type='R0ResumeValidationHook'))
        if any_iou_early_stop or a.resume:
            runtime_text += f'custom_hooks = {hooks!r}\n'
        # MMEngine smooths keys containing "loss" by default. Validation
        # objectives must display this epoch, matching validation_summary.jsonl.
        log_cfg = dict(selected_cfg.get('log_processor', {}))
        custom = [dict(c) for c in log_cfg.get('custom_cfg', [])
                  if c.get('data_src') not in ('val_loss','val_region_loss')]
        custom += [dict(data_src=k, method_name='mean', window_size=1)
                   for k in ('val_loss','val_region_loss')]
        log_cfg['custom_cfg'] = custom
        runtime_text += f'log_processor = {log_cfg!r}\n'
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={count}', str(root/'project_code/scripts/train.py'), str(execution_config),
           '--launcher', 'pytorch', '--work-dir', str(work)]
    if a.resume: cmd.append('--resume')
    cmd.extend(['--cfg-options', *opts])
    env = os.environ.copy()
    # The project's trusted legacy RVSA/runner .pth files contain NumPy
    # metadata, which PyTorch >=2.6 no longer loads with weights_only=True.
    env.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    env['PYTHONPATH'] = os.pathsep.join(str(root/x) for x in PATHS)
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = ','.join(ids)
    manifest = {'gpus':ids, 'local_batch':local_batch, 'effective_batch':count*local_batch,
                'val_batch_size': val_batch,
                'early_stopping_policy':EARLY_STOP_POLICY if any_iou_early_stop else old_contract.get('early_stopping_policy','legacy_scalar'),
                'early_stopping_metrics':EARLY_STOP_METRICS if any_iou_early_stop else ['mIoU'],
                'checkpoint_policy':'unique_three_iou_v1' if unique_iou else old_contract.get('checkpoint_policy','legacy'),
                'runtime_config':str(execution_config),
                'reference_gpus':BASE_GPUS, 'reference_lr':baseline_lr, 'lr_factor':factor, 'base_lr':lr,
                'config':str(original_config), 'config_sha256':hashlib.sha256(original_config.read_bytes()).hexdigest(),
                'source_root':str(root), 'source_sha256':code_hash, 'dataset':str(data), 'pretrained':str(weight),
                'gpu_checks':reports, 'command':cmd}
    print(json.dumps(manifest, indent=2), flush=True)
    print('NOTE: LR is linear scaling from two GPUs. Global batch differs across GPU counts.', flush=True)
    if a.dry_run: return 0
    if runtime_text is not None:
        work.mkdir(parents=True, exist_ok=True)
        execution_config.write_text(runtime_text, encoding='utf-8')
    if a.smoke_first or a.smoke_only:
        if a.resume:
            p.error('--smoke-first supports new runs only')
        smoke_work = work.parent / (work.name + '_smoke')
        if smoke_work.exists() and any(smoke_work.iterdir()):
            p.error('smoke directory must be new or empty: ' + str(smoke_work))
        smoke_work.mkdir(parents=True, exist_ok=True)
        smoke_opts = [*opts, f'train_dataloader.dataset.indices={2 * count * local_batch}',
                      f'val_dataloader.dataset.indices={2 * count}',
                      'train_dataloader.num_workers=2', 'train_cfg.max_epochs=1',
                      'train_cfg.val_interval=1', 'default_hooks.logger.interval=1',
                      'default_hooks.checkpoint.interval=1000',
                      'default_hooks.checkpoint.save_last=False']
        smoke_cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                     f'--nproc_per_node={count}', str(root/'project_code/scripts/train.py'), str(execution_config),
                     '--launcher', 'pytorch', '--work-dir', str(smoke_work), '--cfg-options', *smoke_opts]
        print('SMOKE_START', str(smoke_work), flush=True)
        with (smoke_work/'smoke.log').open('w') as log:
            smoke_result = subprocess.run(smoke_cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        print('SMOKE_EXIT_CODE=', smoke_result.returncode, flush=True)
        if smoke_result.returncode:
            raise RuntimeError('Smoke test failed; see ' + str(smoke_work/'smoke.log'))
        if a.smoke_only:
            return 0

    # Recheck immediately before launch; availability is not a reservation.
    final = sample_gpus()
    if any(i not in final or final[i]['uuid'] != reports[-1]['cards'][i]['uuid']
           or final[i]['memory_mib'] > a.max_used_mib or final[i]['util_pct'] > a.max_util_pct for i in ids):
        raise RuntimeError('GPU became unavailable after preflight; no training launched')
    work.mkdir(parents=True, exist_ok=True)
    if not a.resume: (work/'run_contract.json').write_text(json.dumps(manifest, indent=2)+'\n')
    stop = threading.Event()
    observer = threading.Thread(target=monitor_gpus, args=(work, ids, stop), daemon=True)
    observer.start()
    try:
        result = subprocess.run(cmd, cwd=root, env=env)
        print('TRAIN_EXIT_CODE=', result.returncode, flush=True)
        return result.returncode
    finally:
        stop.set(); observer.join(timeout=20)

if __name__ == '__main__':
    sys.exit(main())
