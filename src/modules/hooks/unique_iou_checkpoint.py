"""Keep the union of three IoU winners, saving each winning epoch once."""
import copy
import json
import math
from pathlib import Path
import re

from mmengine.dist import is_main_process
from mmengine.hooks import CheckpointHook, Hook
from mmengine.registry import HOOKS


IOU_METRICS = ('mIoU', 'changed_image_IoU', 'changed_pixel_IoU')
STATE_KEY = 'rscd_unique_iou_bests'


@HOOKS.register_module()
class RestoreEarlyStopStateHook(Hook):
    """Restore the existing R0 hook's persisted state on resume."""
    def before_train(self, runner):
        info = runner.message_hub.runtime_info
        if 'r0_early_stop_best' not in info:
            return
        for hook in getattr(runner, 'hooks', ()):
            if type(hook).__name__ == 'R0EarlyStoppingHook':
                if info.get('r0_early_stop_monitor') != hook.monitor:
                    raise ValueError('Resumed early-stop monitor differs')
                hook.best = float(info['r0_early_stop_best'])
                hook.bad_epochs = int(info['r0_early_stop_bad_epochs'])
                runner.logger.info('Restored early stop best=%s bad=%s/%s',
                                   hook.best, hook.bad_epochs, hook.patience)


@HOOKS.register_module()
class UniqueIoUCheckpointHook(CheckpointHook):
    """Local, epoch-based training: rolling resume files + 1..3 best files.

    Scores use strict improvement (ties keep the earlier winner). Native
    periodic checkpoints retain optimizer/scheduler and MessageHub state.
    Best files contain weights and metadata, without optimizer/scheduler.
    """
    def __init__(self, save_best=IOU_METRICS, rule='greater',
                 cleanup_completed=True, **kwargs):
        if tuple(save_best) != IOU_METRICS or rule != 'greater':
            raise ValueError('Use the three configured IoUs with rule=greater')
        if not kwargs.get('by_epoch', True):
            raise ValueError('UniqueIoUCheckpointHook requires epoch training')
        if kwargs.get('published_keys') is not None:
            raise ValueError('Publishing extra weight copies is not supported')
        kwargs.setdefault('max_keep_ckpts', 3)
        if kwargs['max_keep_ckpts'] < 1:
            raise ValueError('Keep at least one rolling checkpoint for interruption recovery')
        super().__init__(save_best=list(IOU_METRICS), rule=rule, **kwargs)
        self.cleanup_completed = cleanup_completed
        self.bests = {}

    def before_train(self, runner):
        super().before_train(runner)
        RestoreEarlyStopStateHook().before_train(runner)
        if '://' in str(self.out_dir):
            raise ValueError('Unique IoU backups currently require local storage')
        self.bests = copy.deepcopy(runner.message_hub.get_info(STATE_KEY) or {})
        for key, entry in self.bests.items():
            if key not in IOU_METRICS or not math.isfinite(float(entry['score'])):
                raise ValueError('Invalid resumed IoU best state')
            path = self._owned_best(entry['path'])
            if is_main_process() and not path.is_file():
                raise FileNotFoundError(f'Resumed best checkpoint missing: {path}')
        self._publish_hub(runner)

    def _owned_best(self, value):
        path = Path(value).resolve()
        if (path.parent != Path(self.out_dir).resolve()
                or not re.fullmatch(r'best_epoch_\d+\.pth', path.name)):
            raise ValueError(f'Checkpoint outside owned best files: {path}')
        return path

    def _publish_hub(self, runner):
        runner.message_hub.update_info(STATE_KEY, copy.deepcopy(self.bests))
        for key, entry in self.bests.items():
            runner.message_hub.update_info(f'best_score_{key}', entry['score'])
            runner.message_hub.update_info(f'best_ckpt_{key}', entry['path'])
            self.best_ckpt_path_dict[key] = entry['path']

    def _write_index(self, completed=False):
        if not is_main_process():
            return
        destination = Path(self.out_dir) / 'best_checkpoints.json'
        payload = dict(metrics=self.bests,
                       unique_checkpoints=sorted({e['path'] for e in self.bests.values()}),
                       completed=completed)
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        temporary.replace(destination)

    def _save_best_checkpoint(self, runner, metrics):
        improved = {}
        for key in IOU_METRICS:
            value = metrics.get(key, metrics.get('val/' + key))
            if value is None or not math.isfinite(float(value)):
                runner.logger.warning('IoU checkpoint: missing/nonfinite metric %s', key)
                continue
            score = float(value)
            if key not in self.bests or score > self.bests[key]['score']:
                improved[key] = score
        if not improved:
            return
        epoch = runner.epoch  # Match MMEngine's post-epoch validation numbering.
        filename = f'best_epoch_{epoch}.pth'
        path = str(self._owned_best(Path(self.out_dir) / filename))
        old_paths = {entry['path'] for entry in self.bests.values()}
        candidate = copy.deepcopy(self.bests)
        for key, score in improved.items():
            candidate[key] = dict(score=score, epoch=epoch, path=path)
        # One write even when this epoch improves all three metrics.
        # Publish new maxima only after the corresponding weights were saved.
        temporary = Path(path).with_suffix('.pth.tmp')
        try:
            runner.save_checkpoint(
                self.out_dir, filename=temporary.name, file_client_args=self.file_client_args,
                save_optimizer=False, save_param_scheduler=False,
                meta=dict(epoch=epoch, iter=runner.iter,
                          iou_winners=copy.deepcopy(candidate)),
                by_epoch=False, backend_args=self.backend_args)
            if is_main_process():
                temporary.replace(path)
        except Exception:
            if is_main_process():
                temporary.unlink(missing_ok=True)
            raise
        self.bests = candidate
        self._publish_hub(runner)
        self._write_index()
        retained = {entry['path'] for entry in self.bests.values()}
        if is_main_process():
            for previous in old_paths - retained:
                self._owned_best(previous).unlink(missing_ok=True)
        runner.logger.info('IoU bests updated=%s; retained=%d unique checkpoints',
                           improved, len(retained))
        # Re-save latest resume state, just as native CheckpointHook does.
        if self.last_ckpt is not None:
            self._save_checkpoint_with_step(
                runner, epoch, meta=dict(epoch=epoch, iter=runner.iter))

    def after_train(self, runner):
        super().after_train(runner)
        if not self.cleanup_completed or not self.bests:
            return
        if is_main_process():
            if not all(self._owned_best(e['path']).is_file() for e in self.bests.values()):
                raise RuntimeError('Missing best weights; resume checkpoints not cleaned')
            removed = set()
            # Delete only interval files tracked by this hook, never glob the directory.
            for step in self.keep_ckpt_ids if self.max_keep_ckpts > 0 else ():
                path = (Path(self.out_dir) / self.filename_tmpl.format(step)).resolve()
                if (path.parent != Path(self.out_dir).resolve()
                        or not re.fullmatch(r'epoch_\d+\.pth', path.name)):
                    raise ValueError(f'Unexpected rolling checkpoint: {path}')
                path.unlink(missing_ok=True)
                removed.add(str(path))
            pointer = Path(runner.work_dir) / 'last_checkpoint'
            if pointer.is_file() and pointer.read_text().strip() in removed:
                pointer.unlink()
            self._write_index(completed=True)
