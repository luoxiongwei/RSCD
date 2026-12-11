"""Strict checkpoint evaluation on labeled HT val tiles, without SCNP at inference."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
paths=('scripts/eval/_wos_patch','src','project_code','else/vendor/python','else/vendor/env_code/mm_segmentation','else/vendor/env_code/opencd','else/vendor/env_code/mmpretain')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/fsf.py')
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--cuda-devices',default='0')
    p.add_argument('--launcher',choices=['none'],default='none');p.add_argument('--nproc-per-node',type=int,choices=[1],default=1)
    p.add_argument('--loss-epoch',type=int,default=None,help='override checkpoint epoch only for scheduled val_loss')
    a=p.parse_args()
    if not a.cuda_devices.isdigit():p.error('Select one physical GPU')
    if os.environ.get('_RSCD_PACKAGE_EVAL') != str(ROOT):
        env=os.environ.copy();env.update(_RSCD_PACKAGE_EVAL=str(ROOT),CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=a.cuda_devices)
        env['PYTHONPATH']=os.pathsep.join(str(ROOT/v) for v in paths)
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    for part in ('val/A','val/B','val/label'):
        if not (a.input_root/part).is_dir():p.error('Missing '+part)
    if not a.checkpoint.is_file():p.error('Checkpoint missing')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Selected CUDA device unavailable')
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.hooks import Hook
    from modules.metrics.validation_loss import ValidationLossRecordingMixin
    import opencd.datasets,opencd.models,mmseg.models
    class Record(ValidationLossRecordingMixin,Hook):
        def after_val_epoch(self,runner,metrics=None):self.record_validation_summary(runner,metrics)
    cfg=Config.fromfile(str(a.config.resolve()))
    cfg.model.backbone.pretrained=None;cfg.work_dir=str(a.output_root.resolve());cfg.launcher='none';cfg.load_from=None;cfg.resume=False
    cfg.train_cfg=None;cfg.train_dataloader=None;cfg.optim_wrapper=None;cfg.param_scheduler=None;cfg.custom_hooks=[]
    cfg.default_hooks.pop('checkpoint',None);cfg.default_hooks.pop('visualization',None)
    cfg.val_dataloader.dataset.data_root=str(a.input_root.resolve());cfg.val_dataloader.batch_size=4
    cfg.val_dataloader.num_workers=2;cfg.val_dataloader.persistent_workers=False
    cfg.env_cfg.cudnn_benchmark=False
    if a.output_root.exists() and any(a.output_root.iterdir()):p.error('Output must be empty or new')
    a.output_root.mkdir(parents=True,exist_ok=True)
    runner=Runner.from_cfg(cfg);ckpt=runner.load_checkpoint(str(a.checkpoint.resolve()),strict=True)
    epoch=a.loss_epoch if a.loss_epoch is not None else int(ckpt.get('meta',{}).get('epoch',200))
    runner.message_hub.update_info('epoch', max(epoch - 1, 0))
    runner.message_hub.update_info('cur_iter',epoch*199);runner.message_hub.update_info('max_iters',200*199)
    runner.register_hook(Record(),priority='NORMAL');metrics=runner.val()
    (a.output_root/'metrics_summary.json').write_text(json.dumps({k:float(v) for k,v in metrics.items()},indent=2))
    print('METRICS_SUMMARY',metrics)
if __name__=='__main__':main()
