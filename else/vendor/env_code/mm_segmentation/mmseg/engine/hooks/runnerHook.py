# hooks/progress_hook.py
from mmengine.hooks import Hook
from mmengine.runner import Runner
from opencd.registry import HOOKS


@HOOKS.register_module()
class ProgressHook(Hook):

    def before_train_iter(self, runner: Runner, batch_idx: int, data_batch=None):
        hub = runner.message_hub
        hub.update_info('cur_iter', runner.iter)
        hub.update_info('max_iters', runner.max_iters)

    def before_train_epoch(self, runner: Runner):
        hub = runner.message_hub
        hub.update_info('cur_epoch', runner.epoch)
        hub.update_info('max_epochs', runner.max_epochs)

    # def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
    #     if 'decode.kl_weight' in outputs:
    #         runner.message_hub.update_scalar(
    #             'kl_weight',
    #             float(outputs['decode.kl_weight'].item())
    #         )