"""Restore early-stop state and complete the validation interrupted by restart."""
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class R0ResumeValidationHook(Hook):
    # CheckpointHook prepares its file backend in before_train at VERY_LOW.
    # Replayed validation must happen after that preparation.
    priority = 'LOWEST'

    def before_train(self, runner):
        if runner.epoch == 0:
            return
        matches = [hook for hook in runner.hooks
                   if hook.__class__.__name__ in ('R0EarlyStoppingHook', 'AnyIoUEarlyStoppingHook')]
        if len(matches) != 1:
            raise RuntimeError('expected exactly one RSCD early-stop hook')
        early = matches[0]
        if early.__class__.__name__ == 'AnyIoUEarlyStoppingHook':
            early.restore_state(runner)
            boundary = [int(runner.epoch), int(runner.iter)]
            if early.last_validation == boundary:
                runner.logger.info('RESUME_VALIDATION_ALREADY_COMPLETE epoch=%d', runner.epoch)
                return
            self._replay_boundary(runner)
            return
        hub = runner.message_hub
        best = hub.get_info('r0_early_stop_best')
        bad = hub.get_info('r0_early_stop_bad_epochs')
        monitor = hub.get_info('r0_early_stop_monitor')
        if best is None and runner.epoch <= runner.train_loop.val_interval:
            runner.logger.info('RESUME before first completed validation')
        elif best is None or bad is None or monitor != early.monitor:
            raise RuntimeError('checkpoint lacks matching early-stop state')
        else:
            early.best, early.bad_epochs = float(best), int(bad)
            runner.logger.info('RESTORED early-stop monitor=%s best=%.6f bad=%d/%d',
                               early.monitor, early.best, early.bad_epochs, early.patience)
        self._replay_boundary(runner)

    def _replay_boundary(self, runner):
        # Epoch checkpoints are saved before the corresponding val loop.
        # On a validation boundary, replay that validation before the next epoch.
        if runner.epoch and runner.epoch % runner.train_loop.val_interval == 0:
            runner.logger.info('RESUME_REPLAY_VALIDATION epoch=%d', runner.epoch)
            hub = runner.message_hub
            saved_epoch = hub.get_info('epoch')
            # RuntimeInfoHook.before_train has already announced the next
            # zero-based training epoch. Replay the just-completed epoch.
            hub.update_info('epoch', runner.epoch - 1)
            try:
                runner.val_loop.run()
            finally:
                hub.update_info('epoch', saved_epoch)
            runner.logger.info('RESUME_REPLAY_VALIDATION_COMPLETE epoch=%d', runner.epoch)
