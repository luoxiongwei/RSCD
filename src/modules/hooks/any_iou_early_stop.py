"""Stop only after all three IoUs fail to improve for consecutive validations."""
from __future__ import annotations

import copy
import math

from mmengine.hooks import Hook
from mmengine.registry import HOOKS

from modules.metrics.validation_loss import ValidationLossRecordingMixin

MONITORS = ('mIoU', 'changed_pixel_IoU', 'changed_image_IoU')
STATE_KEY = 'rscd_any_iou_early_stop_v1'


@HOOKS.register_module()
class AnyIoUEarlyStoppingHook(ValidationLossRecordingMixin, Hook):
    """Keep independent maxima; any strict improvement resets the shared counter."""
    def __init__(self, patience=5, min_delta=0.0, min_stop_epoch=0):
        if isinstance(patience, bool) or int(patience) != patience or patience < 1:
            raise ValueError('patience must be a positive integer')
        if not math.isfinite(float(min_delta)) or min_delta < 0:
            raise ValueError('min_delta must be finite and nonnegative')
        if isinstance(min_stop_epoch, bool) or not isinstance(min_stop_epoch, int) or min_stop_epoch < 0:
            raise ValueError('min_stop_epoch must be a nonnegative integer')
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.min_stop_epoch = min_stop_epoch
        self.bests = {}
        self.bad_epochs = 0
        self.last_validation = None
        self._restored = False

    def _publish(self, runner):
        runner.message_hub.update_info(STATE_KEY, dict(
            version=1, monitors=list(MONITORS), patience=self.patience,
            min_delta=self.min_delta, min_stop_epoch=self.min_stop_epoch, bests=copy.deepcopy(self.bests),
            bad_epochs=self.bad_epochs, last_validation=self.last_validation))

    def restore_state(self, runner):
        if self._restored:
            return
        info = runner.message_hub.runtime_info
        state = info.get(STATE_KEY)
        if state is not None:
            if (state.get('version') != 1 or tuple(state['monitors']) != MONITORS
                    or state['patience'] != self.patience or state['min_delta'] != self.min_delta
                    or state.get('min_stop_epoch', 0) != self.min_stop_epoch):
                raise ValueError('Resumed three-IoU early-stop policy differs')
            self.bests = {key:float(value) for key,value in state['bests'].items()}
            if not set(self.bests).issubset(MONITORS) or not all(math.isfinite(value) for value in self.bests.values()):
                raise ValueError('Invalid resumed IoU best values')
            self.bad_epochs = int(state['bad_epochs'])
            if self.bad_epochs < 0:
                raise ValueError('Invalid resumed early-stop counter')
            self.last_validation = state.get('last_validation')
            runner.logger.info('Restored three-IoU early stop: bests=%s bad=%d/%d',
                               self.bests, self.bad_epochs, self.patience)
        else:
            # An old scalar counter cannot describe three-metric patience.
            # Import any available historical maxima, but begin its counter at 0.
            winners = info.get('rscd_unique_iou_bests') or {}
            for key in MONITORS:
                value = (winners.get(key) or {}).get('score', info.get('best_score_'+key))
                if value is None and key == info.get('r0_early_stop_monitor'):
                    value = info.get('r0_early_stop_best')
                if value is not None:
                    if not math.isfinite(float(value)):
                        raise ValueError('Invalid legacy early-stop best')
                    self.bests[key] = float(value)
            if self.bests:
                runner.logger.info('Migrated historical IoU bests=%s; new shared counter=0', self.bests)
        self._restored = True
        self._publish(runner)

    def before_train(self, runner):
        self.restore_state(runner)

    def after_val_epoch(self, runner, metrics=None):
        self.record_validation_summary(runner, metrics)
        self.restore_state(runner)
        values = {}
        for key in MONITORS:
            value = (metrics or {}).get(key, (metrics or {}).get('val/'+key))
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f'Missing/nonfinite early-stop metric: {key}')
            values[key] = float(value)
        boundary = [int(runner.epoch), int(runner.iter)]
        if boundary == self.last_validation:
            runner.logger.info('Three-IoU early stop: replayed validation %s; counter unchanged', boundary)
            return
        improved = [key for key in MONITORS
                    if key not in self.bests or values[key] > self.bests[key] + self.min_delta]
        for key in improved:
            self.bests[key] = values[key]
        self.bad_epochs = 0 if improved else self.bad_epochs + 1
        self.last_validation = boundary
        self._publish(runner)
        runner.logger.info('Three-IoU early stop: values=%s bests=%s improved=%s bad=%d/%d',
                           values, self.bests, improved, self.bad_epochs, self.patience)
        if self.bad_epochs >= self.patience and runner.epoch < self.min_stop_epoch:
            runner.logger.info('Three-IoU early stopping deferred until epoch %d', self.min_stop_epoch)
        if self.bad_epochs >= self.patience and runner.epoch >= self.min_stop_epoch:
            runner.logger.info('Three-IoU early stopping: no IoU improved for %d validations', self.patience)
            runner.should_stop = True
            if hasattr(runner, 'train_loop'):
                runner.train_loop.stop_training = True
                runner.train_loop._max_epochs = min(
                    getattr(runner.train_loop, '_max_epochs', runner.epoch+1), runner.epoch+1)
