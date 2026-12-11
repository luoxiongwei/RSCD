"""Local R0 early-stop hook for the vendored MMEngine runner."""
from __future__ import annotations
from typing import Any
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from modules.metrics.validation_loss import ValidationLossRecordingMixin

@HOOKS.register_module()
class R0EarlyStoppingHook(ValidationLossRecordingMixin, Hook):
    def __init__(self, monitor: str = "mIoU", patience: int = 20,
                 min_delta: float = 0.0) -> None:
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best: float | None = None
        self.bad_epochs = 0

    def after_val_epoch(self, runner: Any, metrics: dict | None = None) -> None:
        self.record_validation_summary(runner, metrics)
        metrics = dict(metrics or {})
        # MMEngine versions differ: some pass metrics, others publish them on
        # the validation evaluator/message hub.  Never silently skip a check.
        if not metrics:
            evaluator = getattr(getattr(runner, 'val_loop', None), 'evaluator', None)
            metrics = dict(getattr(evaluator, 'metrics', None) or {})
        value = metrics.get(self.monitor)
        if value is None:
            value = metrics.get(f"val/{self.monitor}")
        if value is None:
            runner.logger.warning("R0 early stop: metric %s unavailable; keys=%s",
                                  self.monitor, sorted(metrics))
            return
        value = float(value)
        if self.best is None or value > self.best + self.min_delta:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        runner.message_hub.update_info('r0_early_stop_monitor', self.monitor)
        runner.message_hub.update_info('r0_early_stop_best', self.best)
        runner.message_hub.update_info('r0_early_stop_bad_epochs', self.bad_epochs)
        runner.logger.info(
            "R0 early-stop monitor=%s value=%.6f best=%.6f bad=%d/%d",
            self.monitor, value, self.best, self.bad_epochs, self.patience)
        if self.bad_epochs >= self.patience:
            runner.logger.info("R0 early stopping at %s=%.6f (best=%.6f)",
                               self.monitor, value, self.best)
            runner.should_stop = True
            if hasattr(runner, "train_loop"):
                runner.train_loop.stop_training = True
                # Compatibility with EpochBasedTrainLoop implementations that
                # ignore stop_training: force the loop to end after this epoch.
                runner.train_loop._max_epochs = min(
                    getattr(runner.train_loop, '_max_epochs', runner.epoch + 1),
                    runner.epoch + 1)
