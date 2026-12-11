"""Validation-only EDL loss recording, integrated with the existing R0 hook."""
import json
import math
from pathlib import Path

import torch
from mmengine.evaluator import BaseMetric
from mmengine.dist import is_main_process


class EDLValidationLossMetric(BaseMetric):
    default_prefix = ""
    def __init__(self):
        super().__init__(collect_device="cpu", prefix="")
    def process(self, data_batch, data_samples):
        # Filled after_val_iter from the pre-postprocessing EDL tensor.
        pass
    def compute_metrics(self, results):
        if not results:
            raise RuntimeError("No validation loss samples were recorded")
        return {key: sum(row[key] for row in results)/len(results)
                for key in results[0]}


class ValidationLossRecordingMixin:
    """Use whole-image validation; never modify model.train() or run backward."""
    def before_val_epoch(self, runner):
        # A previous aborted validation must not leave nested capture wrappers.
        self._restore_validation_forward()
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        if model.test_cfg.get("mode", "whole") != "whole":
            raise RuntimeError("val_loss recording requires whole-image validation")
        if getattr(model, "with_auxiliary_head", False):
            raise RuntimeError("val_loss needs an explicit auxiliary-loss policy")
        self._vl_head = model.decode_head
        if not hasattr(self._vl_head, "loss_by_feat"):
            raise TypeError("EDL head must implement loss_by_feat")
        evaluator = runner.val_loop.evaluator
        matches = [m for m in evaluator.metrics if isinstance(m, EDLValidationLossMetric)]
        if not matches:
            evaluator.metrics.append(EDLValidationLossMetric())
        self._vl_metric = next(m for m in evaluator.metrics
                               if isinstance(m, EDLValidationLossMetric))
        self._vl_metric.results.clear()
        self._vl_raw = []
        self._vl_context = []
        # head.predict invokes self.forward directly, so a PyTorch forward hook
        # on the head would NOT fire. Temporarily wrap that bound method instead.
        self._vl_had_forward = "forward" in self._vl_head.__dict__
        self._vl_old_forward = self._vl_head.forward
        def capture(*args, **kwargs):
            if hasattr(self._vl_head, 'forward_with_loss_context'):
                output, context = self._vl_head.forward_with_loss_context(*args, **kwargs)
                self._vl_context.append({k: v.detach() for k,v in context.items()}
                                        if isinstance(context, dict) else context.detach())
            else:
                output = self._vl_old_forward(*args, **kwargs)
                self._vl_context.append(None)
            if not torch.is_tensor(output) or output.ndim != 4 or output.shape[1] != 4:
                raise RuntimeError("Expected pre-postprocess EDL [B,4,H,W]")
            self._vl_raw.append(output.detach().clone())
            return output
        self._vl_head.forward = capture

    @torch.no_grad()
    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if len(self._vl_raw) != 1:
            raise RuntimeError("Expected exactly one whole-image decode per val batch")
        raw = self._vl_raw.pop()
        context = self._vl_context.pop()
        samples = data_batch["data_samples"]
        if len(samples) != len(raw):
            raise RuntimeError("Validation batch/sample count mismatch")
        rows = []
        for i, sample in enumerate(samples):
            # Use the current criterion and current MessageHub KL step. Per-image
            # averaging is explicit and independent of validation batch size.
            moved = sample.to(raw.device)
            with torch.autocast(device_type=raw.device.type, enabled=False):
                sliced = ({k: v[i:i+1] for k,v in context.items()}
                          if isinstance(context, dict) else
                          (context[i:i+1] if context is not None else None))
                extra = {} if sliced is None else {'loss_context': sliced}
                losses = self._vl_head.loss_by_feat(raw[i:i+1].float(), [moved], **extra)
            total = sum(value.mean() for name, value in losses.items() if "loss" in name)
            row = {"val_loss": total, "val_region_loss": losses["weighted_region_diag"]}
            row.update({'val_'+key[:-5]: value for key,value in losses.items()
                        if key.endswith('_diag') and not key.endswith('_grad_diag')})
            rows.append(row)
        # Transfer the scalar diagnostics once per batch. Keep one result row
        # per image for sampler-padding removal and existing metric weighting.
        columns = tuple(rows[0])
        values = torch.stack([torch.stack([
            torch.as_tensor(row[key], dtype=torch.float64, device=raw.device).reshape(())
            for key in columns]) for row in rows]).cpu().tolist()
        for row_values in values:
            row = dict(zip(columns, row_values))
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError("Non-finite validation loss: " + str(row))
            self._vl_metric.results.append(row)

    def _restore_validation_forward(self):
        if getattr(self, "_vl_head", None) is not None:
            if self._vl_had_forward:
                self._vl_head.forward = self._vl_old_forward
            else:
                del self._vl_head.forward
            self._vl_raw.clear()
            self._vl_context.clear()
            self._vl_head = None
            self._vl_old_forward = None

    def record_validation_summary(self, runner, metrics):
        self._restore_validation_forward()
        if metrics is None or "val_loss" not in metrics:
            raise RuntimeError("Validation completed without val_loss")
        if metrics.get("val_invalid_label_count", 0):
            raise ValueError("Validation labels must be 0/1 or the configured ignore label")
        if not is_main_process():
            return
        # EpochBasedTrainLoop increments epoch before invoking ValLoop.
        record = {"epoch": int(runner.epoch), "iter": int(runner.iter),
                  "epoch_numbering": "completed_epochs", "schema_version": 2,
                  "loss_reduction": "per_image_mean",
                  "loss_type": type((runner.model.module if hasattr(runner.model, "module")
                                    else runner.model).decode_head.loss_decode).__name__,
                  "metrics": {k: (float(v) if math.isfinite(float(v)) else None)
                              for k,v in metrics.items()}}
        # Same record contains all existing global/pixel/macro metrics AND loss.
        path = Path(runner.work_dir)/"validation_summary.jsonl"
        last = None
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                line = next((line for line in reversed(handle.readlines()) if line.strip()), "")
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                pass
        if (not isinstance(last, dict)
                or (last.get("epoch"), last.get("iter")) != (record["epoch"], record["iter"])):
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
        runner.logger.info("Validation summary epoch=%d val_loss=%.6f Re-EDL=%.6f region=%.6f",
                           record["epoch"], metrics["val_loss"], metrics["val_reedl"],
                           metrics["val_region_loss"])

    def after_run(self, runner):
        self._restore_validation_forward()
