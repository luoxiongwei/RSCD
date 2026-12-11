"""Expose Re-EDL diagnostics through vendor UNet EDL heads."""


class ReEDLDiagnosticsMixin:
    def loss_by_feat(self, seg_logits, batch_data_samples):
        losses = super().loss_by_feat(seg_logits, batch_data_samples)
        diagnostics = getattr(self.loss_decode, 'reedl_diagnostics', None)
        if diagnostics is not None:
            for legacy_key in ('nll_los', 'kl_los', 'kl_weight', 'dice_los'):
                losses.pop(legacy_key)
            # MMEngine reduces every returned tensor with mean(), including
            # integer pixel counts that are used only for logging.
            losses.update({f'{key}_diag': value if value.is_floating_point() else value.float()
                           for key, value in diagnostics.items()})
        return losses
