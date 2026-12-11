"""Original UNet decoder with an FP32 two-class Re-EDL output projection."""
from mmseg.models.decode_heads.unet_head_EDL import UNetEDLHead
from opencd.registry import MODELS

from .beta_evidence import project_beta_evidence
from .reedl_diagnostics import ReEDLDiagnosticsMixin


@MODELS.register_module()
class ReEDLUNetHead(ReEDLDiagnosticsMixin, UNetEDLHead):
    """Retain the legacy decoder and parameter names, including conv_seg."""

    def __init__(self, *args, native_evidence=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.out_channels != 2:
            raise ValueError('Re-EDL requires one foreground and one background evidence logit')
        self.native_evidence = native_evidence
        self.evidence_logit_scale = .5 if native_evidence else None

    def cls_seg(self, feat):
        if self.dropout is not None:
            feat = self.dropout(feat)
        # Undo the vendor UNet's final 2x enlargement before Softplus if needed.
        return project_beta_evidence(self.conv_seg, feat,
                                     logit_scale=self.evidence_logit_scale,
                                     align_corners=self.align_corners)

    def loss_by_feat(self, seg_logits, batch_data_samples):
        if self.training and self.native_evidence and any(
                sample.gt_sem_seg.data.shape[-2:] != seg_logits.shape[-2:]
                for sample in batch_data_samples):
            raise ValueError('Native Re-EDL evidence must match the label size in training')
        return super().loss_by_feat(seg_logits, batch_data_samples)


@MODELS.register_module()
class FSFOriginalUNetEDLHead(ReEDLUNetHead):
    """Reuse the original decoder blocks on native coarse-to-fine FSF outputs."""

    def __init__(self, in_channels, **kwargs):
        if len(in_channels) != 4 or min(in_channels) < 1:
            raise ValueError('The original four-block decoder needs four positive FSF channel widths')
        # UNetEDLHead expects the encoder channel spec from fine to coarse.
        super().__init__(in_channels=in_channels, encoder_channels=tuple(reversed(in_channels)),
                         n_blocks=4, native_evidence=True, **kwargs)
        self.evidence_logit_scale = None

    def forward(self, features):
        if len(features) != 4:
            raise ValueError('Expected J16, J32, J64 and J128 in coarse-to-fine order')
        maps = self._transform_inputs(features)
        if any(feature.ndim != 4 or feature.shape[1] != channels
               for feature, channels in zip(maps, self.in_channels)):
            raise ValueError('FSF channels must match the four configured UNet inputs')
        root, *skips = maps
        x = self.center(root)
        for block, skip in zip(self.blocks, (*skips, None)):
            if skip is not None and (skip.shape[0] != x.shape[0]
                                     or skip.shape[-2:] != tuple(2 * side for side in x.shape[-2:])):
                raise ValueError('Each FSF lateral must match the UNet batch and next native grid')
            x = block(x, skip)
        # The fourth original block already reaches the image grid from J16.
        return self.cls_seg(x)
