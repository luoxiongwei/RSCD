"""Independent SDM and FDM, joined as a native four-scale pyramid by FSF."""

from torch import nn

from opencd.registry import MODELS

from .rvsa_frequency_difference import RVSAFrequencyDifference
from .rvsa_frequency_spatial_fusion import RVSAFrequencySpatialFusion
from .rvsa_spatial_difference import RVSASpatialDifference


@MODELS.register_module()
class RVSASDMFSFNeck(nn.Module):
    def __init__(self, semantic_channels=768, widths=(192, 128, 64, 32), fdm_width=32,
                 fdm_out_channels=64, hint_width=16, gate_width=8,
                 record_diagnostics=False,
                 residual_budget=.25, fdm_options=None):
        super().__init__()
        if len(widths) != 4 or min(*widths, semantic_channels, hint_width, gate_width) < 1:
            raise ValueError('Expected four positive output widths and positive input/fusion widths')
        if not 0 < residual_budget < 1:
            raise ValueError('Expected residual budget in (0, 1)')
        self.semantic_channels = semantic_channels
        self.record_diagnostics = record_diagnostics
        self.spatial = RVSASpatialDifference(semantic_channels, widths, hint_width,
                                             residual_budget)
        self.frequency = RVSAFrequencyDifference(
            in_channels=(semantic_channels,) * 4, width=fdm_width, out_channels=fdm_out_channels,
            record_diagnostics=record_diagnostics, **(fdm_options or {}))
        self.fusion = RVSAFrequencySpatialFusion(widths, fdm_out_channels, hint_width, gate_width, residual_budget)
        self.last_diagnostics = {}

    def forward(self, feat_from, feat_to, img_from, img_to):
        if (img_from.ndim != 4 or img_from.shape != img_to.shape or img_from.shape[1] != 3
                or len(feat_from) != 4 or len(feat_to) != 4):
            raise ValueError('Expected paired RGB images and four paired RVSA depths')
        batch, _, height, width = img_from.shape
        if min(batch, height, width) < 1 or height % 16 or width % 16:
            raise ValueError('Expected a nonempty batch with image dimensions divisible by 16')
        expected = (batch, self.semantic_channels, height // 16, width // 16)
        if any(feature.shape != expected for feature in (*feat_from, *feat_to)):
            raise ValueError('Expected all RVSA depths on the common patch-16 grid')

        spatial, hints = self.spatial(feat_from, feat_to, img_from, img_to)
        frequency = self.frequency(feat_from, feat_to)
        diagnostics = dict(self.frequency.last_diagnostics) if self.record_diagnostics else None
        # Backbone order 4/6/8/12 becomes FSF order 12/8/6/4 exactly once.
        result = self.fusion(spatial, frequency[::-1], hints, diagnostics)
        self.last_diagnostics = diagnostics if diagnostics is not None else {}
        return result
