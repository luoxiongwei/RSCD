"""Fuse independent frequency and spatial maps before all decoder laterals."""

import torch
from torch import nn
from torch.nn import functional as F

from .rvsa_local_attention import LocalGridAttention
from .rvsa_relative_residual import RelativeResidual, feature_rms


def _normalized_cue(x, reference=None):
    rms = feature_rms(x)
    if reference is not None:
        rms = torch.maximum(rms, reference)
    return (x.float() / (rms.square() + 1e-6).sqrt()).to(x.dtype)


class _FineFusion(nn.Module):
    def __init__(self, channels, coarse_channels, freq_channels, hint_channels,
                 gate_width, residual_budget, frequency_stride):
        super().__init__()
        self.residual_budget = residual_budget
        self.local = nn.Conv2d(channels, gate_width, 1, bias=False)
        self.context = nn.Conv2d(coarse_channels, gate_width, 1, bias=False)
        self.frequency = nn.Conv2d(freq_channels, gate_width, 1, bias=False)
        self.hint = nn.Conv2d(hint_channels, gate_width, 1, bias=False) if hint_channels else None
        cues = gate_width * (3 if hint_channels else 2)
        self.spatial_context = nn.Sequential(
            nn.Conv2d(cues, gate_width, 1, bias=False),
            nn.Conv2d(gate_width, gate_width, 3, padding=1, groups=gate_width, bias=False),
            nn.GroupNorm(1, gate_width, affine=False))
        self.gate = nn.Conv2d(gate_width, 1, 1, bias=False)
        self.frequency_out = None
        if frequency_stride is None:
            self.gate_logit = nn.Parameter(torch.zeros(()))
        else:
            self.frequency_out = nn.Conv2d(gate_width, channels, 1, bias=False)
            self.joint_residual = RelativeResidual(residual_budget / frequency_stride)

    def forward(self, spatial, frequency, coarse, hint, diagnostics=None):
        def align(x):
            return F.interpolate(x, size=spatial.shape[-2:], mode='bilinear', align_corners=False)

        frequency = self.frequency(frequency)
        local = self.local(spatial)
        inputs = [_normalized_cue(local), align(_normalized_cue(self.context(coarse)))]
        if self.hint is not None:
            inputs.append(align(_normalized_cue(self.hint(hint))))
        context_gain = 1 + self.residual_budget * self.spatial_context(torch.cat(inputs, 1)).tanh()
        # Spatial cues steer frequency, while absent frequency yields an identity gate.
        cue = align(_normalized_cue(frequency, self.residual_budget * feature_rms(local)))
        gate_delta = self.gate(cue * context_gain).float().tanh()
        if self.frequency_out is None:
            gate_budget = self.residual_budget * self.gate_logit.float().sigmoid()
            gain = 1 + gate_budget * gate_delta
            joined = (spatial.float() * gain).to(spatial.dtype)
        else:
            direct = align(self.frequency_out(frequency)).float()
            gate_delta = self.residual_budget * gate_delta
            # Clip the joint update once so the gate and direct addition share a budget.
            update = direct + spatial.float() * gate_delta
            scale = self.joint_residual.scale(spatial, update)
            gain = 1 + scale * gate_delta
            joined = (spatial.float() + scale * update).to(spatial.dtype)
            if diagnostics is not None:
                diagnostics['joint_budget'] = self.joint_residual.gain().detach()
                diagnostics['frequency_rms_ratio'] = (feature_rms(scale * direct) /
                                                      feature_rms(spatial).clamp_min(1e-6)).mean()
        if diagnostics is not None:
            if self.frequency_out is None:
                diagnostics['gate_budget'] = gate_budget.detach()
            diagnostics.update(gate_min=gain.detach().amin(), gate_max=gain.detach().amax(),
                               gate_deviation=(gain.detach() - 1).abs().mean())
        return joined


class RVSAFrequencySpatialFusion(nn.Module):
    """One coarse local retrieval, followed by successive bounded fine gates."""

    def __init__(self, widths=(192, 128, 64, 32), freq_channels=64, hint_channels=16,
                 gate_width=8, residual_budget=.25):
        super().__init__()
        self.coarse_frequency = nn.Conv2d(freq_channels, widths[0], 1, bias=False)
        self.coarse_attention = LocalGridAttention(widths[0], freq_channels, width=max(1, widths[0] // 8))
        self.coarse_residual = RelativeResidual(residual_budget)
        self.fine = nn.ModuleList(_FineFusion(c, parent, freq_channels, hint, gate_width, residual_budget, stride)
                                  for c, parent, hint, stride in zip(
                                      widths[1:], widths, (0, hint_channels, hint_channels),
                                      (2, 4, None)))

    def forward(self, spatial, frequency, hints, diagnostics=None):
        s16, s32, s64, s128 = spatial
        f12, f8, f6, f4 = frequency
        h64, h128 = hints
        coarse = self.coarse_frequency(f12) + self.coarse_attention(s16, f12)
        frequency_residual = self.coarse_residual(s16, coarse)
        j16 = s16 + frequency_residual
        result = [j16]
        for scale, fusion, s, f, hint in zip((32, 64, 128), self.fine, (s32, s64, s128),
                                            (f8, f6, f4), (None, h64, h128)):
            info = {} if diagnostics is not None else None
            result.append(fusion(s, f, result[-1], hint, info))
            if info is not None:
                diagnostics.update({f'fsf_{scale}_{key}': value for key, value in info.items()})
        if diagnostics is not None:
            with torch.no_grad():
                diagnostics['fsf_16_frequency_rms_ratio'] = (
                    feature_rms(frequency_residual) / feature_rms(s16).clamp_min(1e-6)).mean()
                for scale, s, j in zip((16, 32, 64, 128), spatial, result):
                    spatial_rms = feature_rms(s)
                    update_rms = feature_rms(j.float() - s.float())
                    diagnostics[f'fsf_{scale}_update_rms_ratio'] = (update_rms / spatial_rms.clamp_min(1e-6)).mean()
        return tuple(result)
