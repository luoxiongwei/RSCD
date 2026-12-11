"""Bound learned residuals in units of their main feature map's RMS."""

import torch
from torch import nn
from torch.nn import functional as F


def feature_rms(value):
    return value.detach().float().square().mean((1, 2, 3), keepdim=True).sqrt()


def _local_rms(value):
    power = value.detach().float().square().mean(1, keepdim=True)
    return F.avg_pool2d(power, 3, stride=1, padding=1, count_include_pad=False).sqrt()


class RelativeResidual(nn.Module):
    def __init__(self, max_gain):
        super().__init__()
        self.max_gain = max_gain
        self.logit = nn.Parameter(torch.zeros(()))

    def gain(self):
        return self.max_gain * self.logit.float().sigmoid()

    def scale(self, base, update):
        update_rms = _local_rms(update)
        # A weak main path still admits evidence, at a fraction of its own RMS.
        reference = torch.maximum(_local_rms(base), self.max_gain * update_rms)
        target = self.gain() * reference
        denominator = torch.hypot(update_rms, target.clamp_min(1e-6))
        # Smooth clipping preserves the update direction and never amplifies it.
        return target / denominator

    def forward(self, base, update):
        return (update.float() * self.scale(base, update)).to(update.dtype)
