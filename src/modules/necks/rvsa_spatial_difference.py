"""Native-scale CNN differences and depth-matched RVSA spatial guidance."""

import torch
from torch import nn
from torch.nn import functional as F

from .rvsa_relative_residual import RelativeResidual


class RVSASpatialDifference(nn.Module):
    """Build four spatial maps and two coarse hints for the fine FSF gates."""

    def __init__(self, semantic_channels=768, widths=(192, 128, 64, 32),
                 hint_width=16, residual_budget=.25):
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, out, 3, 2, 1, bias=False),
                          nn.BatchNorm2d(out), nn.GELU())
            for channels, out in zip((3, 32, 64, 64), (32, 64, 64, 96)))
        detail_channels = (96, 64, 64, 32)
        self.raw = nn.ModuleList(nn.Conv2d(semantic_channels, c, 1, bias=False)
                                 for c in (widths[0], hint_width, hint_width, hint_width))
        self.same_grid = nn.Sequential(
            nn.Conv2d(detail_channels[0], widths[0], 1, bias=False), nn.GELU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, groups=widths[0], bias=False))
        self.contour = nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False)
        self.detail_along_height = nn.Conv2d(32, 32, (3, 1), padding=(1, 0), groups=32, bias=False)
        self.detail_along_width = nn.Conv2d(32, 32, (1, 3), padding=(0, 1), groups=32, bias=False)
        self.detail_project = nn.ModuleList(
            nn.Identity() if c == out else nn.Conv2d(c, out, 1, bias=False)
            for c, out in zip(detail_channels[1:], widths[1:]))
        self.summary = nn.ModuleList(nn.Conv2d(2 * c, hint_width, 1, bias=False)
                                     for c in detail_channels[1:])
        self.semantic32 = nn.Conv2d(hint_width, widths[1], 1, bias=False)
        self.detail_residual = nn.ModuleList(RelativeResidual(residual_budget) for _ in range(2))
        self.summary_residual = nn.ModuleList(RelativeResidual(residual_budget) for _ in range(3))
        self.spatial_residual = nn.ModuleList(RelativeResidual(residual_budget) for _ in range(2))

    def forward(self, feat_from, feat_to, img_from, img_to):
        # The shared CNN sees both dates in one batch, including its BN statistics.
        pair = torch.cat((img_from, img_to), 0)
        details = []
        for stage in self.stages:
            pair = stage(pair)
            first, second = pair.chunk(2, 0)
            details.append((first - second).abs())
        d16, d32, d64, d128 = reversed(details)
        d64 = d64 + self.detail_residual[0](d64, F.gelu(self.contour(d64)))
        directional = (F.gelu(self.detail_along_height(d128)) + F.gelu(self.detail_along_width(d128))) / 2
        d128 = d128 + self.detail_residual[1](d128, directional)

        primary = [project((a - b).abs())
                   for a, b, project in zip(reversed(feat_from), reversed(feat_to), self.raw)]

        hints = []
        for spatial, detail, project, residual, factor in zip(
                primary[1:], (d32, d64, d128), self.summary, self.summary_residual, (2, 4, 8)):
            detail_fp32 = detail.float()
            mean = F.avg_pool2d(detail_fp32, factor)
            rms = (F.avg_pool2d(detail_fp32.square(), factor) + 1e-12).sqrt() - 1e-6
            summary = project(torch.cat((mean, rms), 1).to(detail.dtype))
            hints.append(spatial + residual(spatial, summary))
        h32, h64, h128 = hints
        s16 = primary[0]
        s16 = s16 + self.spatial_residual[0](s16, self.same_grid(d16))
        s32 = self.detail_project[0](d32)
        spatial_update = F.interpolate(
            self.semantic32(h32), size=d32.shape[-2:], mode='bilinear', align_corners=False)
        s32 = s32 + self.spatial_residual[1](s32, spatial_update)
        return (s16, s32, self.detail_project[1](d64), self.detail_project[2](d128)), (h64, h128)
