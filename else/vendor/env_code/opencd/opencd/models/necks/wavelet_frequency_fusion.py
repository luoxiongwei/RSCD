"""Literature-aligned bitemporal Haar frequency-spatial fusion for A1."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from opencd.registry import MODELS


def haar_dwt(x):
    """Compatibility API used by the original SFT neck."""
    return _haar(x)[0]


def haar_idwt(coeffs, output_size=None):
    """Compatibility inverse-Haar API used by the original SFT neck."""
    ll, lh, hl, hh = coeffs
    size = output_size or (ll.shape[-2] * 2, ll.shape[-1] * 2)
    return _ihaar(ll, lh, hl, hh, size)


class FrequencyBranch(nn.Module):
    """Small legacy-compatible frequency branch.

    The original SFT neck expects ``(frequency_feature, ll_pair)``.  Keep
    that contract while using the same Haar decomposition as the A-line
    modules; the new A1V7 neck does not depend on this fallback path.
    """
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU(),
        )

    def forward(self, x1, x2):
        bands1, size = _haar(x1)
        bands2, _ = _haar(x2)
        diff = [(a - b).abs() for a, b in zip(bands1, bands2)]
        reconstructed = _ihaar(*diff, output_size=size)
        return self.proj(reconstructed), (bands1[0], bands2[0])


def _haar(x):
    h, w = x.shape[-2:]
    ph, pw = h % 2, w % 2
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='replicate')
    x00, x01 = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    x10, x11 = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return ((x00 + x01 + x10 + x11) / 2,
            (x00 - x01 + x10 - x11) / 2,
            (x00 + x01 - x10 - x11) / 2,
            (x00 - x01 - x10 + x11) / 2), (h, w)


def _ihaar(ll, lh, hl, hh, output_size):
    b, c, h, w = ll.shape
    out = ll.new_zeros(b, c, h * 2, w * 2)
    out[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
    out[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
    out[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
    out[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return out[..., :output_size[0], :output_size[1]]


class _AdaptiveBandWeight(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        return self.mlp(torch.cat([avg, mx], dim=1))


class _TemporalSpatialRefine(nn.Module):
    """Small STSAM-style cross-temporal and coordinate refinement."""
    def __init__(self, channels):
        super().__init__()
        qk = max(channels // 8, 8)
        self.q1, self.k1, self.v1 = nn.Conv2d(channels, qk, 1), nn.Conv2d(channels, qk, 1), nn.Conv2d(channels, channels, 1)
        self.q2, self.k2, self.v2 = nn.Conv2d(channels, qk, 1), nn.Conv2d(channels, qk, 1), nn.Conv2d(channels, channels, 1)
        self.cross = nn.Conv2d(channels * 2, channels, 1)
        self.omega = nn.Parameter(torch.zeros(1))
        self.coord = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())

    def forward(self, x1, x2, frequency):
        b, c, h, w = x1.shape
        q1 = self.q1(x1).flatten(2).transpose(1, 2)
        k2 = self.k2(x2).flatten(2)
        q2 = self.q2(x2).flatten(2).transpose(1, 2)
        k1 = self.k1(x1).flatten(2)
        a12 = torch.softmax(torch.bmm(q1, k2) / (q1.shape[-1] ** 0.5), -1)
        a21 = torch.softmax(torch.bmm(q2, k1) / (q2.shape[-1] ** 0.5), -1)
        c12 = torch.bmm(self.v2(x2).flatten(2), a12.transpose(1, 2)).reshape(b, c, h, w)
        c21 = torch.bmm(self.v1(x1).flatten(2), a21.transpose(1, 2)).reshape(b, c, h, w)
        temporal = self.cross(torch.cat([c12, c21], dim=1))
        return frequency + self.omega * temporal * self.coord(frequency)


class _BandFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ll_interact = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.lh_interact = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.hl_interact = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.hh_interact = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.weights = nn.ModuleList([_AdaptiveBandWeight(channels) for _ in range(4)])
        self.spatial_refine = _TemporalSpatialRefine(channels)
        self.inject = nn.Conv2d(channels, channels, 1)
        nn.init.normal_(self.inject.weight, std=1e-3)
        nn.init.zeros_(self.inject.bias)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x1, x2):
        (ll1, lh1, hl1, hh1), size = _haar(x1)
        (ll2, lh2, hl2, hh2), _ = _haar(x2)
        ll = self.ll_interact(torch.cat([ll1, ll2], dim=1))
        lh = self.lh_interact(torch.cat([lh1, lh2], dim=1))
        hl = self.hl_interact(torch.cat([hl1, hl2], dim=1))
        hh = self.hh_interact((hh1 - hh2).abs())
        bands = [band * weight(band) for band, weight in zip(
            [ll, lh, hl, hh], self.weights)]
        reconstructed = _ihaar(*bands, output_size=size)
        context = (ll1 + ll2) * 0.5
        spatial = F.avg_pool2d((x1 - x2).abs(), 2, 2)
        gate = torch.sigmoid(torch.cat([context, spatial], dim=1).mean(1, keepdim=True))
        reconstructed = reconstructed * F.interpolate(gate, size=size, mode='nearest')
        reconstructed = self.spatial_refine(x1, x2, reconstructed)
        return self.alpha * self.inject(reconstructed)


@MODELS.register_module()
class WaveletFrequencyFusionNeck(BaseModule):
    """R0 abs-difference neck plus gated bitemporal Haar band interaction."""
    def __init__(self, out_indices=(0, 1, 2, 3), in_channels=None, policy=None):
        super().__init__()
        self.out_indices = tuple(out_indices)
        channels = list(in_channels or [768] * len(self.out_indices))
        self.bands = nn.ModuleList([_BandFusion(c) for c in channels])

    def forward(self, x1, x2):
        assert len(x1) == len(x2), 'bitemporal feature lengths must match'
        outs = []
        for i, (a, b) in enumerate(zip(x1, x2)):
            outs.append((a - b).abs() + self.bands[i](a, b))
        return tuple(outs[i] for i in self.out_indices)


class _SpatialFrequencyCrossBlock(nn.Module):
    """Local spatial-frequency interaction without quadratic token attention.

    The block keeps the full-resolution spatial relation as the query and lets
    it select frequency evidence locally.  Boundary evidence is computed from
    the temporal absolute difference and is used as a soft feature gate.
    """
    def __init__(self, channels):
        super().__init__()
        rel_channels = channels * 5
        self.spatial = nn.Sequential(
            nn.Conv2d(rel_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        qk = max(channels // 8, 8)
        self.q = nn.Conv2d(channels, qk, 1, bias=False)
        self.k = nn.Conv2d(channels, qk, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.boundary = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1), nn.Sigmoid())
        self.out = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())

    @staticmethod
    def _boundary(x):
        dx = F.pad(x[..., 1:] - x[..., :-1], (0, 1, 0, 0))
        dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        return (dx.abs() + dy.abs()).mean(1, keepdim=True)

    def forward(self, x1, x2, frequency):
        delta = (x1 - x2).abs()
        signed = x1 - x2
        relation = torch.cat([x1, x2, delta, signed, x1 * x2], dim=1)
        spatial = self.spatial(relation)
        freq = self.freq_proj(frequency)
        affinity = (self.q(spatial) * self.k(freq)).sum(1, keepdim=True)
        affinity = torch.sigmoid(affinity / (self.q.out_channels ** 0.5))
        selected = self.v(freq) * affinity
        boundary = self.boundary(self._boundary(delta))
        gate = self.gate(torch.cat([spatial, selected, boundary], dim=1))
        return self.out(torch.cat([selected * gate, boundary * gate], dim=1))


class _SpatialFrequencyBandFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ll = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.lh = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.hl = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.hh = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.cross = _SpatialFrequencyCrossBlock(channels)
        self.inject = nn.Conv2d(channels, channels, 1)
        nn.init.normal_(self.inject.weight, std=1e-3)
        nn.init.zeros_(self.inject.bias)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x1, x2):
        (ll1, lh1, hl1, hh1), size = _haar(x1)
        (ll2, lh2, hl2, hh2), _ = _haar(x2)
        ll = self.ll(torch.cat([ll1, ll2], dim=1))
        lh = self.lh(torch.cat([lh1, lh2], dim=1))
        hl = self.hl(torch.cat([hl1, hl2], dim=1))
        hh = self.hh((hh1 - hh2).abs())
        frequency = _ihaar(ll, lh, hl, hh, output_size=size)
        refined = self.cross(x1, x2, frequency)
        return self.alpha * self.inject(refined)


@MODELS.register_module()
class WaveletSpatialCrossFusionNeck(BaseModule):
    """A1V7: spatial-conditioned Haar fusion with local boundary evidence.

    R0's absolute-difference feature remains the anchor.  The new branch uses
    spatial relations as queries, Haar features as local evidence, and a soft
    boundary feature to avoid global multiplication of ambiguous low-frequency
    responses.
    """
    def __init__(self, out_indices=(0, 1, 2, 3), in_channels=None, policy=None):
        super().__init__()
        self.out_indices = tuple(out_indices)
        channels = list(in_channels or [768] * len(self.out_indices))
        self.bands = nn.ModuleList([_SpatialFrequencyBandFusion(c) for c in channels])

    def forward(self, x1, x2):
        assert len(x1) == len(x2), 'bitemporal feature lengths must match'
        outs = []
        for a, b, band in zip(x1, x2, self.bands):
            outs.append((a - b).abs() + band(a, b))
        return tuple(outs[i] for i in self.out_indices)


class _ConsistencySpatialFrequencyBlock(nn.Module):
    """Frequency evidence gate with temporal consistency cues.

    A1V7 lets a local spatial query select frequency evidence, but a strong
    edge can still be a shadow or cloud boundary.  This block therefore uses
    three additional cues before injecting the residual:

    * explicit per-band temporal differences, rather than only concatenated
      bands;
    * angular consistency of the two deep features, which is usually high for
      illumination changes and lower for semantic changes;
    * agreement between a spatial change score and a frequency change score.

    The gate has a non-zero floor so a small real object is not discarded just
    because its boundary or frequency response is weak.
    """
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels * 5, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.freq_change = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.freq_context = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        qk = max(channels // 8, 8)
        self.q = nn.Conv2d(channels, qk, 1, bias=False)
        self.k = nn.Conv2d(channels, qk, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.angle = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.boundary = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.region = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())
        self.spatial_score = nn.Conv2d(channels, 1, 1)
        self.freq_score = nn.Conv2d(channels, 1, 1)
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1), nn.Sigmoid())
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 5 + 1, channels, 1), nn.Sigmoid())
        self.out = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.GELU())

    @staticmethod
    def _boundary(x):
        dx = F.pad(x[..., 1:] - x[..., :-1], (0, 1, 0, 0))
        dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        return (dx.abs() + dy.abs()).mean(1, keepdim=True)

    def forward(self, x1, x2, frequency_change, frequency_context):
        raw_delta = (x1 - x2).abs()
        # Use direction-normalized relations for the gate so feature amplitude
        # changes caused by illumination do not dominate the 1x1 projection.
        x1_unit = F.normalize(x1, dim=1, eps=1e-6)
        x2_unit = F.normalize(x2, dim=1, eps=1e-6)
        delta = (x1_unit - x2_unit).abs()
        common = (x1_unit + x2_unit) * 0.5
        abs_sum = (x1_unit.abs() + x2_unit.abs()) * 0.5
        raw_delta_scaled = raw_delta / (raw_delta.mean(1, keepdim=True) + 1e-6)
        # Every relation is symmetric in the two acquisition times.  This
        # keeps ExchangeTime augmentation from changing the prediction.
        relation = torch.cat([common, delta, x1_unit * x2_unit, abs_sum,
                              raw_delta_scaled], dim=1)
        spatial = self.spatial(relation)
        change = self.freq_change(frequency_change)
        context = self.freq_context(frequency_context)

        # Cosine affinity prevents channel-scale drift from turning the gate
        # into an all-open or all-closed global multiplier.
        query = F.normalize(self.q(spatial), dim=1, eps=1e-6)
        key = F.normalize(self.k(change), dim=1, eps=1e-6)
        affinity = (query * key).sum(1, keepdim=True)
        affinity = torch.sigmoid(affinity / 0.25)
        selected = self.v(change) * affinity

        # Feature direction is more stable under many photometric changes
        # than under a semantic change.  Keep it as a cue, not a hard rule.
        cosine = (F.normalize(x1, dim=1, eps=1e-6) *
                  F.normalize(x2, dim=1, eps=1e-6)).sum(1, keepdim=True)
        angle = ((1.0 - cosine).clamp(0, 2) / 2).to(dtype=x1.dtype)
        angle_feat = self.angle(angle)
        boundary = self.boundary(self._boundary(raw_delta))
        region = self.region(F.avg_pool2d(raw_delta.mean(1, keepdim=True), 3, 1, 1))

        spatial_score = torch.sigmoid(self.spatial_score(spatial))
        frequency_score = torch.sigmoid(self.freq_score(selected))
        agreement = 1.0 - (spatial_score - frequency_score).abs()
        cues = torch.cat([spatial, selected, context, angle_feat, region,
                          agreement], dim=1)
        # 0.25 floor preserves weak/small changes; agreement downweights
        # edges that appear in only one representation.
        gate = 0.25 + 0.75 * self.gate(cues) * (0.5 + 0.5 * agreement)
        # A boundary is a condition for change evidence, not evidence by
        # itself.  This prevents cloud/shadow edges from being injected solely
        # because their gradient is large.
        boundary_support = 0.25 + 0.75 * self.boundary_gate(
            torch.cat([spatial, selected, region], dim=1))
        supported_boundary = boundary * boundary_support * (0.5 + 0.5 * agreement)
        return self.out(torch.cat([selected * gate, supported_boundary * gate], 1))


class _ConsistencyBandFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # The change stream sees only temporal difference.  Common structure is
        # reserved for conditioning; this keeps the residual zero for an
        # unchanged pair instead of turning static texture into change.
        self.band = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3 if i == 0 else 1,
                          padding=1 if i == 0 else 0, bias=False),
                nn.BatchNorm2d(channels), nn.GELU())
            for i in range(4)
        ])
        self.context_band = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                          nn.BatchNorm2d(channels), nn.GELU())
            for _ in range(4)
        ])
        self.cross = _ConsistencySpatialFrequencyBlock(channels)
        self.inject = nn.Conv2d(channels, channels, 1)
        nn.init.normal_(self.inject.weight, std=1e-3)
        nn.init.zeros_(self.inject.bias)
        # Bounded residual strength: initial value is 0.1 and it cannot grow
        # without limit and overwhelm R0's absolute-difference anchor.
        self.alpha_logit = nn.Parameter(torch.tensor(-1.3862944))

    def forward(self, x1, x2):
        bands1, size = _haar(x1)
        bands2, _ = _haar(x2)
        changes, contexts = [], []
        for i, (a, b) in enumerate(zip(bands1, bands2)):
            difference = (a - b).abs()
            common = (a + b) * 0.5
            changes.append(self.band[i](difference))
            contexts.append(self.context_band[i](common))
        frequency_change = _ihaar(*changes, output_size=size)
        frequency_context = _ihaar(*contexts, output_size=size)
        refined = self.cross(x1, x2, frequency_change, frequency_context)
        alpha = 0.5 * torch.sigmoid(self.alpha_logit)
        # Enforce temporal identity: x1 == x2 must not create a residual even
        # after BatchNorm running statistics have been populated.
        delta_support = (x1 - x2).abs().mean(1, keepdim=True)
        delta_support = delta_support / (delta_support + 1.0)
        # Square-root reparameterization keeps weak real changes visible while
        # retaining the exact zero at temporal identity.
        delta_support = delta_support.sqrt()
        return alpha * self.inject(refined) * delta_support


@MODELS.register_module()
class WaveletSpatialConsistencyFusionNeck(BaseModule):
    """A1V8: A1V7 plus explicit change/context agreement gating.

    R0 absolute difference remains the recall anchor.  The new residual is
    injected only after spatial evidence, frequency change evidence, feature
    direction, and local region support are jointly considered.
    """
    def __init__(self, out_indices=(0, 1, 2, 3), in_channels=None, policy=None):
        super().__init__()
        self.out_indices = tuple(out_indices)
        channels = list(in_channels or [768] * len(self.out_indices))
        self.bands = nn.ModuleList([_ConsistencyBandFusion(c) for c in channels])

    def forward(self, x1, x2):
        assert len(x1) == len(x2), 'bitemporal feature lengths must match'
        outs = []
        for a, b, band in zip(x1, x2, self.bands):
            outs.append((a - b).abs() + band(a, b))
        return tuple(outs[i] for i in self.out_indices)


@MODELS.register_module()
class WaveletMultiScaleFusionNeck(BaseModule):
    """A2-R2: A1 precision anchor plus gated multi-scale recall branch."""
    def __init__(self, out_indices=(0, 1, 2, 3), in_channels=None, policy=None):
        super().__init__()
        self.out_indices = tuple(out_indices)
        channels = list(in_channels or [768] * len(self.out_indices))
        self.base = WaveletFrequencyFusionNeck(self.out_indices, channels, policy)
        self.relation = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c * 3, c, 1, bias=False),
                          nn.BatchNorm2d(c), nn.GELU()) for c in channels])
        self.deep_proj = nn.ModuleList([nn.Conv2d(c, c, 1, bias=False) for c in channels])
        self.shallow_proj = nn.ModuleList([nn.Conv2d(c, c, 1, bias=False) for c in channels])
        self.deep_gate = nn.ModuleList([nn.Conv2d(c * 2, c, 1) for c in channels])
        self.shallow_gate = nn.ModuleList([nn.Conv2d(c * 2, c, 1) for c in channels])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c * 3, c, 3, padding=1, bias=False),
                          nn.BatchNorm2d(c), nn.GELU()) for c in channels])
        self.anchor_gate = nn.ModuleList([nn.Conv2d(c * 2, c, 1) for c in channels])
        # Start exactly from A1; the recall branch cannot damage the anchor at
        # initialization and learns its contribution from validation feedback.
        self.recall_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x1, x2):
        anchor = list(self.base(x1, x2))
        enriched = []
        for i, (a, b, f) in enumerate(zip(x1, x2, anchor)):
            # Absolute, signed, and multiplicative temporal relations.
            rel = self.relation[i](torch.cat([(a - b).abs(), a - b, a * b], 1))
            enriched.append(rel)
        refined = []
        for i, recall in enumerate(enriched):
            f = anchor[i]
            deep = enriched[i + 1] if i + 1 < len(enriched) else enriched[i]
            shallow = enriched[i - 1] if i > 0 else enriched[i]
            deep = F.interpolate(self.deep_proj[i](deep), size=f.shape[-2:],
                                 mode='bilinear', align_corners=False)
            shallow = F.interpolate(self.shallow_proj[i](shallow), size=f.shape[-2:],
                                    mode='bilinear', align_corners=False)
            gd = torch.sigmoid(self.deep_gate[i](torch.cat([f, deep], 1)))
            gs = torch.sigmoid(self.shallow_gate[i](torch.cat([f, shallow], 1)))
            cross = self.fuse[i](torch.cat([recall, gd * deep, gs * shallow], 1))
            anchor_gate = torch.sigmoid(self.anchor_gate[i](torch.cat([f, cross], 1)))
            refined.append(f + self.recall_scale * anchor_gate * cross)
        return tuple(refined[i] for i in self.out_indices)
