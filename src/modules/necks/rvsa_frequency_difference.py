"""Independent, undecimated Haar change features on the RVSA token grid."""

import torch
from torch import nn
from torch.nn import functional as F

from opencd.registry import MODELS


_EPS = 1e-6
_BANDS = ('ll', 'lh', 'hl', 'hh')
_LAGS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
_REVERSE = (0, 2, 1, 4, 3)
_DEFAULT_ATTENUATION_CAP = .75
_DEFAULT_MATCH_FLOOR = .65


def undecimated_haar(x):
    """Sample every 2×2 window, anchored at its top left, with replicated edges."""
    x = F.pad(x.float(), (0, 1, 0, 1), mode='replicate')
    ul, ur = x[..., :-1, :-1], x[..., :-1, 1:]
    dl, dr = x[..., 1:, :-1], x[..., 1:, 1:]
    top, bottom = ul + ur, dl + dr
    top_diff, bottom_diff = ul - ur, dl - dr
    return ((top + bottom) * .5, (top_diff + bottom_diff) * .5,
            (top - bottom) * .5, (top_diff - bottom_diff) * .5)


def _average(x, kernel=(3, 3)):
    return F.avg_pool2d(x, kernel, stride=1,
                        padding=(kernel[0] // 2, kernel[1] // 2), count_include_pad=False)


def _energy(x, kernel=(3, 3)):
    # A tiny amplitude floor also keeps weak structures in the linear regime.
    return (_average(x.square(), kernel) + _EPS ** 2).sqrt() - _EPS


def _shift(x, dy, dx):
    height, width = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1))
    return padded[..., 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]


@torch.no_grad()
def _reciprocal_match(a, b, directional_bands, score_floor=_DEFAULT_MATCH_FLOOR):
    """Find one lag using directional bands, and check each band at that lag."""
    # Score the two directions together. Reverse scoring has its own border mask.
    source, target = torch.cat((a, b), 0), torch.cat((b, a), 0)
    validity = a.new_ones((1, 1, *a.shape[-2:]))
    interior = F.avg_pool2d(validity, 5, stride=1, padding=2) == 1
    power_a, power_b = (x.square().mean(2) for x in (source, target))
    scores, band_scores = [], []
    for dy, dx in _LAGS:
        valid = _shift(validity, dy, dx)
        pa = _average(power_a * valid)
        pb = _average(_shift(power_b, dy, dx))
        error = _average((source - _shift(target, dy, dx)).square().mean(2) * valid)
        # Compare candidates only where both 3×3 windows are fully supported.
        joint_a = pa[:, :directional_bands].mean(1, keepdim=True)
        joint_b = pb[:, :directional_bands].mean(1, keepdim=True)
        joint_error = error[:, :directional_bands].mean(1, keepdim=True)
        joint = 1 - joint_error / (joint_a + joint_b + _EPS)
        scores.append(joint.masked_fill(~(interior & (joint_a > _EPS) & (joint_b > _EPS)), -1.))
        same_band = 1 - error / (pa + pb + _EPS)
        band_scores.append(same_band.masked_fill(~(interior & (pa > _EPS) & (pb > _EPS)), -1.))
    scores_ab, scores_ba = torch.cat(scores, 1).chunk(2, 0)
    band_ab, band_ba = torch.stack(band_scores, 1).chunk(2, 0)

    def best_match(scores):
        top = scores.topk(2, dim=1)
        best, second = top.values.split(1, 1)
        return top.indices[:, :1], _match_confidence(best, second, score_floor)

    def confidence(match, reverse_match, local, reverse_local):
        winner, score = match
        reverse_winner, reverse_score = reverse_match
        reciprocal = torch.zeros_like(score)
        supported = torch.zeros_like(local[:, 0])
        for index, (dy, dx) in enumerate(_LAGS[1:], start=1):
            agrees = (winner == index) & (_shift(reverse_winner, dy, dx) == _REVERSE[index])
            joint = torch.minimum(score, _shift(reverse_score, dy, dx)) * agrees
            reciprocal += joint
            direct = _match_confidence(local[:, index], local[:, 0], score_floor)
            reverse = _shift(_match_confidence(reverse_local[:, _REVERSE[index]], reverse_local[:, 0], score_floor),
                             dy, dx)
            supported += joint * torch.minimum(direct, reverse)
        return reciprocal, supported

    ab, ba = best_match(scores_ab), best_match(scores_ba)
    forward = confidence(ab, ba, band_ab, band_ba)
    backward = confidence(ba, ab, band_ba, band_ab)
    return tuple(.5 * (x + y) for x, y in zip(forward, backward))


def _match_confidence(aligned, alternative, score_floor):
    quality = ((aligned - score_floor) / (1 - score_floor)).clamp(0, 1)
    # Near ties still give little confidence, even if both candidates score high.
    headroom = 1 - alternative.clamp_max(score_floor)
    improvement = ((aligned - alternative) / headroom).clamp(0, 1)
    return quality * improvement


def directional_match(a, b):
    """Score a unique, reciprocal, nonzero lag for one directional feature set."""
    return _reciprocal_match(a.unsqueeze(1), b.unsqueeze(1), 1)[0]


class _BandEncoder(nn.Module):
    """Use raw differences to condition two gains, then encode structured evidence."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Conv2d(3 * width, 2 * width, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.project = nn.Conv2d(2 * width, width, 1, bias=False)

    def forward(self, raw, primary, secondary):
        cues = torch.cat((raw, primary, secondary), 1).to(self.gain.weight.dtype)
        gain = 1 + (self.gain(cues).float().sigmoid() - .5)
        evidence = gain * torch.cat((primary, secondary), 1)
        return self.project(evidence.to(self.project.weight.dtype)), evidence


class _FrequencyBands(nn.Module):
    def __init__(self, width, score_floor, attenuation_cap):
        super().__init__()
        self.score_floor = score_floor
        self.attenuation_cap = attenuation_cap
        self.encoders = nn.ModuleList(_BandEncoder(width) for _ in _BANDS)
        self.merge = nn.Conv2d(4 * width, width, 1, bias=False)

    @staticmethod
    def low_cues(a, b, attenuation_cap=_DEFAULT_ATTENUATION_CAP):
        raw = (a - b).abs()
        # Remove a reference level before squaring to avoid cancellation in
        # locally flat features with a large per-channel offset.
        centered = [x - x.mean((-2, -1), keepdim=True) for x in (a, b)]
        means = [_average(x) for x in centered]
        spread = [(_average(x.square()) - m.square()).clamp_min(0)
                  for x, m in zip(centered, means)]
        std_a, std_b = [(variance + _EPS).sqrt() for variance in spread]
        shape_delta = ((centered[0] - means[0]) / std_a - (centered[1] - means[1]) / std_b).abs()
        # Require texture in both times before interpreting a preserved local shape.
        common_spread = torch.minimum(*spread)
        reliability = common_spread / (common_spread + 16 * _EPS)
        agreement = reliability * (-_average(shape_delta)).exp()
        regional_delta = _average(a - b).abs()
        shape_change = shape_delta * torch.minimum(std_a, std_b) * reliability
        # A region can acquire structure while keeping the same local mean.
        shape_change = torch.maximum(shape_change, (std_a - std_b).abs())
        attenuation = attenuation_cap * agreement * regional_delta
        return raw, regional_delta - attenuation, shape_change, attenuation

    @staticmethod
    def directional_cues(a, b, kernel, match, attenuation_cap=_DEFAULT_ATTENUATION_CAP):
        signed_delta = a - b
        first, second = (_energy(x, kernel) for x in (a, b))
        energy_delta = (first - second).abs()
        common = 2 * torch.minimum(first, second) / (first + second + _EPS)
        coherent_delta = _average(signed_delta, kernel).abs()
        # Alternating-sign thin structures can cancel in the signed average.
        structure_delta = torch.maximum(coherent_delta, .25 * _energy(signed_delta, kernel))
        attenuation = attenuation_cap * match * common * structure_delta
        return signed_delta.abs(), energy_delta, structure_delta - attenuation, attenuation

    @staticmethod
    def diagonal_cues(a, b, match, direction_support, attenuation_cap=_DEFAULT_ATTENUATION_CAP):
        signed_delta = a - b
        first, second = (_energy(x) for x in (a, b))
        strongest = torch.maximum(first, second)
        event_fraction = (first - second).abs() / (first + second + _EPS)
        event = strongest * event_fraction * (1 + .25 * direction_support)
        texture_delta = _energy(signed_delta) * (1 - event_fraction)
        attenuation = attenuation_cap * match * texture_delta
        return signed_delta.abs(), event, texture_delta - attenuation, attenuation

    def _structured_cues(self, first, second):
        match, band_match = _reciprocal_match(
            torch.stack(first[1:], 1), torch.stack(second[1:], 1), 2, self.score_floor)
        lh_match, hl_match, hh_match = band_match.split(1, 1)
        low = self.low_cues(first[0], second[0], self.attenuation_cap)
        lh = self.directional_cues(first[1], second[1], (3, 1), lh_match, self.attenuation_cap)
        hl = self.directional_cues(first[2], second[2], (1, 3), hl_match, self.attenuation_cap)
        direction_change = (lh[1] + hl[1]).mean(1, keepdim=True)
        high_strength = _average((first[3].abs() + second[3].abs()).mean(1, keepdim=True))
        support = direction_change / (direction_change + high_strength + _EPS)
        hh = self.diagonal_cues(first[3], second[3], hh_match, support, self.attenuation_cap)
        return (low, lh, hl, hh), match

    def forward(self, a, b, diagnostics=None):
        first, second = undecimated_haar(a), undecimated_haar(b)
        bands, match = self._structured_cues(first, second)
        outputs = []
        for name, encoder, (raw, primary, secondary, attenuation) in zip(_BANDS, self.encoders, bands):
            output, evidence = encoder(raw, primary, secondary)
            outputs.append(output)
            if diagnostics is not None:
                with torch.no_grad():
                    diagnostics[f'{name}_raw_mean'] = raw.mean()
                    diagnostics[f'{name}_enhancement_mean'] = evidence.mean()
                    diagnostics[f'{name}_attenuation_mean'] = attenuation.mean()
                    diagnostics[f'{name}_attenuation_ratio'] = (
                        attenuation.sum() / (attenuation + (primary if name == 'll' else secondary)).sum().clamp_min(_EPS))
        if diagnostics is not None:
            diagnostics['match_mean'] = match.mean()
        return self.merge(torch.cat(outputs, 1))


@MODELS.register_module()
class RVSAFrequencyDifference(nn.Module):
    """Four paired RVSA depths in, four independent frequency change grids out."""

    def __init__(self, in_channels=(768,) * 4, width=32, out_channels=64,
                 record_diagnostics=False,
                 match_score_floor=_DEFAULT_MATCH_FLOOR, attenuation_cap=_DEFAULT_ATTENUATION_CAP):
        super().__init__()
        if len(in_channels) != 4 or min(*in_channels, width, out_channels) < 1:
            raise ValueError('Expected four positive RVSA input widths and positive output widths')
        if not 0 <= match_score_floor < 1 or not 0 <= attenuation_cap < 1:
            raise ValueError('Expected FDM score floor and attenuation cap in [0, 1)')
        self.inputs = nn.ModuleList(nn.Conv2d(c, width, 1, bias=False) for c in in_channels)
        self.bands = _FrequencyBands(width, match_score_floor, attenuation_cap)
        self.outputs = nn.ModuleList(nn.Conv2d(width, out_channels, 1, bias=False) for _ in in_channels)
        self.record_diagnostics = record_diagnostics
        self.last_diagnostics = {}

    def forward(self, feat_from, feat_to):
        if len(feat_from) != 4 or len(feat_to) != 4:
            raise ValueError('Expected four RVSA feature maps per time')
        if feat_from[0].ndim != 4:
            raise ValueError('Expected BCHW RVSA feature maps')
        batch, _, height, width = feat_from[0].shape
        if min(batch, height, width) < 1:
            raise ValueError('Expected a nonempty batch and token grid')
        results, diagnostics = [], {}
        for i, (project, output, a, b) in enumerate(zip(self.inputs, self.outputs, feat_from, feat_to)):
            if a.shape != (batch, project.in_channels, height, width) or b.shape != a.shape:
                raise ValueError('Expected paired RVSA features on one common token grid')
            first, second = project(torch.cat((a, b), 0)).chunk(2, 0)
            stats = {} if self.record_diagnostics else None
            frequency = output(self.bands(first, second, stats))
            results.append(frequency)
            if stats is not None:
                stats['output_rms'] = frequency.detach().float().square().mean().sqrt()
                diagnostics.update({f'depth_{i}_{name}': value for name, value in stats.items()})
        self.last_diagnostics = diagnostics
        return tuple(results)
