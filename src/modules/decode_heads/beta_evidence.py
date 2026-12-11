"""FP32 projection for heads that share the Beta evidence output contract."""

import torch
from torch.nn import functional as F


def project_beta_evidence(classifier, features, *, logit_scale=None, align_corners=False):
    with torch.autocast(device_type=features.device.type, enabled=False):
        logits = classifier(features.to(classifier.weight.dtype)).float()
        if logit_scale is not None:
            logits = F.interpolate(logits, scale_factor=logit_scale, mode='bilinear',
                                   align_corners=align_corners)
        alpha, beta = (F.softplus(logits) + 1.).split(1, dim=1)
        strength = alpha + beta
        p = alpha / (strength + 1e-8)
    return torch.cat((alpha, beta, p, strength), dim=1)
