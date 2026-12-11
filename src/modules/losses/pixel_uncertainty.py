"""Class-wise uncertainty weights for FSF."""
import torch


@torch.no_grad()
def uncertainty_preference(strength, label):
    """Signed pixel preference relative to the same class in the same image."""
    finite = strength.isfinite() & (strength > 0)
    u = torch.where(finite, 2 / strength, 0.).clamp(0, 1)
    preference = torch.zeros_like(u)
    precision = torch.finfo(u.dtype)
    for cls in (0, 1):
        mask = (label == cls) & finite
        count = mask.sum(dim=(-2, -1), keepdim=True)
        mass = count.clamp_min(1)
        mean = (u * mask).sum(dim=(-2, -1), keepdim=True) / mass
        centered = (u - mean) * mask
        scale = u + mean
        # Discard floating-point noise without a statistical threshold.
        centered = torch.where(centered.abs() > precision.eps * scale, centered, 0.)
        # A small relative difference stays small. Leave each pixel's share
        # out of the adjustment when its class has very little support.
        support = (count - 1).clamp_min(0) / mass
        preference += support * centered / scale.clamp_min(precision.tiny)
    return preference
