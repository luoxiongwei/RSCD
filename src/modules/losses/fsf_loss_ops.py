"""Operators shared by the active FSF loss terms."""
import torch
from torch.nn import functional as F


def parameter_scnp(a, b, label, ignore=255, kernel=3):
    """Pool the correct parameter down and the incorrect parameter up.

    This is a project-specific Beta adaptation, not official SCNP. It preserves
    the unit prior, not the center's S. Its auxiliary u is never used at inference.
    Opposite-label/ignored neighbours cannot win. Thin labelled foreground is
    retained; neither boundary erosion nor high-u masking is applied.
    """
    if kernel < 1 or kernel % 2 != 1:
        raise ValueError('kernel must be positive and odd')
    valid = label != ignore
    radius=kernel//2
    limit=torch.finfo(a.dtype).max
    def pool(x, cls, minimum):
        mask=(label==cls)&valid
        filled=x.masked_fill(~mask,limit if minimum else -limit)
        padded=F.pad(filled,(radius,)*4,mode='replicate')
        return -F.max_pool2d(-padded,kernel,1) if minimum else F.max_pool2d(padded,kernel,1)
    pa=torch.where(label==1,pool(a,1,True),pool(a,0,False))
    pb=torch.where(label==1,pool(b,1,False),pool(b,0,True))
    return torch.where(valid,pa,a),torch.where(valid,pb,b)


def ddp_sum_with_local_grad(stats):
    """Global statistics with local gradients scaled for DDP's averaging."""
    summed = stats.detach().clone()
    torch.distributed.all_reduce(summed)
    return summed + (stats - stats.detach()) * torch.distributed.get_world_size()


def batch_symmetric_tversky(p_hat, label, fp_weight=0.3, fn_weight=0.7,
                            ignore_index=255, eps=1e-6, pixel_weight=None, distributed=False):
    """Native-batch two-class Tversky; background FP/FN weights are swapped.

    Exclude ignored pixels in BOTH class statistics. No per-image/empty-class
    reweighting is introduced. Half-epsilon gives native Dice equivalence at
    weights 0.5/0.5 on fully valid inputs.

    Raw change labels are binary. Invalid borders introduced by augmentation
    use ignore_index and must not become true background after complementing.
    """
    if label.ndim == 3:
        label = label.unsqueeze(1)
    if label.shape != p_hat.shape:
        raise ValueError('Label and probability shapes must match')
    dtype = torch.float64 if p_hat.dtype == torch.float64 else torch.float32
    mask = (label != ignore_index).to(dtype)
    if pixel_weight is not None:
        if pixel_weight.shape != mask.shape:
            raise ValueError('Pixel weights must match the probability shape')
        mask = mask * pixel_weight.detach().to(dtype)
    p = p_hat.to(dtype)
    y = (label == 1).to(dtype)
    statistics = []
    penalties = []
    for probability, target, fp, fn in (
            (p, y, fp_weight, fn_weight),
            (1 - p, 1 - y, fn_weight, fp_weight)):
        tp = (probability * target * mask).sum()
        fp_mass = (probability * (1 - target) * mask).sum()
        fn_mass = ((1 - probability) * target * mask).sum()
        statistics.extend((tp, fp_mass, fn_mass))
        penalties.append((fp, fn))
    if distributed:
        statistics = ddp_sum_with_local_grad(torch.stack(statistics)).unbind()
    losses = []
    for offset, (fp, fn) in zip((0, 3), penalties):
        tp, fp_mass, fn_mass = statistics[offset:offset + 3]
        losses.append(1 - (tp + eps * 0.5) /
                      (tp + fp * fp_mass + fn * fn_mass + eps * 0.5))
    return (losses[0] + losses[1]) * 0.5


def _smoothstep(value):
    value = min(1., max(0., value))
    return value * value * (3 - 2 * value)


def evidence_gradient_energy(gradients, logit_factors=None):
    if logit_factors is not None:
        gradients = (gradient * factor for gradient, factor in zip(gradients, logit_factors))
    return sum(gradient.detach().float().square().sum() for gradient in gradients)


def balance_transfer(fit, region, alpha, beta, transfer_scales, *, training, logit_factors=None):
    """Measure transfer in evidence-gradient units and cache scales for eval."""
    if not (training and torch.is_grad_enabled() and fit.requires_grad):
        return transfer_scales.detach().clone(), alpha.new_zeros(2)

    # Stop at the evidence tensors, without traversing model parameters.
    inputs = (alpha, beta)
    fit_grad = torch.autograd.grad(fit, inputs, retain_graph=True)
    region_grad = torch.autograd.grad(region, inputs, retain_graph=True)
    with torch.no_grad():
        energies = torch.stack(tuple(
            evidence_gradient_energy(gradients, logit_factors)
            for gradients in (fit_grad, region_grad)))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(energies)
            energies /= torch.distributed.get_world_size()
        norms = energies.sqrt()
        # Equalize only the gradient increment induced by reweighting.
        scales = norms.min() / norms.clamp_min(1e-12)
        usable = norms.isfinite().all() & (norms.min() > 1e-12)
        update = torch.where(usable, scales, transfer_scales)
        transfer_scales.lerp_(update, .1)
    return scales, norms
