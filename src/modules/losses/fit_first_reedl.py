"""FSF three-stage Re-EDL, joint SCNP and uncertainty weighting."""
import torch
from torch import nn
from mmengine import MessageHub
from opencd.registry import MODELS

from .fsf_loss_ops import (
    _smoothstep, balance_transfer, batch_symmetric_tversky,
    ddp_sum_with_local_grad, evidence_gradient_energy, parameter_scnp,
)
from .pixel_uncertainty import uncertainty_preference


@MODELS.register_module()
class FitFirstReEDLLoss(nn.Module):
    """Consume [alpha, beta, p, S] from a two-class Softplus + 1 head."""

    loss_name = 'edl_loss'

    def __init__(self, ignore_index, region_base, foreground_fit_weight,
                 foreground_gradient_focus, early_region_grad_limit,
                 region_grad_limit, region_release_start, stage_boundaries,
                 pixel_transfer_epochs, pixel_grad_budget, gradient_probe_interval):
        super().__init__()
        if not 0 <= region_release_start < stage_boundaries[0] < stage_boundaries[1]:
            raise ValueError('Expected ordered release and stage boundaries')
        if pixel_transfer_epochs <= 0 or not 0 <= pixel_grad_budget <= 1:
            raise ValueError('Invalid pixel transition or gradient budget')
        if not (0 < region_base <= 1 and 0 < early_region_grad_limit <= region_grad_limit
                and foreground_fit_weight >= 1 and foreground_gradient_focus >= 1):
            raise ValueError('Invalid Fit or Region weighting')
        self.ignore_index = ignore_index
        self.region_base = region_base
        self.foreground_fit_weight = foreground_fit_weight
        self.foreground_gradient_focus = foreground_gradient_focus
        self.early_region_grad_limit = early_region_grad_limit
        self.region_grad_limit = region_grad_limit
        self.region_release_start = region_release_start
        self.stage_boundaries = stage_boundaries
        self.pixel_transfer_epochs = pixel_transfer_epochs
        self.pixel_grad_budget = pixel_grad_budget
        self.gradient_probe_interval = gradient_probe_interval
        self.register_buffer('transfer_scales', torch.ones(2))
        self.register_buffer('pixel_scales', torch.zeros(2))
        self.last_stats = {}
        self.reedl_diagnostics = {}

    def schedule(self, epoch):
        """Return the SCNP multiplier and the uncertainty ramp for a one-based epoch."""
        second, third = self.stage_boundaries
        return (_smoothstep((epoch - second) / (third - second)),
                _smoothstep((epoch - third) / self.pixel_transfer_epochs))

    def _transfer_pixel_gradients(self, base, fit_adjustment, region_adjustment,
                                  inputs, logit_factors):
        if not (self.training and torch.is_grad_enabled() and base.requires_grad):
            return self.pixel_scales.detach().clone(), base.new_zeros(3)

        gradients = [torch.autograd.grad(term, inputs, retain_graph=True)
                     for term in (base, fit_adjustment, region_adjustment)]
        energy = torch.stack([evidence_gradient_energy(pair, logit_factors) for pair in gradients])
        with torch.no_grad():
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(energy)
                energy /= torch.distributed.get_world_size()
            norms = energy.sqrt()
            base_norm, fit_norm, region_norm = norms
            # Bound the sum of both changes even if the gradients oppose each other.
            common = torch.minimum(fit_norm, region_norm)
            common = torch.minimum(common, .5 * self.pixel_grad_budget * base_norm)
            scales = common / norms[1:].clamp_min(1e-12)
            usable = norms.isfinite().all() & (norms.min() > 1e-12)
            scales = torch.where(usable, scales, 0.)
            # A flat uncertainty map or an all-ignore batch has no transfer
            # measurement. Keep the previous estimate for no-grad validation.
            self.pixel_scales.lerp_(torch.where(usable, scales, self.pixel_scales), .1)
        return scales, norms

    def _gradient_probe(self, weighted_fit, weighted_region, alpha, beta, p, label):
        # Measure the weighted training terms on the evidence outputs only.
        # Recover d Softplus(z)/dz = 1-exp(-e) from e=concentration-1.
        inputs = (alpha, beta)
        fit_grad = torch.autograd.grad(weighted_fit, inputs, retain_graph=True)
        region_grad = torch.autograd.grad(weighted_region, inputs, retain_graph=True)
        with torch.no_grad():
            slopes = -torch.expm1(-(torch.cat(inputs, 1) - 1).clamp_min(0))
            fit_logit = torch.cat(fit_grad, 1) * slopes
            region_logit = torch.cat(region_grad, 1) * slopes
            foreground = label == 1
            missed = foreground & (p < .10)
            sums = torch.stack((fit_logit.square().sum(), region_logit.square().sum(),
                                (fit_logit * region_logit).sum(),
                                (fit_logit.square() * foreground).sum(),
                                (region_logit.square() * foreground).sum(),
                                (fit_logit[:, :1] * missed).sum(),
                                (region_logit[:, :1] * missed).sum(), missed.sum()))
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(sums)
            fit_sq, region_sq, dot, fit_fg, region_fg, miss_fit, miss_region, count = sums
            return dict(probe_fit_norm=fit_sq.sqrt(), probe_region_norm=region_sq.sqrt(),
                        probe_cosine=dot / (fit_sq * region_sq).sqrt().clamp_min(1e-20),
                        probe_fit_fg_norm=fit_fg.sqrt(), probe_region_fg_norm=region_fg.sqrt(),
                        probe_low_p_count=count,
                        probe_fit_low_p_push=-miss_fit / count.clamp_min(1),
                        probe_region_low_p_push=-miss_region / count.clamp_min(1))

    def forward(self, outputs, label, curr_epoch=None, curr_step=None,
                max_step=None, ignore_index=None, **kwargs):
        if kwargs.get('weight') is not None:
            raise ValueError('FitFirstReEDLLoss does not support pixel sampling weights')
        if label.ndim == 3:
            label = label.unsqueeze(1)
        if outputs.ndim != 4 or outputs.shape[1] != 4 or label.shape != outputs[:, :1].shape:
            raise ValueError('Expected [B,4,H,W] EDL output and matching label')
        if ignore_index is not None and ignore_index != self.ignore_index:
            raise ValueError('Inconsistent ignore_index')
        if curr_epoch is None:
            curr_epoch = MessageHub.get_current_instance().get_info('epoch') + 1

        aux_weight, pixel_ramp = self.schedule(curr_epoch)
        alpha, beta, _, _ = outputs.float().chunk(4, 1)
        strength = alpha + beta
        p = alpha / strength
        invalid = (label != self.ignore_index) & (label != 0) & (label != 1)
        label = label.masked_fill(invalid, self.ignore_index)
        valid = label != self.ignore_index
        foreground = label == 1
        sync = self.training and torch.distributed.is_initialized()
        fit_weight = valid * (1 + (self.foreground_fit_weight - 1) * foreground.float())
        fit_error = 2 * (p - foreground.float()).square()
        fit_map = fit_error * fit_weight
        scnp_p = None
        scnp_fit_map = torch.zeros_like(fit_map)
        if aux_weight:
            a, b = parameter_scnp(alpha, beta, label, self.ignore_index)
            scnp_p = a / (a + b)
            scnp_fit_map = 2 * (scnp_p - foreground.float()).square() * fit_weight

        low_uncertainty = strength.detach() > 20
        false_negative = foreground & (p.detach() <= .5)
        false_positive = valid & ~foreground & (p.detach() > .5)
        totals = torch.stack((fit_map.sum(), scnp_fit_map.sum(), fit_weight.sum(),
                              (fit_weight * foreground).sum(), invalid.sum(), valid.sum(),
                              (fit_error.detach() * valid).sum(),
                              (low_uncertainty & false_negative).sum(), false_negative.sum(),
                              (low_uncertainty & false_positive).sum(), false_positive.sum()))
        if sync:
            totals = ddp_sum_with_local_grad(totals)
        (fit_sum, scnp_fit_sum, fit_mass, fit_fg_mass, invalid_labels, valid_count,
         raw_fit_sum, low_u_fn, fn, low_u_fp, fp) = totals.unbind()
        fit_normalizer = fit_mass.clamp_min(1)
        fit, scnp_fit = fit_sum / fit_normalizer, scnp_fit_sum / fit_normalizer
        zero = p.sum() * 0
        raw_region = batch_symmetric_tversky(
            p, label, ignore_index=self.ignore_index, distributed=sync)
        scnp_region = zero if scnp_p is None else batch_symmetric_tversky(
            scnp_p, label, ignore_index=self.ignore_index, distributed=sync)
        logit_factors = None
        if self.training:
            with torch.no_grad():
                focus = (1 + (self.foreground_gradient_focus - 1) * foreground.float()).sqrt()
                logit_factors = tuple(-torch.expm1(-(value.detach() - 1).clamp_min(0)) * focus
                                      for value in (alpha, beta))
        scales, norms = balance_transfer(
            fit, raw_region, alpha, beta, self.transfer_scales, training=self.training,
            logit_factors=logit_factors)
        reliable_guard = norms.isfinite().all() & (norms.min() > 1e-12)
        guard_scale = torch.where(reliable_guard, scales[1], self.transfer_scales[1])
        release = _smoothstep((curr_epoch - self.region_release_start) /
                              (self.stage_boundaries[0] - self.region_release_start))
        region_limit = self.early_region_grad_limit + release * (
            self.region_grad_limit - self.early_region_grad_limit)
        protected_region = (region_limit * guard_scale).clamp_max(self.region_base)

        weighted_fit = fit + aux_weight * scnp_fit
        weighted_region = protected_region * (raw_region + aux_weight * scnp_region)
        use_transfer = bool(pixel_ramp and self.pixel_grad_budget)
        fit_delta, region_delta = zero, zero
        preference = zero.detach()
        pixel_scales, pixel_norms = p.new_zeros(2), p.new_zeros(3)
        if use_transfer:
            preference = uncertainty_preference(strength, label)
            # Both fits use the same spatial preference and original denominator.
            fit_adjustment_sum = -((fit_map + scnp_fit_map) * preference).sum()
            if sync:
                fit_adjustment_sum = ddp_sum_with_local_grad(fit_adjustment_sum)
            fit_adjustment = fit_adjustment_sum / fit_normalizer
            adjusted_region = sum(batch_symmetric_tversky(
                prediction, label, .3, .7, ignore_index=self.ignore_index,
                pixel_weight=1 + preference, distributed=sync)
                for prediction in (p, scnp_p))
            region_adjustment = protected_region * (adjusted_region - raw_region - scnp_region)
            pixel_scales, pixel_norms = self._transfer_pixel_gradients(
                weighted_fit + weighted_region, fit_adjustment, region_adjustment,
                (alpha, beta), logit_factors)
            fit_delta = pixel_ramp * pixel_scales[0] * fit_adjustment
            region_delta = pixel_ramp * pixel_scales[1] * region_adjustment
            weighted_fit = weighted_fit + fit_delta
            weighted_region = weighted_region + region_delta
        total = weighted_fit + weighted_region
        stats = dict(
            reedl=weighted_fit, reedl_base=fit, weighted_region=weighted_region,
            raw_region=raw_region, scnp_fit=scnp_fit, scnp_region=scnp_region,
            scnp_aux_weight=p.new_tensor(aux_weight),
            fit_fg_weight_share=fit_fg_mass / fit_normalizer,
            region_weight_protected=protected_region, region_guard_scale=guard_scale,
            region_grad_limit=p.new_tensor(region_limit), region_release_ramp=p.new_tensor(release),
            fit_balance_scale=scales[0], region_balance_scale=scales[1],
            invalid_label_count=invalid_labels, pixel_ramp=p.new_tensor(pixel_ramp),
            pixel_fit_scale=pixel_scales[0], pixel_region_scale=pixel_scales[1],
            pixel_preference_min=preference.min(), pixel_preference_max=preference.max(),
            pixel_fit_delta=fit_delta, pixel_region_delta=region_delta,
            pixel_transfer_measured=p.new_tensor(
                self.training and torch.is_grad_enabled() and use_transfer),
            pixel_fit_grad_adjusted=pixel_ramp * pixel_scales[0] * pixel_norms[1],
            pixel_region_grad_adjusted=pixel_ramp * pixel_scales[1] * pixel_norms[2],
            fixed_raw_objective=raw_fit_sum / valid_count.clamp_min(1) + self.region_base * raw_region,
            low_u_fn_count=low_u_fn, fn_count=fn, low_u_fp_count=low_u_fp, fp_count=fp)
        if self.training:
            stats.update(fit_grad_norm=norms[0], region_grad_norm=norms[1],
                         pixel_base_grad_norm=pixel_norms[0],
                         pixel_fit_grad_norm=pixel_norms[1], pixel_region_grad_norm=pixel_norms[2])
        interval = self.gradient_probe_interval
        if (interval and self.training and fit.requires_grad and curr_step is not None
                and (curr_step < 2 or (curr_step + 1) % interval == 0)):
            stats.update(self._gradient_probe(weighted_fit, weighted_region, alpha, beta, p, label))
            main_and_aux = self._gradient_probe(
                fit + protected_region * raw_region,
                aux_weight * (scnp_fit + protected_region * scnp_region),
                alpha, beta, p, label)
            stats.update(probe_main_norm=main_and_aux['probe_fit_norm'],
                         probe_scnp_aux_norm=main_and_aux['probe_region_norm'],
                         probe_main_scnp_cosine=main_and_aux['probe_cosine'])
        self.reedl_diagnostics = {key: value.detach() for key, value in stats.items()}
        if self.training:
            values = torch.stack(tuple(self.reedl_diagnostics.values())).tolist()
            self.last_stats = dict(zip(stats, values))
            if self.last_stats['invalid_label_count']:
                raise ValueError('Expected binary change labels 0/1 or ignore label 255')
        # Keep the vendor head's five-slot interface. The EDL head mixin
        # replaces the legacy diagnostic names with reedl_diagnostics.
        return total, zero.detach(), weighted_fit, zero.detach(), weighted_region
