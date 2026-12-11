"""Check the corrected FSF supervision using the actual HT configuration."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.nn import functional as F
from mmengine import Config, MessageHub
from mmengine.registry import init_default_scope
from mmengine.structures import PixelData
from mmseg.structures import SegDataSample
from opencd.registry import MODELS
from modules.losses.fsf_loss_ops import parameter_scnp, batch_symmetric_tversky
from modules.losses.pixel_uncertainty import uncertainty_preference
from r0_resume_validation import R0ResumeValidationHook


def make_case():
    label = torch.zeros(1, 1, 24, 24, dtype=torch.long)
    label[..., 5:19, 5:19] = 1
    label[..., :2, :] = 255
    p = torch.where(label == 1, .38, .1)
    p[..., 5:19, 5:10] = .83
    p[..., 14:17, 14:17] = .08
    strength = torch.linspace(6, 16, 24).view(1, 1, 1, 24).expand_as(p).clone()
    strength[..., 14:17, 14:17] = 40
    evidence = torch.cat((p * strength, (1 - p) * strength), 1).clamp_min(1).requires_grad_()
    a, b = evidence.chunk(2, 1)
    return evidence, torch.cat((evidence, a / (a + b), a + b), 1), label


def main():
    root = Path(sys.argv[1])
    init_default_scope('opencd')
    config = Config.fromfile(
        root / 'configs/fsf.py')
    criterion = MODELS.build(config.model.decode_head.loss_decode)
    evidence, output, label = make_case()
    if '--ddp' in sys.argv:
        torch.distributed.init_process_group('gloo')
        if torch.distributed.get_rank() == 1:
            label = torch.full_like(label, 255)
        total = criterion(output, label, curr_epoch=120)[0]
        grad, = torch.autograd.grad(total, evidence)
        d = criterion.reedl_diagnostics
        assert total.isfinite() and grad.isfinite().all()
        assert bool(grad.count_nonzero()) == (torch.distributed.get_rank() == 0)
        assert d['pixel_fit_grad_adjusted'] > 0
        torch.testing.assert_close(d['pixel_fit_grad_adjusted'], d['pixel_region_grad_adjusted'])
        print('PASS two-rank gradient transfer with a fully ignored rank', flush=True)
        torch.distributed.destroy_process_group()
        return
    for epoch, aux, ramp in ((1, 0., 0.), (50, 0., 0.), (60, .15625, 0.),
                             (70, .5, 0.), (90, 1., 0.), (105, 1., .5), (120, 1., 1.)):
        result = criterion(output, label, curr_epoch=epoch, curr_step=0)
        d = criterion.reedl_diagnostics
        assert d['scnp_aux_weight'] == aux and d['pixel_ramp'] == ramp
        assert 0 < d['region_weight_protected'] <= .5
        fit = d['reedl_base'] + aux * d['scnp_fit'] + d['pixel_fit_delta']
        region = d['region_weight_protected'] * (d['raw_region'] + aux * d['scnp_region'])
        torch.testing.assert_close(result[2], fit)
        torch.testing.assert_close(result[4], region + d['pixel_region_delta'])
        torch.testing.assert_close(result[0], result[2] + result[4])
        if epoch == 90:
            base = result
        if ramp:
            assert d['pixel_fit_grad_adjusted'] > 0
            torch.testing.assert_close(d['pixel_fit_grad_adjusted'], d['pixel_region_grad_adjusted'])
            assert (d['pixel_fit_grad_adjusted'] + d['pixel_region_grad_adjusted']
                    <= criterion.pixel_grad_budget * d['pixel_base_grad_norm'])
    grad, = torch.autograd.grad(result[0], evidence, retain_graph=True)
    assert grad.isfinite().all()
    a, b = evidence.chunk(2, 1)
    sa, sb = parameter_scnp(a, b, label)
    valid = label != 255
    q = uncertainty_preference(a + b, label)
    assert q.max() > 0 and q.min() < 0 and not q.requires_grad
    assert (q[..., 14:17, 14:17] < 0).all() and not q[~valid].count_nonzero()
    padded_q = uncertainty_preference(F.pad(a + b, (0, 48, 0, 48), value=60.),
                                      F.pad(label, (0, 48, 0, 48), value=0))
    torch.testing.assert_close(padded_q[..., :24, :24][label == 1], q[label == 1])
    singleton = torch.zeros_like(label)
    singleton[..., 14, 14] = 1
    single_q = uncertainty_preference(a + b, singleton)
    assert single_q[..., 14, 14].item() == 0
    torch.testing.assert_close(uncertainty_preference(10 * (a + b), label), q)
    nearly_flat = 40 + torch.linspace(0, .001, 24).view(1, 1, 1, 24).expand_as(label)
    assert uncertainty_preference(nearly_flat, label).abs().max() < 2e-5
    fit_weights = valid * torch.where(label == 1, 3., 1.)
    p, ps = a / (a + b), sa / (sa + sb)
    fit_expected = sum((2 * (pred - (label == 1).float()).square() * fit_weights
                        * (1 - d['pixel_fit_scale'] * q)).sum() / fit_weights.sum()
                       for pred in (p, ps))
    region_adjusted = sum(batch_symmetric_tversky(
        pred, label, .3, .7, pixel_weight=1 + q) for pred in (p, ps))
    region_expected = ((1 - d['pixel_region_scale']) * base[4]
                       + d['pixel_region_scale'] * d['region_weight_protected'] * region_adjusted)
    torch.testing.assert_close(result[2], fit_expected)
    torch.testing.assert_close(result[4], region_expected)
    print('PASS signed uncertainty weighting in both raw and SCNP branches')

    cached = {name: getattr(criterion, name).clone()
              for name in ('transfer_scales', 'pixel_scales')}
    assert cached['pixel_scales'].min() > 0
    for value in (0, 255):
        total = criterion(output, torch.full_like(label, value), curr_epoch=120)[0]
        grad, = torch.autograd.grad(total, evidence, retain_graph=True)
        d = criterion.reedl_diagnostics
        assert total.isfinite() and grad.isfinite().all()
        torch.testing.assert_close(d['pixel_fit_grad_adjusted'], d['pixel_region_grad_adjusted'])
        if value == 255:
            assert total == 0 and not grad.count_nonzero()
            assert d['pixel_fit_grad_adjusted'] == d['pixel_region_grad_adjusted'] == 0
            torch.testing.assert_close(criterion.pixel_scales, before_ignore, rtol=0, atol=0)
        else:
            before_ignore = criterion.pixel_scales.clone()
    p = output[:, 2:3].detach()
    flat_evidence = torch.cat((p, 1 - p), 1).mul(40).clamp_min(1).requires_grad_()
    flat_output = torch.cat((flat_evidence, p, torch.full_like(p, 40)), 1)
    criterion(flat_output, label, curr_epoch=120)
    assert criterion.reedl_diagnostics['pixel_fit_grad_adjusted'] == 0
    torch.testing.assert_close(criterion.pixel_scales, before_ignore, rtol=0, atol=0)
    with torch.no_grad():
        criterion.eval()
        restored = MODELS.build(config.model.decode_head.loss_decode).eval()
        restored.load_state_dict(criterion.state_dict())
        held = criterion.pixel_scales.clone()
        logged = criterion(output, label, curr_epoch=120)[0]
        assert logged.isfinite() and criterion.reedl_diagnostics['pixel_transfer_measured'] == 0
        torch.testing.assert_close(restored(output, label, curr_epoch=120)[0], logged)
        torch.testing.assert_close(criterion.pixel_scales, held, rtol=0, atol=0)
        hub = MessageHub.get_current_instance()
        for completed in (50, 90, 120):
            hub.update_info('epoch', completed)

            def replay():
                criterion(output, label)
                d = criterion.reedl_diagnostics
                expected = criterion.schedule(completed)
                torch.testing.assert_close(d['scnp_aux_weight'], evidence.new_tensor(expected[0]))
                torch.testing.assert_close(d['pixel_ramp'], evidence.new_tensor(expected[1]))

            runner = SimpleNamespace(epoch=completed, message_hub=hub, logger=Mock(),
                                     train_loop=SimpleNamespace(val_interval=10),
                                     val_loop=SimpleNamespace(run=Mock(side_effect=replay)))
            R0ResumeValidationHook()._replay_boundary(runner)
            runner.val_loop.run.assert_called_once()
            assert hub.get_info('epoch') == completed
    print('PASS empty foreground, no-signal EMA, restored validation and resume replay')

    model = MODELS.build(config.model).train()
    inputs = torch.randn(1, 6, 256, 256)
    mask = torch.zeros(1, 256, 256, dtype=torch.long)
    mask[:, 72:140, 93:157] = 1
    sample = SegDataSample(
        metainfo=dict(img_shape=(256, 256), ori_shape=(256, 256),
                      pad_shape=(256, 256), padding_size=(0, 0, 0, 0)),
        gt_sem_seg=PixelData(data=mask))
    hub = MessageHub.get_current_instance()
    hub.update_info('epoch', 119)
    hub.update_info('cur_iter', 49)
    hub.update_info('max_iters', 4000)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        losses = model.loss(inputs, [sample])
    assert all(term.isfinite().all() for term in losses.values())
    total, _ = model.parse_losses(losses)
    torch.testing.assert_close(total, losses['decode.edl_loss'])
    total.backward()
    for layer in (model.decode_head.conv_seg, model.neck, model.backbone):
        grads = [p.grad for p in layer.parameters() if p.grad is not None]
        assert all(grad.isfinite().all() for grad in grads)
        assert any(grad.count_nonzero() for grad in grads)
    print('PASS corrected FSF full BF16 forward and backward at epoch 120')


if __name__ == '__main__':
    main()
