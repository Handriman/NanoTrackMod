import pytest
import torch

from nanotrack.models.backbone.mobile_v3 import mobilenetv3_small_v3
from nanotrack.models.backbone.mobile_v3_asym import (
    TemplateConditionedModulation, mobilenetv3_small_v3_asym)
from nanotrack.utils.asym import (build_asym_optimizer,
                                  transfer_optimizer_state)
from nanotrack.utils.model_load import load_asym_backbone_imagenet


def test_asym_preserves_features_keyspace_and_fixed_kv_shapes():
    baseline = mobilenetv3_small_v3(used_layers=[4]).eval()
    asym = mobilenetv3_small_v3_asym(used_layers=[4]).eval()
    baseline_keys = {
        key for key in baseline.state_dict() if key.startswith('features.')}
    asym_keys = {
        key for key in asym.state_dict() if key.startswith('features.')}
    assert asym_keys == baseline_keys
    assert tuple(asym.alpha8.shape) == (1, 1, 1, 1)
    assert tuple(asym.alpha9.shape) == (1, 1, 1, 1)
    assert asym.alpha8.item() == pytest.approx(0.1)
    assert asym.alpha9.item() == pytest.approx(0.1)

    with torch.no_grad():
        raw_z9, k8, v8, k9, v9 = asym.encode_template(
            torch.randn(1, 3, 127, 127))
        raw_x9 = asym.encode_search(
            torch.randn(1, 3, 255, 255), k8, v8, k9, v9)
    assert tuple(raw_z9.shape) == (1, 96, 8, 8)
    assert tuple(raw_x9.shape) == (1, 96, 16, 16)
    for tensor in (k8, v8, k9, v9):
        assert tuple(tensor.shape) == (1, 4, 64, 8)
    diagnostics = asym.modulation_diagnostics()
    for level in (8, 9):
        for head in range(4):
            for metric in ('logits_abs_max', 'logits_rms', 'entropy',
                           'mean_max_probability'):
                key = 'mod{}/attention_head{}_{}'.format(
                    level, head, metric)
                assert key in diagnostics
                assert diagnostics[key].numel() == 1
                assert torch.isfinite(diagnostics[key])


def test_qk_scale_is_initialization_only_and_does_not_scale_v():
    torch.manual_seed(19)
    unscaled = mobilenetv3_small_v3_asym(
        used_layers=[4], qk_init_scale=1.0)
    torch.manual_seed(19)
    scaled = mobilenetv3_small_v3_asym(
        used_layers=[4], qk_init_scale=0.1)
    assert torch.allclose(
        scaled.mod8.q.weight, unscaled.mod8.q.weight * 0.1)
    assert torch.allclose(
        scaled.mod9.k.weight, unscaled.mod9.k.weight * 0.1)
    assert torch.equal(scaled.mod8.v.weight, unscaled.mod8.v.weight)
    before = scaled.mod8.q.weight.detach().clone()
    with torch.no_grad():
        template = scaled.encode_template(torch.randn(1, 3, 127, 127))
        scaled.encode_search(
            torch.randn(1, 3, 255, 255), *template[1:])
    assert torch.equal(before, scaled.mod8.q.weight)


def test_alpha_zero_is_bit_exact_and_full_modulation_backward_is_finite():
    torch.manual_seed(7)
    baseline = mobilenetv3_small_v3(used_layers=[4]).eval()
    asym = mobilenetv3_small_v3_asym(used_layers=[4]).eval()
    asym.features.load_state_dict(baseline.features.state_dict())
    template = torch.randn(1, 3, 127, 127)
    search = torch.randn(1, 3, 255, 255)

    with torch.no_grad():
        asym.alpha8.zero_()
        asym.alpha9.zero_()
        raw_z9, k8, v8, k9, v9 = asym.encode_template(template)
        raw_x9 = asym.encode_search(search, k8, v8, k9, v9)
        assert torch.equal(raw_z9, baseline(template))
        assert torch.equal(raw_x9, baseline(search))
        asym.alpha8.fill_(0.1)
        asym.alpha9.fill_(0.1)

    raw_z9, k8, v8, k9, v9 = asym.encode_template(template)
    raw_x9 = asym.encode_search(search, k8, v8, k9, v9)
    (raw_x9.square().mean() + raw_z9.square().mean()).backward()
    for level in (8, 9):
        module = getattr(asym, 'mod{}'.format(level))
        for name in ('q', 'k', 'v', 'pw', 'dw'):
            gradient = getattr(module, name).weight.grad
            assert gradient is not None
            assert torch.isfinite(gradient).all()
            assert gradient.abs().max() > 0
        assert module.alpha.grad is not None
        assert torch.isfinite(module.alpha.grad).all()
        assert module.alpha.grad.abs().max() > 0


def test_modulation_forces_fp32_under_autocast_and_avoids_overflow():
    torch.manual_seed(11)
    module = TemplateConditionedModulation(48).train()
    template = torch.randn(1, 48, 8, 8) * 1000.0
    search = torch.randn(1, 48, 16, 16) * 1000.0
    with torch.autocast(device_type='cpu', dtype=torch.float16):
        k, v = module.template_kv(template)
        output = module(search, k, v)
    assert k.dtype == torch.float32
    assert v.dtype == torch.float32
    assert output.dtype == torch.float32
    assert torch.isfinite(k).all()
    assert torch.isfinite(v).all()
    assert torch.isfinite(output).all()
    for value in module.diagnostics().values():
        assert torch.isfinite(value).all()


def test_differential_imagenet_audit_accepts_only_modulation_missing(tmp_path):
    baseline = mobilenetv3_small_v3(used_layers=[4])
    checkpoint = dict(baseline.state_dict())
    checkpoint['classifier.unused_tail'] = torch.ones(3)
    checkpoint_path = tmp_path / 'imagenet.pth'
    audit_path = tmp_path / 'audit.json'
    torch.save(checkpoint, checkpoint_path)
    asym = mobilenetv3_small_v3_asym(used_layers=[4])
    _, report = load_asym_backbone_imagenet(
        asym, str(checkpoint_path), {'used_layers': [4]}, str(audit_path))
    assert report['validation']['passed']
    assert report['baseline']['unused'] == ['classifier.unused_tail']
    assert report['asym']['unused'] == report['baseline']['unused']
    assert set(report['asym']['missing']) == set(
        report['validation']['expected_asym_missing'])
    assert audit_path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_differential_imagenet_audit_supports_cuda_target(tmp_path):
    baseline = mobilenetv3_small_v3(used_layers=[4])
    checkpoint_path = tmp_path / 'imagenet_cuda.pth'
    torch.save(baseline.state_dict(), checkpoint_path)
    asym = mobilenetv3_small_v3_asym(used_layers=[4]).cuda()
    _, report = load_asym_backbone_imagenet(
        asym, str(checkpoint_path), {'used_layers': [4]})
    assert report['validation']['passed']
    assert next(asym.parameters()).device.type == 'cuda'


def test_optimizer_keeps_alpha_decay_free_and_transfers_stage_state():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super(TinyModel, self).__init__()
            self.backbone = mobilenetv3_small_v3_asym(used_layers=[4])
            self.neck = torch.nn.Conv2d(96, 96, 1)
            self.ban_head = torch.nn.Conv2d(96, 6, 1)

    model = TinyModel()
    optimizer0 = build_asym_optimizer(
        model, base_lr=0.005, layers_lr=0.1, train_epoch=10,
        current_epoch=0, momentum=0.9, weight_decay=1e-4)
    groups0 = {group['group_name']: group for group in optimizer0.param_groups}
    assert set(groups0) == {'qk', 'v_pw_dw', 'alpha', 'neck', 'ban'}
    assert groups0['qk']['lr'] == pytest.approx(0.0005)
    assert groups0['v_pw_dw']['lr'] == pytest.approx(0.005)
    assert groups0['alpha']['weight_decay'] == 0.0
    assert groups0['alpha']['lr'] == pytest.approx(0.00005)
    assert all(not parameter.requires_grad
               for parameter in model.backbone.features.parameters())
    assert all(parameter.requires_grad
               for parameter in model.backbone.mod8.parameters())
    alpha = model.backbone.alpha8
    optimizer0.state[alpha]['momentum_buffer'] = torch.full_like(alpha, 3.0)

    optimizer10 = build_asym_optimizer(
        model, base_lr=0.005, layers_lr=0.1, train_epoch=10,
        current_epoch=10, momentum=0.9, weight_decay=1e-4)
    transfer_optimizer_state(optimizer0, optimizer10)
    groups10 = {
        group['group_name']: group for group in optimizer10.param_groups}
    assert groups10['features']['lr'] == pytest.approx(0.0005)
    assert groups10['alpha']['weight_decay'] == 0.0
    assert torch.equal(
        optimizer10.state[alpha]['momentum_buffer'],
        torch.full_like(alpha, 3.0))
    assert all(parameter.requires_grad
               for parameter in model.backbone.features.parameters())
