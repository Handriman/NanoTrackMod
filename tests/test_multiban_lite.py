import copy

import pytest
import torch
import torch.nn as nn

from nanotrack.models.head.ban_v3 import (
    DepthwiseBAN, LiteDepthwiseBAN, MultiBANLite)
from nanotrack.utils.model_load import load_multiban_lite_baseline
from nanotrack.utils.model_load import capture_rng_state, restore_from
from nanotrack.utils.multiban_lite import (
    build_multiban_lite_optimizer, prepare_multiban_lite_epoch)


def _features(batch=1):
    torch.manual_seed(7)
    return ([torch.randn(batch, 48, 8, 8),
             torch.randn(batch, 96, 8, 8)],
            [torch.randn(batch, 48, 16, 16),
             torch.randn(batch, 96, 16, 16)])


def _dw_blocks(tower):
    return sum(isinstance(module, nn.Conv2d) and
               module.kernel_size == (3, 3) and
               module.groups == module.in_channels
               for module in tower)


def test_multiban_lite_architecture_outputs_and_bbox_clamp():
    head = MultiBANLite().eval()
    assert isinstance(head.branches[0], LiteDepthwiseBAN)
    assert isinstance(head.branches[1], DepthwiseBAN)
    assert head.branches[0].down_cls[0].in_channels == 112
    assert head.branches[0].down_reg[0].out_channels == 48
    assert _dw_blocks(head.branches[0].cls_tower) == 2
    assert _dw_blocks(head.branches[0].bbox_tower) == 2
    assert _dw_blocks(head.branches[1].cls_tower) == 6
    assert _dw_blocks(head.branches[1].bbox_tower) == 6
    assert head.branches[0].cls_aux.out_channels == 2
    assert head.branches[0].loc_aux.out_channels == 4

    z_features, x_features = _features()
    with torch.no_grad():
        cls_outputs, loc_outputs = head.forward_branches(
            z_features, x_features)
    assert [tuple(value.shape) for value in cls_outputs] == \
        [(1, 2, 15, 15), (1, 2, 15, 15)]
    assert [tuple(value.shape) for value in loc_outputs] == \
        [(1, 4, 15, 15), (1, 4, 15, 15)]
    for value in loc_outputs:
        assert torch.isfinite(value).all()
        assert (value > 0).all()
        assert value.max() <= torch.exp(torch.tensor(10.0))
        assert value.min() >= torch.exp(torch.tensor(-10.0))


def test_multiban_lite_fusion_is_explicit_linear_weighted_sum():
    head = MultiBANLite().eval()
    cls_weights, loc_weights = head.fusion_weights()
    expected_weights = torch.tensor([0.3, 0.7])
    assert torch.allclose(cls_weights, expected_weights, atol=1e-6)
    assert torch.allclose(loc_weights, expected_weights, atol=1e-6)

    z_features, x_features = _features()
    with torch.no_grad():
        cls_outputs, loc_outputs = head.forward_branches(
            z_features, x_features)
        cls, loc = head(z_features, x_features)
    assert torch.allclose(
        cls, cls_outputs[0] * cls_weights[0] +
        cls_outputs[1] * cls_weights[1])
    assert torch.allclose(
        loc, loc_outputs[0] * loc_weights[0] +
        loc_outputs[1] * loc_weights[1])
    for diagnostic_mode in ('equal', 'branch0'):
        head.set_fusion_mode(diagnostic_mode)
        assert head.fusion_mode == diagnostic_mode


class _TinyBaseline(nn.Module):
    def __init__(self):
        super(_TinyBaseline, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        self.ban_head = DepthwiseBAN(96, 96)


class _TinyLite(nn.Module):
    def __init__(self):
        super(_TinyLite, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        self.ban_head = MultiBANLite()


def test_strict_baseline_import_preserves_f8_and_matches_f9(tmp_path):
    torch.manual_seed(3)
    baseline = _TinyBaseline().eval()
    target = _TinyLite().eval()
    f8_before = copy.deepcopy(target.ban_head.branches[0].state_dict())
    checkpoint = tmp_path / 'baseline.pth'
    torch.save({
        'epoch': 59,
        'state_dict': baseline.state_dict(),
        'optimizer': {'must_not': 'load'},
        'rng_state': {'must_not': 'load'},
    }, checkpoint)

    load_multiban_lite_baseline(target, str(checkpoint))
    for key, value in f8_before.items():
        assert torch.equal(value, target.ban_head.branches[0].state_dict()[key])
    assert torch.equal(
        target.ban_head.cls_fusion_logits, torch.tensor([-0.7, 0.7]))

    z = torch.randn(1, 96, 8, 8)
    x = torch.randn(1, 96, 16, 16)
    with torch.no_grad():
        expected = baseline.ban_head(z, x)
        actual = target.ban_head.branches[1](z, x)
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])


class _Schedule:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.last_epoch = -1

    def step(self, epoch):
        self.last_epoch = epoch

    def get_cur_lr(self):
        return 0.01 * (0.9 ** self.last_epoch)

    def state_dict(self):
        return {'last_epoch': self.last_epoch}

    def load_state_dict(self, state):
        self.last_epoch = state['last_epoch']


def _optimizer_model():
    model = _TinyLite()
    optimizer = build_multiban_lite_optimizer(
        model, base_lr=0.01, momentum=0.9, weight_decay=0.0)
    return model, optimizer, _Schedule(optimizer)


def _parameter_loss(optimizer):
    terms = [parameter.flatten()[0]
             for group in optimizer.param_groups
             for parameter in group['params'] if parameter.requires_grad]
    return torch.stack(terms).sum()


@pytest.mark.parametrize(
    'epoch,expected_lrs,trainable', [
        (0, [0.0, 0.01, 0.01, 0.0], [False, True, True, False]),
        (5, [0.0, 0.01 * 0.9 ** 5,
             0.01 * 0.9 ** 5, 0.0],
         [False, True, True, False]),
        (10, [0.01 * 0.9 ** 10 * 0.1,
              0.01 * 0.9 ** 10,
              0.01 * 0.9 ** 10, 0.01 * 0.9 ** 10 * 0.05],
         [True, True, True, True]),
    ])
def test_staged_policy_modes_gradients_and_lrs(epoch, expected_lrs,
                                                trainable):
    model, optimizer, scheduler = _optimizer_model()
    prepare_multiban_lite_epoch(model, optimizer, scheduler, epoch)
    assert [group['name'] for group in optimizer.param_groups] == \
        ['backbone', 'f9', 'f8_lite', 'fusion']
    assert [group['lr'] for group in optimizer.param_groups] == \
        pytest.approx(expected_lrs)
    assert [all(parameter.requires_grad for parameter in group['params'])
            for group in optimizer.param_groups] == trainable
    assert model.backbone.training is trainable[0]
    assert model.ban_head.branches[1].training is trainable[1]
    assert model.ban_head.branches[0].training
    for module in model.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.training is trainable[0]


def test_frozen_groups_gain_momentum_only_after_unfreeze():
    model, optimizer, scheduler = _optimizer_model()
    initial_logits = model.ban_head.cls_fusion_logits.detach().clone()
    initial_weights = model.ban_head.fusion_weights()[0].detach().clone()
    prepare_multiban_lite_epoch(model, optimizer, scheduler, 0)
    optimizer.zero_grad()
    _parameter_loss(optimizer).backward()
    optimizer.step()
    states_by_name = {
        group['name']: any(parameter in optimizer.state
                           for parameter in group['params'])
        for group in optimizer.param_groups}
    assert states_by_name == {
        'backbone': False, 'f9': True, 'f8_lite': True, 'fusion': False}
    assert torch.equal(initial_logits, model.ban_head.cls_fusion_logits)
    assert torch.equal(initial_weights, model.ban_head.fusion_weights()[0])

    prepare_multiban_lite_epoch(model, optimizer, scheduler, 5)
    optimizer.zero_grad()
    _parameter_loss(optimizer).backward()
    optimizer.step()
    assert any(parameter in optimizer.state
               for parameter in optimizer.param_groups[1]['params'])
    assert not any(parameter in optimizer.state
                   for parameter in optimizer.param_groups[3]['params'])
    assert torch.equal(initial_logits, model.ban_head.cls_fusion_logits)
    assert torch.equal(initial_weights, model.ban_head.fusion_weights()[0])

    prepare_multiban_lite_epoch(model, optimizer, scheduler, 10)
    optimizer.zero_grad()
    _parameter_loss(optimizer).backward()
    optimizer.step()
    assert any(parameter in optimizer.state
               for parameter in optimizer.param_groups[0]['params'])
    assert any(parameter in optimizer.state
               for parameter in optimizer.param_groups[1]['params'])
    assert any(parameter in optimizer.state
               for parameter in optimizer.param_groups[3]['params'])


@pytest.mark.parametrize('saved_epoch,next_epoch,new_groups', [
    (4, 5, ()),
    (9, 10, ('backbone', 'fusion')),
])
def test_resume_across_stage_boundaries(tmp_path, saved_epoch, next_epoch,
                                        new_groups):
    model, optimizer, scheduler = _optimizer_model()
    prepare_multiban_lite_epoch(model, optimizer, scheduler, saved_epoch)
    optimizer.zero_grad()
    _parameter_loss(optimizer).backward()
    optimizer.step()
    checkpoint_path = tmp_path / 'resume.pth'
    torch.save({
        'epoch': saved_epoch + 1,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': scheduler.state_dict(),
        'rng_state': capture_rng_state(),
    }, checkpoint_path)

    resumed_model, resumed_optimizer, resumed_scheduler = _optimizer_model()
    resumed_model, resumed_optimizer, completed = restore_from(
        resumed_model, resumed_optimizer, str(checkpoint_path),
        lr_scheduler=resumed_scheduler)
    assert completed == next_epoch
    assert resumed_scheduler.last_epoch == saved_epoch
    global_lr = prepare_multiban_lite_epoch(
        resumed_model, resumed_optimizer, resumed_scheduler, next_epoch)
    assert resumed_scheduler.last_epoch == next_epoch
    multipliers = {'backbone': 0.1 if next_epoch >= 10 else 0.0,
                   'f9': 1.0, 'f8_lite': 1.0,
                   'fusion': 0.05 if next_epoch >= 10 else 0.0}
    for group in resumed_optimizer.param_groups:
        assert group['lr'] == pytest.approx(
            global_lr * multipliers[group['name']])

    group_map = {group['name']: group
                 for group in resumed_optimizer.param_groups}
    for name in new_groups:
        assert not any(parameter in resumed_optimizer.state
                       for parameter in group_map[name]['params'])
    assert any(parameter in resumed_optimizer.state
               for parameter in group_map['f8_lite']['params'])
    resumed_optimizer.zero_grad()
    _parameter_loss(resumed_optimizer).backward()
    resumed_optimizer.step()
    for name in new_groups:
        assert any(parameter in resumed_optimizer.state
                   for parameter in group_map[name]['params'])
    assert resumed_model.backbone.training is (next_epoch >= 10)
    assert resumed_model.ban_head.branches[1].training


@pytest.mark.local_checkpoint
def test_baseline_checkpoint_audit():
    from pathlib import Path

    checkpoint_path = (Path(__file__).resolve().parents[1] /
                       'models/snapshot/baseline_2/checkpoint_e59.pth')
    try:
        # This opt-in audit reads a trusted local training checkpoint, including
        # its NumPy RNG state, rather than a tensor-only state dictionary.
        checkpoint = torch.load(
            checkpoint_path, map_location='cpu', weights_only=False)
    except FileNotFoundError:
        pytest.skip('local evaluated baseline checkpoint is unavailable')
    assert checkpoint['epoch'] == 59
    assert not checkpoint_path.with_name('checkpoint_e60.pth').exists()
