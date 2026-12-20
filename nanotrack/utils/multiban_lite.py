"""Staged optimization policy for MultiBAN-Lite training."""

import torch
import torch.nn as nn


GROUP_NAMES = ('backbone', 'f9', 'f8_lite', 'fusion')


def is_multiban_lite(model):
    return hasattr(model, 'ban_head') and \
        model.ban_head.__class__.__name__ == 'MultiBANLite'


def build_multiban_lite_optimizer(model, base_lr, momentum, weight_decay):
    if not is_multiban_lite(model):
        raise TypeError('expected a model with a MultiBANLite head')

    fusion = [model.ban_head.cls_fusion_logits,
              model.ban_head.loc_fusion_logits]
    groups = [
        {'name': 'backbone', 'params': list(model.backbone.parameters())},
        {'name': 'f9', 'params': list(model.ban_head.branches[1].parameters())},
        {'name': 'f8_lite',
         'params': list(model.ban_head.branches[0].parameters())},
        {'name': 'fusion', 'params': fusion},
    ]
    grouped_ids = [id(parameter) for group in groups
                   for parameter in group['params']]
    if len(grouped_ids) != len(set(grouped_ids)):
        raise RuntimeError('MultiBAN-Lite optimizer groups overlap')
    model_ids = {id(parameter) for parameter in model.parameters()}
    missing_ids = model_ids - set(grouped_ids)
    if missing_ids:
        missing_names = [name for name, parameter in model.named_parameters()
                         if id(parameter) in missing_ids]
        raise RuntimeError(
            'parameters outside the four optimizer groups: {}'.format(
                missing_names))
    for group in groups:
        group['lr'] = float(base_lr)
    return torch.optim.SGD(groups, momentum=momentum,
                           weight_decay=weight_decay)


def stage_multipliers(epoch):
    if epoch < 0:
        raise ValueError('epoch cannot be negative')
    if epoch < 10:
        return {'backbone': 0.0, 'f9': 1.0,
                'f8_lite': 1.0, 'fusion': 0.0}
    return {'backbone': 0.1, 'f9': 1.0,
            'f8_lite': 1.0, 'fusion': 0.05}


def _set_trainable(module, trainable):
    for parameter in module.parameters():
        parameter.requires_grad = trainable
    module.train(trainable)
    if not trainable:
        for child in module.modules():
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                child.eval()


def apply_multiban_lite_stage(model, optimizer, epoch, global_lr):
    """Apply modes, gradients and LR multipliers after ``model.train()``."""
    if not is_multiban_lite(model):
        raise TypeError('expected a model with a MultiBANLite head')
    multipliers = stage_multipliers(epoch)
    backbone_trainable = multipliers['backbone'] != 0
    f9_trainable = multipliers['f9'] != 0
    _set_trainable(model.backbone, backbone_trainable)
    _set_trainable(model.ban_head.branches[1], f9_trainable)
    _set_trainable(model.ban_head.branches[0], True)
    model.ban_head.set_fusion_mode('learned')
    for parameter in (model.ban_head.cls_fusion_logits,
                      model.ban_head.loc_fusion_logits):
        parameter.requires_grad = multipliers['fusion'] != 0
    model.ban_head.set_epoch(epoch)

    groups = {group.get('name'): group for group in optimizer.param_groups}
    if set(groups) != set(GROUP_NAMES):
        raise RuntimeError('optimizer must contain exactly {}'.format(
            GROUP_NAMES))
    for name, multiplier in multipliers.items():
        groups[name]['lr'] = float(global_lr) * multiplier
        groups[name]['lr_multiplier'] = multiplier
    return multipliers


def prepare_multiban_lite_epoch(model, optimizer, scheduler, epoch):
    """Execute the required train/policy/schedule ordering for an epoch."""
    model.train()
    # Apply policy once to establish requires_grad and frozen BN modes before
    # resolving the epoch's global schedule value.
    apply_multiban_lite_stage(model, optimizer, epoch, global_lr=0.0)
    scheduler.step(epoch)
    global_lr = float(scheduler.get_cur_lr())
    apply_multiban_lite_stage(model, optimizer, epoch, global_lr=global_lr)
    return global_lr
