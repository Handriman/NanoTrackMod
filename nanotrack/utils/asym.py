"""Training helpers for the template-conditioned AsymNanoTrack backbone."""

import torch
import torch.nn as nn


def is_asym_model(model):
    return bool(getattr(model.backbone, 'is_template_conditioned', False))


def build_asym_optimizer(model, base_lr, layers_lr, train_epoch,
                         current_epoch, momentum, weight_decay):
    """Build the staged optimizer while keeping modulation active from D1."""
    if not is_asym_model(model):
        raise TypeError('build_asym_optimizer requires an AsymNanoTrack model')

    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for module in model.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    qk_parameters = []
    modulation = []
    alphas = []
    for module_name in ('mod8', 'mod9'):
        module = getattr(model.backbone, module_name)
        for name, parameter in module.named_parameters():
            parameter.requires_grad = True
            if name == 'alpha':
                alphas.append(parameter)
            elif name.startswith('q.') or name.startswith('k.'):
                qk_parameters.append(parameter)
            else:
                modulation.append(parameter)

    feature_parameters = []
    if current_epoch >= train_epoch:
        for parameter in model.backbone.features.parameters():
            parameter.requires_grad = True
            feature_parameters.append(parameter)
        for module in model.backbone.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.train()

    groups = [
        {
            'params': qk_parameters,
            'lr': base_lr * model.backbone.qk_lr_mult,
            'weight_decay': weight_decay,
            'group_name': 'qk',
        },
        {
            'params': modulation,
            'lr': base_lr,
            'weight_decay': weight_decay,
            'group_name': 'v_pw_dw',
        },
        {
            'params': alphas,
            'lr': base_lr * model.backbone.alpha_lr_mult,
            'weight_decay': 0.0,
            'group_name': 'alpha',
        },
    ]
    if feature_parameters:
        groups.append({
            'params': feature_parameters,
            'lr': layers_lr * base_lr,
            'weight_decay': weight_decay,
            'group_name': 'features',
        })
    if hasattr(model, 'neck'):
        groups.append({
            'params': model.neck.parameters(),
            'lr': base_lr,
            'weight_decay': weight_decay,
            'group_name': 'neck',
        })
    groups.append({
        'params': model.ban_head.parameters(),
        'lr': base_lr,
        'weight_decay': weight_decay,
        'group_name': 'ban',
    })
    return torch.optim.SGD(groups, momentum=momentum,
                           weight_decay=weight_decay)


def transfer_optimizer_state(previous_optimizer, optimizer):
    """Preserve momentum/history for parameter objects shared by optimizers."""
    current_parameters = {
        parameter
        for group in optimizer.param_groups
        for parameter in group['params']
    }
    for parameter, state in previous_optimizer.state.items():
        if parameter in current_parameters:
            optimizer.state[parameter] = state
