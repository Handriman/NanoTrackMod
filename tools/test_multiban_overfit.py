#!/usr/bin/env python3
"""Deterministic small-set overfit check for MultiBAN integration."""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())

from nanotrack.core.config import cfg
from nanotrack.datasets.dataset import BANDataset
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.utils.model_load import load_pretrain


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def disable_augmentations():
    for section in (cfg.DATASET.TEMPLATE, cfg.DATASET.SEARCH):
        section.SHIFT = 0
        section.SCALE = 0
        section.BLUR = 0
        section.FLIP = 0
        section.COLOR = 0
    cfg.DATASET.NEG = 0
    cfg.DATASET.GRAY = 0


def cache_batches(batch_size, num_batches):
    loader = DataLoader(
        BANDataset(), batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False)
    cached = []
    for index, batch in enumerate(loader):
        cached.append({
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in batch.items()
        })
        if index + 1 == num_batches:
            break
    if len(cached) != num_batches:
        raise RuntimeError('could not cache the requested number of batches')
    return cached


def branch_outputs(model, batch, device):
    model.eval()
    with torch.no_grad():
        template = batch['template'].to(device)
        search = batch['search'].to(device)
        zf = model.neck(model.backbone(template))
        xf = model.neck(model.backbone(search))
        cls_outputs, loc_outputs = model.ban_head.forward_branches(zf, xf)
        return [
            (cls.detach().cpu().clone(), loc.detach().cpu().clone())
            for cls, loc in zip(cls_outputs, loc_outputs)
        ]


def grad_norm(module):
    squared = None
    for param in module.parameters():
        if param.grad is None:
            continue
        value = param.grad.detach().float().norm(2).pow(2)
        squared = value if squared is None else squared + value
    return 0.0 if squared is None else squared.sqrt().item()


def main():
    parser = argparse.ArgumentParser(
        description='Overfit MultiBAN on a deterministic cached mini-set.')
    parser.add_argument(
        '--config', default='models/config/configv3_multiban2_D1.yaml')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--num-batches', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--min-loss-drop', type=float, default=0.20)
    parser.add_argument('--optimizer', choices=('adam', 'sgd'), default='adam')
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--grad-clip', type=float, default=10.0)
    parser.add_argument(
        '--train-bn', action='store_true',
        help='Update BatchNorm statistics; disabled by default for tiny batches')
    parser.add_argument('--seed', type=int, default=123456)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--report', default='')
    args = parser.parse_args()

    if args.steps < args.window * 2:
        raise SystemExit('--steps must be at least twice --window')
    if not 4 <= args.num_batches <= 8:
        raise SystemExit('--num-batches must be between 4 and 8')

    seed_everything(args.seed)
    cfg.merge_from_file(args.config)
    disable_augmentations()
    cfg.TRAIN.EPOCH = 1
    cached = cache_batches(args.batch_size, args.num_batches)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    model = ModelBuilder().to(device)
    if cfg.BACKBONE.PRETRAINED:
        load_pretrain(model.backbone, cfg.BACKBONE.PRETRAINED)
    for param in model.backbone.parameters():
        param.requires_grad = False

    trainable_params = list(model.neck.parameters()) + \
        list(model.ban_head.parameters())
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            trainable_params, lr=args.lr,
            weight_decay=cfg.TRAIN.WEIGHT_DECAY)
    else:
        optimizer = torch.optim.SGD(
            trainable_params, lr=args.lr, momentum=cfg.TRAIN.MOMENTUM,
            weight_decay=cfg.TRAIN.WEIGHT_DECAY)

    before_outputs = branch_outputs(model, cached[0], device)
    before_cls_logits = model.ban_head.cls_fusion_logits.detach().clone()
    before_loc_logits = model.ban_head.loc_fusion_logits.detach().clone()
    losses = []
    max_grad_norms = {
        'branch0': 0.0,
        'branch1': 0.0,
        'adapter': 0.0,
        'cls_fusion_logits': 0.0,
        'loc_fusion_logits': 0.0,
    }

    model.train()
    if not args.train_bn:
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
    for step in range(args.steps):
        batch = cached[step % len(cached)]
        optimizer.zero_grad()
        outputs = model(batch)
        loss = outputs['total_loss']
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss at step {}'.format(step))
        loss.backward()

        max_grad_norms['branch0'] = max(
            max_grad_norms['branch0'], grad_norm(model.ban_head.branches[0]))
        max_grad_norms['branch1'] = max(
            max_grad_norms['branch1'], grad_norm(model.ban_head.branches[1]))
        max_grad_norms['adapter'] = max(
            max_grad_norms['adapter'], grad_norm(model.neck.downsample2))
        max_grad_norms['cls_fusion_logits'] = max(
            max_grad_norms['cls_fusion_logits'],
            model.ban_head.cls_fusion_logits.grad.detach().norm().item())
        max_grad_norms['loc_fusion_logits'] = max(
            max_grad_norms['loc_fusion_logits'],
            model.ban_head.loc_fusion_logits.grad.detach().norm().item())

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        losses.append({
            'cls': outputs['cls_loss'].detach().item(),
            'loc': outputs['loc_loss'].detach().item(),
        })

    after_outputs = branch_outputs(model, cached[0], device)
    first_cls = np.mean([item['cls'] for item in losses[:args.window]])
    last_cls = np.mean([item['cls'] for item in losses[-args.window:]])
    first_loc = np.mean([item['loc'] for item in losses[:args.window]])
    last_loc = np.mean([item['loc'] for item in losses[-args.window:]])
    cls_drop = 1.0 - last_cls / first_cls
    loc_drop = 1.0 - last_loc / first_loc

    branch_changes = []
    for before, after in zip(before_outputs, after_outputs):
        branch_changes.append({
            'cls_max_abs': (after[0] - before[0]).abs().max().item(),
            'loc_max_abs': (after[1] - before[1]).abs().max().item(),
        })

    cls_logit_change = (
        model.ban_head.cls_fusion_logits.detach() - before_cls_logits
    ).abs().max().item()
    loc_logit_change = (
        model.ban_head.loc_fusion_logits.detach() - before_loc_logits
    ).abs().max().item()
    cls_weights, loc_weights = model.ban_head.fusion_weights()

    checks = {
        'cls_loss_drop': bool(cls_drop >= args.min_loss_drop),
        'loc_loss_drop': bool(loc_drop >= args.min_loss_drop),
        'all_gradients_nonzero': bool(all(
            value > 0 for value in max_grad_norms.values())),
        'branch_outputs_changed': bool(all(
            item['cls_max_abs'] > 0 and item['loc_max_abs'] > 0
            for item in branch_changes)),
        'fusion_logits_changed': bool(cls_logit_change > 0 and
                                      loc_logit_change > 0),
        'fusion_not_collapsed': bool(
            cls_weights.max().item() < 0.999 and
            loc_weights.max().item() < 0.999),
    }
    report = {
        'passed': all(checks.values()),
        'optimizer': args.optimizer,
        'learning_rate': args.lr,
        'grad_clip': args.grad_clip,
        'batch_norm_training': args.train_bn,
        'checks': checks,
        'loss': {
            'initial_cls': first_cls,
            'final_cls': last_cls,
            'cls_drop': cls_drop,
            'initial_loc': first_loc,
            'final_loc': last_loc,
            'loc_drop': loc_drop,
        },
        'max_grad_norms': max_grad_norms,
        'branch_changes': branch_changes,
        'fusion_logit_change': {
            'cls': cls_logit_change,
            'loc': loc_logit_change,
        },
        'fusion_weights': {
            'cls': cls_weights.detach().cpu().tolist(),
            'loc': loc_weights.detach().cpu().tolist(),
        },
    }
    print(json.dumps(report, indent=2))
    if args.report:
        report_dir = os.path.dirname(args.report)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.report, 'w', encoding='utf-8') as report_file:
            json.dump(report, report_file, indent=2)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
