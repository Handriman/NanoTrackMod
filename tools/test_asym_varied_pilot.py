#!/usr/bin/env python3
"""Run a production-style varied-batch numerical pilot for Asym D1."""

import argparse
import json
import math
import os
import random
import statistics
import sys

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())

from nanotrack.core.config import cfg
from nanotrack.datasets.dataset import BANDataset
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.utils.asym import build_asym_optimizer
from nanotrack.utils.lr_scheduler import build_lr_scheduler
from nanotrack.utils.model_load import load_asym_backbone_imagenet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def modulation_gradient_checks(model):
    checks = {}
    for level in (8, 9):
        module = getattr(model.backbone, 'mod{}'.format(level))
        for name in ('q', 'k', 'v', 'pw', 'dw'):
            gradients = [
                parameter.grad.detach().float().reshape(-1)
                for parameter in getattr(module, name).parameters()
                if parameter.grad is not None]
            values = torch.cat(gradients) if gradients else None
            checks['mod{}/{}'.format(level, name)] = bool(
                values is not None and torch.isfinite(values).all() and
                values.norm().item() > 0.0)
        gradient = module.alpha.grad
        checks['mod{}/alpha'.format(level)] = bool(
            gradient is not None and torch.isfinite(gradient).all() and
            gradient.detach().float().norm().item() > 0.0)
    return checks


def update_longest(value, current, longest):
    current = current + 1 if value else 0
    return current, max(longest, current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default='models/config/configv3_asym_D1.yaml')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=0,
                        help='0 uses TRAIN.BATCH_SIZE')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=123456)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--report',
                        default='reports/asym_varied_pilot.json')
    parser.add_argument('--smoke', action='store_true',
                        help='Allow fewer than 500 steps for code smoke tests')
    args = parser.parse_args()
    if args.steps < 500 and not args.smoke:
        parser.error('a qualified varied-batch pilot requires >=500 steps')

    seed_everything(args.seed)
    cfg.merge_from_file(args.config)
    if args.device == 'auto':
        device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    cfg.CUDA = device.type == 'cuda'
    batch_size = args.batch_size or cfg.TRAIN.BATCH_SIZE

    dataset = BANDataset()
    loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=args.num_workers,
        pin_memory=device.type == 'cuda')
    iterator = iter(loader)
    model = ModelBuilder().to(device).float().train()
    report_directory = os.path.dirname(args.report)
    if report_directory:
        os.makedirs(report_directory, exist_ok=True)
    load_asym_backbone_imagenet(
        model.backbone, cfg.BACKBONE.PRETRAINED,
        baseline_kwargs=dict(cfg.BACKBONE.KWARGS),
        audit_path=os.path.join(
            report_directory or '.', 'asym_pilot_imagenet_audit.json'))
    optimizer = build_asym_optimizer(
        model, cfg.TRAIN.BASE_LR, cfg.BACKBONE.LAYERS_LR,
        cfg.BACKBONE.TRAIN_EPOCH, 0, cfg.TRAIN.MOMENTUM,
        cfg.TRAIN.WEIGHT_DECAY)
    # _LRScheduler applies epoch zero during construction. Calling step(0)
    # again before the first optimizer step is redundant and emits misleading
    # ordering/deprecation warnings on current PyTorch.
    build_lr_scheduler(optimizer, epochs=cfg.TRAIN.EPOCH)
    amp_enabled = bool(device.type == 'cuda' and cfg.TRAIN.AMP)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    rows = []
    finite = True
    failure_reason = None
    gradient_checks = {}
    optimizer_steps = 0
    amp_overflow_steps = []
    amp_overflow_current = 0
    amp_overflow_longest = 0
    abrupt_loss_spikes = []
    ratio_below_half = {8: 0, 9: 0}
    ratio_above_one_current = {8: 0, 9: 0}
    ratio_above_one_longest = {8: 0, 9: 0}
    saturated_current = {8: 0, 9: 0}
    saturated_longest = {8: 0, 9: 0}
    max_alpha = {8: 0.0, 9: 0.0}
    max_ratio = {8: 0.0, 9: 0.0}

    for step in range(args.steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        optimizer.zero_grad()
        with torch.amp.autocast(
                device_type=device.type, enabled=amp_enabled):
            outputs = model(batch)
            loss = outputs['total_loss']
        loss_value = loss.detach().float().item()
        if not math.isfinite(loss_value):
            finite = False
            failure_reason = 'non-finite loss at batch {}'.format(step + 1)
            break

        diagnostics = model.backbone.modulation_diagnostics()
        row = {'step': step + 1, 'loss': loss_value}
        for name, value in diagnostics.items():
            row[name] = value.detach().float().item()
        rows.append(row)

        if len(rows) > 20:
            rolling = statistics.median(
                item['loss'] for item in rows[-21:-1])
            if loss_value > rolling * 5.0 and loss_value > rolling + 0.5:
                abrupt_loss_spikes.append({
                    'step': step + 1,
                    'loss': loss_value,
                    'previous_20_median': rolling,
                })

        for level in (8, 9):
            ratio = row['mod{}/scaled_modulation_ratio'.format(level)]
            alpha = row['mod{}/alpha_abs'.format(level)]
            ratio_below_half[level] += int(ratio < 0.5)
            max_ratio[level] = max(max_ratio[level], ratio)
            max_alpha[level] = max(max_alpha[level], alpha)
            ratio_above_one_current[level], \
                ratio_above_one_longest[level] = update_longest(
                    ratio > 1.0, ratio_above_one_current[level],
                    ratio_above_one_longest[level])
            all_heads_saturated = all(
                row['mod{}/attention_head{}_entropy'.format(level, head)]
                <= 0.01 and
                row['mod{}/attention_head{}_mean_max_probability'.format(
                    level, head)] >= 0.99
                for head in range(4))
            saturated_current[level], saturated_longest[level] = \
                update_longest(
                    all_heads_saturated, saturated_current[level],
                    saturated_longest[level])

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        candidate_gradient_checks = modulation_gradient_checks(model)
        gradient_norm = clip_grad_norm_(model.parameters(),
                                        cfg.TRAIN.GRAD_CLIP)
        gradient_norm_finite = bool(torch.isfinite(gradient_norm).item())
        scale_before = float(scaler.get_scale())
        if not amp_enabled and not gradient_norm_finite:
            finite = False
            failure_reason = (
                'non-finite gradient norm at batch {}'.format(step + 1))
            break
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())

        # A high initial dynamic-loss scale can legitimately overflow an AMP
        # backward. GradScaler then skips optimizer.step() and lowers its
        # scale. This is recovery, not model divergence, so keep sampling and
        # require a subsequent accepted step with finite modulation gradients.
        amp_overflow = bool(amp_enabled and scale_after < scale_before)
        row['gradient_norm'] = float(gradient_norm.detach().float().item())
        row['amp_scale_before'] = scale_before
        row['amp_scale_after'] = scale_after
        row['amp_overflow'] = amp_overflow
        if amp_overflow:
            amp_overflow_steps.append(step + 1)
            amp_overflow_current += 1
            amp_overflow_longest = max(
                amp_overflow_longest, amp_overflow_current)
            continue

        amp_overflow_current = 0
        if not gradient_norm_finite:
            finite = False
            failure_reason = (
                'non-finite unscaled gradient norm on an accepted optimizer '
                'step at batch {}'.format(step + 1))
            break
        optimizer_steps += 1
        row['optimizer_step'] = optimizer_steps
        if not gradient_checks:
            gradient_checks = candidate_gradient_checks

    completed = len(rows)
    window = min(50, completed)
    first_loss = statistics.median(
        item['loss'] for item in rows[:window]) if rows else math.inf
    last_loss = statistics.median(
        item['loss'] for item in rows[-window:]) if rows else math.inf
    level_summary = {}
    warnings = []
    for level in (8, 9):
        fraction_below = ratio_below_half[level] / max(1, completed)
        level_summary['mod{}'.format(level)] = {
            'ratio_fraction_below_0_5': fraction_below,
            'ratio_max': max_ratio[level],
            'ratio_above_1_longest_run': ratio_above_one_longest[level],
            'alpha_abs_max': max_alpha[level],
            'all_heads_saturated_longest_run': saturated_longest[level],
        }
        if max_alpha[level] > 0.2:
            warnings.append(
                'mod{} alpha exceeded 0.2 ({:.6f})'.format(
                    level, max_alpha[level]))
        if max_ratio[level] >= 0.5:
            warnings.append(
                'mod{} contribution ratio reached {:.6f}'.format(
                    level, max_ratio[level]))

    checks = {
        'qualified_step_count': optimizer_steps >= 500 or args.smoke,
        'all_steps_completed': completed == args.steps,
        'finite_loss_and_gradients': finite,
        'amp_overflow_recovered': (
            not amp_overflow_steps or optimizer_steps > 0),
        'amp_overflow_rate_below_0_05': (
            not amp_enabled or args.smoke or
            len(amp_overflow_steps) / max(1, completed) <= 0.05),
        'first_backward_all_modulation_gradients_nonzero':
            bool(gradient_checks) and all(gradient_checks.values()),
        'loss_has_no_5x_spikes': not abrupt_loss_spikes,
        'loss_did_not_diverge': last_loss <= first_loss * 1.25,
        'ratio_usually_below_0_5': all(
            value['ratio_fraction_below_0_5'] >= 0.95
            for value in level_summary.values()),
        'no_sustained_ratio_above_1': all(
            value['ratio_above_1_longest_run'] < 3
            for value in level_summary.values()),
        'alpha_below_0_3': all(
            value['alpha_abs_max'] <= 0.3
            for value in level_summary.values()),
        'attention_not_saturated_on_all_heads': all(
            value['all_heads_saturated_longest_run'] < 3
            for value in level_summary.values()),
    }
    report = {
        'passed': all(checks.values()),
        'config': os.path.abspath(args.config),
        'seed': args.seed,
        'device': str(device),
        'amp': amp_enabled,
        'batch_size': batch_size,
        'requested_steps': args.steps,
        'completed_steps': completed,
        'successful_optimizer_steps': optimizer_steps,
        'amp_scaler': {
            'enabled': amp_enabled,
            'overflow_steps': amp_overflow_steps,
            'overflow_count': len(amp_overflow_steps),
            'overflow_longest_run': amp_overflow_longest,
            'final_scale': float(scaler.get_scale()),
        },
        'failure_reason': failure_reason,
        'optimizer_groups': [
            {
                'name': group.get('group_name'),
                'lr': float(group['lr']),
                'weight_decay': float(group['weight_decay']),
            }
            for group in optimizer.param_groups],
        'checks': checks,
        'loss': {
            'first_window_median': first_loss,
            'last_window_median': last_loss,
            'abrupt_spikes': abrupt_loss_spikes,
        },
        'gradient_checks': gradient_checks,
        'levels': level_summary,
        'warnings': warnings,
        'steps': rows,
    }
    with open(args.report, 'w', encoding='utf-8') as report_file:
        json.dump(report, report_file, indent=2)
    print(json.dumps({
        key: value for key, value in report.items() if key != 'steps'
    }, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
