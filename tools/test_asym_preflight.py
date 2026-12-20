#!/usr/bin/env python3
"""Preflight, gradient, baseline-equivalence, and fixed-batch Asym checks."""

import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())

from nanotrack.core.config import cfg
from nanotrack.models.backbone.mobile_v3 import mobilenetv3_small_v3
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.utils.asym import build_asym_optimizer
from nanotrack.utils.model_load import (load_asym_backbone_imagenet,
                                        load_pretrain)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synthetic_batch(batch_size, device):
    # Match NanoTrack's actual unnormalized BGR input range.  Unit-normal
    # images hide QK saturation and are not a useful numerical preflight.
    template = torch.rand(batch_size, 3, 127, 127, device=device) * 255.0
    search = torch.rand(batch_size, 3, 255, 255, device=device) * 255.0
    label_cls = torch.zeros(
        batch_size, cfg.TRAIN.OUTPUT_SIZE, cfg.TRAIN.OUTPUT_SIZE,
        dtype=torch.long, device=device)
    center = cfg.TRAIN.OUTPUT_SIZE // 2
    label_cls[:, center, center] = 1
    label_loc = torch.full(
        (batch_size, 4, cfg.TRAIN.OUTPUT_SIZE, cfg.TRAIN.OUTPUT_SIZE),
        32.0, device=device)
    return {
        'template': template,
        'search': search,
        'label_cls': label_cls,
        'label_loc': label_loc,
    }


def set_batch_norm_eval(model):
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def gradient_report(model):
    result = {}
    for level in (8, 9):
        module = getattr(model.backbone, 'mod{}'.format(level))
        for projection in ('q', 'k', 'v', 'pw', 'dw'):
            gradients = [
                parameter.grad.detach().float().reshape(-1)
                for parameter in getattr(module, projection).parameters()
                if parameter.grad is not None]
            if gradients:
                values = torch.cat(gradients)
                result['mod{}/{}'.format(level, projection)] = {
                    'finite': bool(torch.isfinite(values).all()),
                    'norm': values.norm().item(),
                }
            else:
                result['mod{}/{}'.format(level, projection)] = {
                    'finite': False,
                    'norm': 0.0,
                }
        alpha_grad = module.alpha.grad
        result['mod{}/alpha'.format(level)] = {
            'finite': bool(alpha_grad is not None and
                           torch.isfinite(alpha_grad).all()),
            'norm': 0.0 if alpha_grad is None else
                alpha_grad.detach().float().norm().item(),
        }
    return result


def baseline_equivalence(model, batch):
    baseline = mobilenetv3_small_v3(used_layers=[4]).to(
        batch['template'].device).eval()
    baseline.features.load_state_dict(model.backbone.features.state_dict())
    model.eval()
    old_alpha8 = model.backbone.alpha8.detach().clone()
    old_alpha9 = model.backbone.alpha9.detach().clone()
    with torch.no_grad():
        model.backbone.alpha8.zero_()
        model.backbone.alpha9.zero_()
        raw_z, k8, v8, k9, v9 = model.backbone.encode_template(
            batch['template'])
        raw_x = model.backbone.encode_search(
            batch['search'], k8, v8, k9, v9)
        baseline_z = baseline(batch['template'])
        baseline_x = baseline(batch['search'])
        baseline_cls, baseline_loc = model.predict_raw(
            baseline_z, baseline_x)
        asym_cls, asym_loc = model.predict_raw(raw_z, raw_x)
        model.backbone.alpha8.copy_(old_alpha8)
        model.backbone.alpha9.copy_(old_alpha9)
        baseline_score = torch.softmax(baseline_cls, dim=1)[:, 1]
        asym_score = torch.softmax(asym_cls, dim=1)[:, 1]
        baseline_index = int(baseline_score[0].argmax().item())
        asym_index = int(asym_score[0].argmax().item())
        score_size = baseline_loc.shape[-1]
        baseline_y, baseline_x_index = divmod(baseline_index, score_size)
        asym_y, asym_x_index = divmod(asym_index, score_size)
        origin = -(score_size // 2) * cfg.POINT.STRIDE

        def decode(loc, y, x):
            point_x = origin + x * cfg.POINT.STRIDE
            point_y = origin + y * cfg.POINT.STRIDE
            distances = loc[0, :, y, x]
            return torch.stack((
                point_x - distances[0], point_y - distances[1],
                point_x + distances[2], point_y + distances[3]))

        baseline_bbox = decode(
            baseline_loc, baseline_y, baseline_x_index)
        asym_bbox = decode(asym_loc, asym_y, asym_x_index)
    return {
        'template_feature_max_abs':
            (raw_z - baseline_z).abs().max().item(),
        'search_feature_max_abs':
            (raw_x - baseline_x).abs().max().item(),
        'cls_max_abs': (asym_cls - baseline_cls).abs().max().item(),
        'loc_max_abs': (asym_loc - baseline_loc).abs().max().item(),
        'cls_allclose': bool(torch.allclose(
            asym_cls, baseline_cls, atol=1e-7, rtol=1e-6)),
        'loc_allclose': bool(torch.allclose(
            asym_loc, baseline_loc, atol=1e-7, rtol=1e-6)),
        'positive_score_argmax_matches': asym_index == baseline_index,
        'decoded_bbox_max_abs':
            (asym_bbox - baseline_bbox).abs().max().item(),
    }


def median(values):
    return float(np.median(np.asarray(values, dtype=np.float64)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default='models/config/configv3_asym_D1.yaml')
    parser.add_argument('--snapshot', default='')
    parser.add_argument('--steps', type=int, default=60)
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=123456)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--report', default='reports/asym_preflight.json')
    args = parser.parse_args()
    if args.steps < args.window * 2:
        raise SystemExit('--steps must be at least twice --window')

    seed_everything(args.seed)
    cfg.merge_from_file(args.config)
    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else ('cpu' if args.device == 'auto' else args.device))
    model = ModelBuilder().to(device).float()
    if not getattr(model.backbone, 'is_template_conditioned', False):
        raise TypeError('preflight requires mobilenetv3_small_v3_asym')

    report_directory = os.path.dirname(args.report)
    if report_directory:
        os.makedirs(report_directory, exist_ok=True)
    audit_path = os.path.join(
        report_directory or '.', 'asym_imagenet_load_audit.json')
    pretrained_path = cfg.BACKBONE.PRETRAINED
    load_asym_backbone_imagenet(
        model.backbone, pretrained_path,
        baseline_kwargs=dict(cfg.BACKBONE.KWARGS),
        audit_path=audit_path)
    if args.snapshot:
        load_pretrain(model, args.snapshot)

    batch = synthetic_batch(args.batch_size, device)
    model.eval()
    template_outputs_with_graph = model.backbone.encode_template(
        batch['template'])
    training_template_graph_kept = all(
        tensor.requires_grad for tensor in template_outputs_with_graph)
    with torch.no_grad():
        template_outputs = tuple(
            tensor.detach() for tensor in template_outputs_with_graph)
        raw_x9 = model.backbone.encode_search(
            batch['search'], *template_outputs[1:])
        cls, loc = model.predict_raw(template_outputs[0], raw_x9)
    model.template(batch['template'])
    inference_cache_detached = all(
        not tensor.requires_grad for tensor in (
            model.raw_z9, model.k8, model.v8, model.k9, model.v9))
    shapes = {
        'raw_z9': list(template_outputs[0].shape),
        'k8': list(template_outputs[1].shape),
        'v8': list(template_outputs[2].shape),
        'k9': list(template_outputs[3].shape),
        'v9': list(template_outputs[4].shape),
        'raw_x9': list(raw_x9.shape),
        'cls': list(cls.shape),
        'loc': list(loc.shape),
    }
    expected_shapes = {
        'raw_z9': [args.batch_size, 96, 8, 8],
        'k8': [args.batch_size, 4, 64, 8],
        'v8': [args.batch_size, 4, 64, 8],
        'k9': [args.batch_size, 4, 64, 8],
        'v9': [args.batch_size, 4, 64, 8],
        'raw_x9': [args.batch_size, 96, 16, 16],
        'cls': [args.batch_size, 2, 15, 15],
        'loc': [args.batch_size, 4, 15, 15],
    }
    equivalence = baseline_equivalence(model, batch)

    model.train()
    set_batch_norm_eval(model)
    model.zero_grad()
    backward_outputs = model(batch)
    backward_outputs['total_loss'].backward()
    gradients = gradient_report(model)

    optimizer = build_asym_optimizer(
        model, args.lr, cfg.BACKBONE.LAYERS_LR,
        cfg.BACKBONE.TRAIN_EPOCH, 0, cfg.TRAIN.MOMENTUM,
        cfg.TRAIN.WEIGHT_DECAY)
    # Adam is intentionally used for the diagnostic overfit only; production
    # training uses the SGD groups checked above.
    overfit_parameters = [
        parameter for group in optimizer.param_groups
        for parameter in group['params']]
    optimizer = torch.optim.Adam(overfit_parameters, lr=args.lr)
    losses = []
    step_diagnostics = []
    finite_outputs = True
    model.train()
    set_batch_norm_eval(model)
    for step in range(args.steps):
        optimizer.zero_grad()
        outputs = model(batch)
        loss = outputs['total_loss']
        if not torch.isfinite(loss):
            finite_outputs = False
            break
        loss.backward()
        optimizer.step()
        losses.append(loss.detach().item())
        diagnostics = model.backbone.modulation_diagnostics()
        row = {'step': step + 1, 'loss': losses[-1]}
        for name, value in diagnostics.items():
            row[name] = float(value.item())
        step_diagnostics.append(row)

    tail = step_diagnostics[-args.window:]
    collapse = {}
    entropy_warnings = []
    for level in (8, 9):
        alpha_median = median([
            row['mod{}/alpha_abs'.format(level)] for row in tail])
        ratio_median = median([
            row['mod{}/scaled_modulation_ratio'.format(level)]
            for row in tail])
        entropy_median = median([
            row['mod{}/attention_entropy'.format(level)] for row in tail])
        collapsed = alpha_median < 1e-4 and ratio_median < 1e-4
        collapse['mod{}'.format(level)] = {
            'alpha_abs_median': alpha_median,
            'scaled_modulation_ratio_median': ratio_median,
            'collapsed': collapsed,
        }
        if entropy_median >= 0.99:
            entropy_warnings.append(
                'mod{} normalized attention entropy is {:.6f}'.format(
                    level, entropy_median))
        if ratio_median >= 1.0:
            entropy_warnings.append(
                'mod{} overfit median contribution ratio is {:.6f}; '
                'warning only'.format(level, ratio_median))
        if any(row['mod{}/scaled_modulation_ratio'.format(level)] >= 5.0
               for row in tail):
            entropy_warnings.append(
                'mod{} overfit contribution ratio reached 5; warning only'
                .format(level))
    collapsed_count = sum(
        value['collapsed'] for value in collapse.values())
    if collapsed_count == 1:
        entropy_warnings.append('one modulation stage collapsed')

    first_loss = median(losses[:args.window]) if losses else math.inf
    last_loss = median(losses[-args.window:]) if losses else math.inf
    checks = {
        'shapes': shapes == expected_shapes,
        'training_template_graph_kept': training_template_graph_kept,
        'inference_template_cache_detached': inference_cache_detached,
        'template_feature_bit_exact_at_alpha_zero':
            equivalence['template_feature_max_abs'] == 0.0,
        'search_feature_bit_exact_at_alpha_zero':
            equivalence['search_feature_max_abs'] == 0.0,
        'cls_loc_equivalent_at_alpha_zero':
            equivalence['cls_allclose'] and equivalence['loc_allclose'],
        'decoded_bbox_equivalent_at_alpha_zero':
            equivalence['positive_score_argmax_matches'] and
            equivalence['decoded_bbox_max_abs'] < 1e-6,
        'all_modulation_gradients_finite_nonzero': all(
            item['finite'] and item['norm'] > 0.0
            for item in gradients.values()),
        'finite_overfit': finite_outputs and len(losses) == args.steps,
        'nonzero_modulation_output': all(
            any(row['mod{}/modulation_rms'.format(level)] > 0.0
                for row in step_diagnostics) for level in (8, 9)),
        'loss_decreased': last_loss < first_loss,
        'both_stages_not_collapsed': collapsed_count < 2,
    }
    report = {
        'passed': all(checks.values()),
        'config': os.path.abspath(args.config),
        'snapshot': os.path.abspath(args.snapshot) if args.snapshot else None,
        'seed': args.seed,
        'device': str(device),
        'imagenet_audit': os.path.abspath(audit_path),
        'checks': checks,
        'shapes': shapes,
        'expected_shapes': expected_shapes,
        'baseline_equivalence': equivalence,
        'gradients': gradients,
        'overfit': {
            'steps': len(losses),
            'first_window_loss_median': first_loss,
            'last_window_loss_median': last_loss,
            'collapse': collapse,
            'last_window': tail,
        },
        'warnings': entropy_warnings,
    }
    with open(args.report, 'w', encoding='utf-8') as report_file:
        json.dump(report, report_file, indent=2)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
