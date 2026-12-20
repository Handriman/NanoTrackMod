"""Collect GOT-10k tracking, frame metrics and optional diagnostic snapshots.

One invocation is one model/checkpoint/backend/run. Frame 0 is initialization and
is excluded from AO/SR. Image loading is excluded from tracker latency; optional
warmup updates are excluded from latency statistics only.
"""
import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from common import array_tree, environment, latency_stats, load_model, sha256, write_csv, write_json
from preprocessing_candidates import configure_pytorch_crop
from nanotrack.tracker.tracker_builder import build_tracker


def overlap(a, b):
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - ix * iy
    return ix * iy / union if union > 0 else 0.0


def metrics(gt, pred):
    gc = np.array([gt[0] + gt[2] / 2, gt[1] + gt[3] / 2])
    pc = np.array([pred[0] + pred[2] / 2, pred[1] + pred[3] / 2])
    return overlap(gt, pred), float(np.linalg.norm(gc - pc)), float(abs(math.log(
        max(pred[2] * pred[3], 1e-9) / max(gt[2] * gt[3], 1e-9))))


def gt_rows(path):
    result = []
    for line in path.read_text().splitlines():
        values = [float(x) for x in re.split(r'[,\s]+', line.strip()) if x]
        if len(values) != 4:
            raise ValueError('Expected four GT coordinates in ' + str(path))
        result.append(values)
    return result


def images(directory):
    folder = directory / 'img'
    if not folder.is_dir():
        folder = directory
    result = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not result:
        raise FileNotFoundError('No images in ' + str(folder))
    return result


def device_sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def capture_hooks(model, patterns):
    captured = {}
    handles = []
    for name, module in model.named_modules():
        if any(pattern in name for pattern in patterns):
            def hook(_module, _inputs, output, key=name):
                captured[key] = array_tree(output)
            handles.append(module.register_forward_hook(hook))
    if patterns and not handles:
        raise ValueError('No module names matched --capture-module')
    return captured, handles


def response_hooks(model, captured, selection):
    handles = []
    def save(name):
        def hook(_module, inputs, output):
            if selection['frame'] not in selection['wanted']:
                return
            captured[name] = tuple(value.detach().cpu().numpy().copy() for value in output)
            if name == 'fused' and type(model.ban_head).__name__ == 'DepthwiseBANSE':
                captured['fused_inputs'] = inputs
        return hook
    handles.append(model.ban_head.register_forward_hook(save('fused')))
    if hasattr(model.ban_head, 'branches'):
        for index, branch in enumerate(model.ban_head.branches):
            handles.append(branch.register_forward_hook(save('branch{}'.format(index))))
    return handles


def architecture_hooks(model, captured, selection):
    """Capture architecture-specific values only on requested frames."""
    handles = []
    for name, module in model.named_modules():
        kind = type(module).__name__
        if kind == 'SEBlock':
            def se_hook(layer, inputs, output, key=name):
                if selection['frame'] not in selection['wanted']:
                    return
                weights = layer.fc(layer.avg_pool(inputs[0]))
                captured[key] = {'weights': array_tree(weights),
                                 'input_channel_mean': array_tree(inputs[0].mean((2, 3))),
                                 'output_channel_mean': array_tree(output.mean((2, 3)))}
            handles.append(module.register_forward_hook(se_hook))
        elif kind in ('CoordAttention', 'ResidualCoordAttention'):
            def coord_hook(layer, inputs, output, key=name):
                if selection['frame'] not in selection['wanted']:
                    return
                # Conv outputs are computed again only for selected frames.
                x = inputs[0]
                h, w = x.shape[-2:]
                h_pool = x.mean(dim=3, keepdim=True)
                w_pool = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
                y = layer.act(layer.bn1(layer.conv1(torch.cat([h_pool, w_pool], dim=2))))
                y_h, y_w = torch.split(y, [h, w], dim=2)
                a_h = layer.conv_h(y_h).sigmoid()
                a_w = layer.conv_w(y_w.permute(0, 1, 3, 2)).sigmoid()
                captured[key] = {'height_attention': array_tree(a_h),
                                 'width_attention': array_tree(a_w),
                                 'gamma': array_tree(layer.gamma) if hasattr(layer, 'gamma') else None,
                                 'input_norm': float(x.float().norm()),
                                 'output_norm': float(output.float().norm())}
            handles.append(module.register_forward_hook(coord_hook))
        elif kind == 'TemplateConditionedModulation':
            def asym_hook(_layer, inputs, output, key=name):
                if selection['frame'] not in selection['wanted']:
                    return
                x = inputs[0].float()
                delta = output.float() - x
                captured[key] = {'input_rms': float(x.square().mean().sqrt()),
                                 'output_rms': float(output.float().square().mean().sqrt()),
                                 'change_rms': float(delta.square().mean().sqrt())}
            handles.append(module.register_forward_hook(asym_hook))
    return handles


def stage_hooks(model, device):
    """Synchronized inclusive module timing; no nested module hooks."""
    values = {}
    handles = []
    for name in ('backbone', 'neck', 'ban_head'):
        module = getattr(model, name, None)
        if module is None:
            continue
        def before(_module, _inputs, key=name):
            device_sync(device)
            values[key + '_start'] = time.perf_counter_ns()
        def after(_module, _inputs, _outputs, key=name):
            device_sync(device)
            values[key + '_ms'] = values.get(key + '_ms', 0) + (
                time.perf_counter_ns() - values[key + '_start']) / 1e6
        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))
    # Asym calls encode_* directly, bypassing backbone.__call__ and its hooks.
    if getattr(model.backbone, 'is_template_conditioned', False):
        class RestoreMethod:
            def __init__(self, owner, name, original):
                self.owner, self.name, self.original = owner, name, original

            def remove(self):
                setattr(self.owner, self.name, self.original)

        for method_name in ('encode_template', 'encode_search'):
            original = getattr(model.backbone, method_name)

            def timed_encode(*args, _original=original, **kwargs):
                device_sync(device)
                start = time.perf_counter_ns()
                output = _original(*args, **kwargs)
                device_sync(device)
                values['backbone_ms'] = values.get('backbone_ms', 0) + (
                    time.perf_counter_ns() - start) / 1e6
                return output

            setattr(model.backbone, method_name, timed_encode)
            handles.append(RestoreMethod(model.backbone, method_name, original))
    return values, handles


def run(a, backend=None):
    if a.output.exists():
        raise FileExistsError(a.output)
    device = torch.device(a.device)
    if backend is None:
        model, cfg, checkpoint_meta = load_model(a.config, a.checkpoint, device, a.fusion)
    else:
        model, cfg, checkpoint_meta = None, None, {}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    a.output.mkdir(parents=True)
    model_manifest = {
        'checkpoint_id': sha256(a.checkpoint),
        'checkpoint_path': str(Path(a.checkpoint).resolve()), 'checkpoint_bytes': Path(a.checkpoint).stat().st_size,
        'config_path': str(Path(a.config).resolve()), 'config_sha256': sha256(a.config),
        'config': cfg.dump(), 'checkpoint_metadata': checkpoint_meta,
    } if backend is None else backend.manifest()
    write_json(a.output / 'manifest.json', dict(model_manifest, **{
        'model_id': a.model_id,
        'dataset': 'GOT-10k', 'split': 'val', 'run_id': a.run_id,
        'device': str(device), 'fusion': a.fusion, 'sr_threshold': a.sr_threshold,
        'comparison_group': a.comparison_group, 'selection_rule': a.selection_rule,
        'difficulty_thresholds': {'small_area': a.small_area, 'large_area': a.large_area,
                                  'motion_low': a.motion_low, 'motion_high': a.motion_high,
                                  'scale_log': a.scale_log},
        'lost_iou_threshold': a.lost_iou, 'lost_min_frames': a.lost_min_frames,
        'timing_mode': a.timing_mode, 'crop_method': a.crop_method,
        'warmup_frames': a.warmup_frames, 'environment': environment(),
        'timing_boundary': 'after cv2.imread, synchronous track() only; frame 0 is initialization',
        'benchmark_eligible': a.timing_mode == 'clean' and not a.capture_module and not a.capture_frames}))
    ids = {'model_id': a.model_id, 'checkpoint_id': model_manifest['checkpoint_id'],
           'dataset': 'GOT-10k', 'split': 'val', 'run_id': a.run_id,
           'crop_method': a.crop_method}
    frame_rows, sequence_rows, latency_rows, diagnostic_rows, loss_rows = [], [], [], [], []
    seq_dirs = sorted(p for p in Path(a.dataset_root).iterdir()
                      if p.is_dir() and (p / 'groundtruth.txt').is_file())
    if a.videos:
        wanted = set(a.videos)
        seq_dirs = [p for p in seq_dirs if p.name in wanted]
        if len(seq_dirs) != len(wanted):
            raise ValueError('Missing requested sequence(s)')
    if not seq_dirs:
        raise FileNotFoundError('No GOT-10k validation sequences found')
    for seq in seq_dirs:
        gt = gt_rows(seq / 'groundtruth.txt')
        paths = images(seq)
        if len(paths) != len(gt):
            raise ValueError('GT/image frame count differs for ' + seq.name)
        cover_path = seq / 'cover.label'
        covers = [float(v) for v in cover_path.read_text().split()] if cover_path.exists() else None
        if covers is not None and len(covers) != len(gt):
            raise ValueError('cover.label length differs for ' + seq.name)
        tracker = build_tracker(model) if backend is None else backend.create()
        if backend is None:
            configure_pytorch_crop(tracker, a.crop_method, device)
        captured, capture_handles = capture_hooks(model, a.capture_module) if backend is None else ({}, [])
        responses = {}
        arch_capture = {}
        selection = {'frame': -1, 'wanted': set(a.capture_frames)}
        response_handles = response_hooks(model, responses, selection) if a.capture_frames else []
        arch_handles = architecture_hooks(model, arch_capture, selection) if a.capture_frames else []
        stages, stage_handles = stage_hooks(model, device) if a.timing_mode == 'stages' else ({}, [])
        if a.timing_mode == 'stages':
            original_crop = tracker.get_subwindow
            def timed_crop(*args, **kwargs):
                device_sync(device)
                crop_start = time.perf_counter_ns()
                output = original_crop(*args, **kwargs)
                device_sync(device)
                stages['preprocess_ms'] = (time.perf_counter_ns() - crop_start) / 1e6
                return output
            tracker.get_subwindow = timed_crop
        seq_frame = []
        previous_gt = None
        lost_streak = 0
        lost_start = None
        lost_episodes = []
        try:
            for index, (path, target) in enumerate(zip(paths, gt)):
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError('Cannot read ' + str(path))
                stages.clear()
                captured.clear()
                responses.clear()
                arch_capture.clear()
                selection['frame'] = index
                prior_size = np.array(tracker.size) if index > 0 else None
                device_sync(device)
                start = time.perf_counter_ns()
                with torch.inference_mode():
                    if index == 0:
                        tracker.init(image, target)
                        bbox, score = (target if backend is None else tracker.initial_bbox), None
                    else:
                        result = tracker.track(image)
                        bbox = result['bbox']
                        score = result.get('best_score')
                        score = float(score) if score is not None else None
                device_sync(device)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                valid = index > 0 and (covers is None or covers[index] > 0)
                iou, center_error, scale_error = metrics(target, bbox)
                if index == 0:
                    size_group = move_group = scale_group = 'init'
                else:
                    area_fraction = target[2] * target[3] / (image.shape[0] * image.shape[1])
                    size_group = 'small' if area_fraction < a.small_area else ('medium' if area_fraction < a.large_area else 'large')
                    motion = math.hypot((target[0] + target[2] / 2) - (previous_gt[0] + previous_gt[2] / 2),
                                        (target[1] + target[3] / 2) - (previous_gt[1] + previous_gt[3] / 2))
                    motion /= max(math.sqrt(previous_gt[2] * previous_gt[3]), 1e-9)
                    move_group = 'low' if motion < a.motion_low else ('medium' if motion < a.motion_high else 'high')
                    ratio = max(target[2] * target[3], 1e-9) / max(previous_gt[2] * previous_gt[3], 1e-9)
                    scale_group = 'stable' if abs(math.log(ratio)) < a.scale_log else 'changed'
                previous_gt = target
                row = dict(ids, sequence=seq.name, frame=index, image=str(path),
                           gt_x=target[0], gt_y=target[1], gt_w=target[2], gt_h=target[3],
                           pred_x=bbox[0], pred_y=bbox[1], pred_w=bbox[2], pred_h=bbox[3],
                           iou=iou, center_error_px=center_error, scale_error_log_area=scale_error,
                           cover='' if covers is None else covers[index], valid=valid,
                           size_group=size_group, motion_group=move_group, scale_group=scale_group,
                           best_score='' if score is None else score)
                frame_rows.append(row)
                if backend is not None:
                    row['update_ok'] = True if index == 0 else result['update_ok']
                if valid:
                    seq_frame.append(row)
                    if iou < a.lost_iou:
                        if lost_streak == 0:
                            lost_start = index
                        lost_streak += 1
                    elif lost_streak:
                        if lost_streak >= a.lost_min_frames:
                            lost_episodes.append((lost_start, index - 1, lost_streak))
                        lost_streak = 0
                        lost_start = None
                else:
                    if lost_streak >= a.lost_min_frames:
                        lost_episodes.append((lost_start, index - 1, lost_streak))
                    lost_streak = 0
                    lost_start = None
                latency_rows.append(dict(ids, sequence=seq.name, frame=index,
                    phase='init' if index == 0 else ('warmup' if index <= a.warmup_frames else 'track'), tracker_ms=elapsed,
                    preprocess_ms=stages.get('preprocess_ms', ''),
                    backbone_ms=stages.get('backbone_ms', ''), neck_ms=stages.get('neck_ms', ''),
                    head_ms=stages.get('ban_head_ms', ''),
                    other_ms=(elapsed - sum(stages.get(k, 0) for k in
                        ('preprocess_ms', 'backbone_ms', 'neck_ms', 'ban_head_ms')))
                        if a.timing_mode == 'stages' else '',
                    note='Stage times are synchronized and intrusive' if a.timing_mode == 'stages' else 'clean timer'))
                if index in a.capture_frames:
                    out = a.output / 'diagnostics' / seq.name
                    out.mkdir(parents=True, exist_ok=True)
                    annotated = image.copy()
                    for coords, color in ((target, (0, 255, 0)), (bbox, (0, 255, 255))):
                        x, y, w, h = [round(v) for v in coords]
                        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                    cv2.imwrite(str(out / ('frame_%06d.jpg' % index)), annotated)
                    diagnostics = {'modules': captured, 'architecture': arch_capture}
                    if index > 0 and 'fused' in responses:
                        raw_cls, raw_loc = responses['fused']
                        score_map = tracker._convert_score(torch.from_numpy(raw_cls.copy()))
                        decoded = tracker._convert_bbox(torch.from_numpy(raw_loc.copy()), tracker.points)
                        w_z = prior_size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(prior_size)
                        h_z = prior_size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(prior_size)
                        scale_z = cfg.TRACK.EXEMPLAR_SIZE / np.sqrt(w_z * h_z)
                        def change(r):
                            return np.maximum(r, 1.0 / r)
                        def sz(w, h):
                            pad = (w + h) * 0.5
                            return np.sqrt((w + pad) * (h + pad))
                        s_c = change(sz(decoded[2], decoded[3]) /
                                     sz(prior_size[0] * scale_z, prior_size[1] * scale_z))
                        r_c = change((prior_size[0] / prior_size[1]) /
                                     (decoded[2] / decoded[3]))
                        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
                        penalized = penalty * score_map
                        windowed = penalized * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
                            tracker.window * cfg.TRACK.WINDOW_INFLUENCE
                        arrays = {'raw_cls': raw_cls, 'raw_loc': raw_loc,
                                  'score': score_map.reshape(cfg.TRACK.OUTPUT_SIZE, -1),
                                  'penalty': penalty.reshape(cfg.TRACK.OUTPUT_SIZE, -1),
                                  'penalized': penalized.reshape(cfg.TRACK.OUTPUT_SIZE, -1),
                                  'windowed': windowed.reshape(cfg.TRACK.OUTPUT_SIZE, -1)}
                        for key, (branch_cls, branch_loc) in responses.items():
                            if key.startswith('branch'):
                                arrays[key + '_cls'] = branch_cls
                                arrays[key + '_loc'] = branch_loc
                        if 'fused_inputs' in responses:
                            original_se_cls = model.ban_head.se_cls
                            original_se_reg = model.ban_head.se_reg
                            selection['frame'] = -1
                            try:
                                model.ban_head.se_cls = torch.nn.Identity()
                                model.ban_head.se_reg = torch.nn.Identity()
                                with torch.inference_mode():
                                    without_cls, without_loc = model.ban_head(*responses['fused_inputs'])
                                arrays['se_disabled_cls'] = without_cls.detach().cpu().numpy()
                                arrays['se_disabled_loc'] = without_loc.detach().cpu().numpy()
                                arrays['se_disabled_score'] = tracker._convert_score(
                                    without_cls.detach().cpu()).reshape(cfg.TRACK.OUTPUT_SIZE, -1)
                            finally:
                                model.ban_head.se_cls = original_se_cls
                                model.ban_head.se_reg = original_se_reg
                                selection['frame'] = index
                        np.savez_compressed(out / ('frame_%06d.npz' % index), **arrays)
                    for name, owner in (('head', model.ban_head), ('model', model)):
                        method = getattr(owner, 'diagnostics' if name == 'head' else 'multiban_diagnostics', None)
                        if method is not None:
                            diagnostics[name] = array_tree(method())
                    if hasattr(model, 'et_diagnostics'):
                        diagnostics['et'] = array_tree(model.et_diagnostics())
                    if hasattr(model.backbone, 'modulation_diagnostics'):
                        diagnostics['asym'] = array_tree(model.backbone.modulation_diagnostics())
                    if hasattr(model, 'neck') and hasattr(model.neck, 'scale_logits'):
                        diagnostics['fusion_neck'] = {
                            'scale_weights': array_tree(model.neck.scale_logits.softmax(0))}
                    for name, module in model.named_modules():
                        if type(module).__name__ == 'ExportableExemplarBlock' and \
                                getattr(module, '_last_attention', None) is not None:
                            diagnostics.setdefault('expert_attention', {})[name] = \
                                array_tree(module._last_attention)
                    write_json(out / ('frame_%06d.json' % index), diagnostics)
                    diagnostic_rows.append(dict(ids, sequence=seq.name, frame=index,
                                                image=str(out / ('frame_%06d.jpg' % index)),
                                                diagnostics=str(out / ('frame_%06d.json' % index))))
        finally:
            for handle in capture_handles + response_handles + arch_handles + stage_handles:
                handle.remove()
        if lost_streak >= a.lost_min_frames:
            lost_episodes.append((lost_start, len(gt) - 1, lost_streak))
        for episode_index, (start_frame, end_frame, duration) in enumerate(lost_episodes):
            loss_rows.append(dict(ids, sequence=seq.name, episode=episode_index,
                start_frame=start_frame, end_frame=end_frame, duration_frames=duration))
        if seq_frame:
            sequence_rows.append(dict(ids, sequence=seq.name, frames=len(seq_frame),
                ao=float(np.mean([r['iou'] for r in seq_frame])),
                sr=float(np.mean([r['iou'] >= a.sr_threshold for r in seq_frame])),
                lost_episodes=len(lost_episodes),
                lost_frames=sum(item[2] for item in lost_episodes)))
    valid_rows = [r for r in frame_rows if r['valid']]
    times = [r['tracker_ms'] for r in latency_rows if r['phase'] == 'track']
    if not times:
        raise ValueError('No measured frames after warmup; decrease --warmup-frames')
    stats = latency_stats(times)
    summary = dict(ids, sequences=len(sequence_rows), quality_frames=len(valid_rows),
                   warmup_frames=a.warmup_frames,
                   ao=float(np.mean([r['iou'] for r in valid_rows])),
                   sr=float(np.mean([r['iou'] >= a.sr_threshold for r in valid_rows])),
                   sr_threshold=a.sr_threshold, **stats,
                   initialization_mean_ms=float(np.mean([r['tracker_ms'] for r in latency_rows if r['phase'] == 'init'])),
                   peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else '',
                   benchmark_eligible=a.timing_mode == 'clean' and not a.capture_module and not a.capture_frames)
    for name, rows in (('summary.csv', [summary]), ('per_sequence.csv', sequence_rows),
                       ('per_frame.csv', frame_rows), ('latency.csv', latency_rows),
                       ('diagnostics.csv', diagnostic_rows),
                       ('loss_episodes.csv', loss_rows)):
        write_csv(a.output / name, rows)
    thresholds = np.linspace(0, 1, 101)
    write_csv(a.output / 'success_curve.csv', [dict(ids, threshold=float(t),
        success=float(np.mean([r['iou'] >= t for r in valid_rows]))) for t in thresholds])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('model-id', 'config', 'checkpoint', 'dataset-root', 'run-id', 'output'):
        p.add_argument('--' + flag, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--fusion', default='learned')
    p.add_argument('--comparison-group', choices=['controlled', 'external', 'overview'], default='controlled')
    p.add_argument('--selection-rule', required=True,
                   help='How the checkpoint/epoch was selected; recorded verbatim')
    p.add_argument('--videos', nargs='*')
    p.add_argument('--timing-mode', choices=['clean', 'stages'], default='clean')
    p.add_argument('--crop-method', choices=['legacy', 'roi_opencv'], default='legacy')
    p.add_argument('--warmup-frames', type=int, default=0,
                   help='Exclude initial updates per sequence from latency only; quality uses all valid updates')
    p.add_argument('--capture-frames', type=int, nargs='*', default=[])
    p.add_argument('--capture-module', action='append', default=[])
    p.add_argument('--sr-threshold', type=float, default=0.5)
    p.add_argument('--lost-iou', type=float, default=0.1)
    p.add_argument('--lost-min-frames', type=int, default=5)
    p.add_argument('--small-area', type=float, default=0.005)
    p.add_argument('--large-area', type=float, default=0.05)
    p.add_argument('--motion-low', type=float, default=0.2)
    p.add_argument('--motion-high', type=float, default=0.5)
    p.add_argument('--scale-log', type=float, default=math.log(1.2))
    a = p.parse_args()
    if a.warmup_frames < 0:
        p.error('warmup-frames must be nonnegative')
    a.output = Path(a.output)
    run(a)


if __name__ == '__main__':
    main()
