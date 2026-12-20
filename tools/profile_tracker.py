#!/usr/bin/env python3
"""Profile NanoTrack parameters, latency, peak VRAM, and operator FLOPs."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.append(os.getcwd())

from nanotrack.core.config import cfg
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.tracker.tracker_builder import build_tracker
from nanotrack.utils.model_load import load_pretrain


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure_latency(function, warmup, iterations, synchronize_function):
    for _ in range(warmup):
        function()
    synchronize_function()
    latencies_ms = []
    for _ in range(iterations):
        synchronize_function()
        start = time.perf_counter()
        function()
        synchronize_function()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        'mean_latency_ms': float(np.mean(latencies_ms)),
        'p95_latency_ms': float(np.percentile(latencies_ms, 95)),
        'fps': 1000.0 / float(np.mean(latencies_ms)),
    }


def count_flops(function, device):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
            activities=activities, with_flops=True) as profiler:
        function()
    return sum(event.flops for event in profiler.key_averages())


def profile_opencv(backbone_path, template_backbone_path, head_path,
                   template, search, warmup, iterations):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            'OpenCV profiling requires opencv-python') from error

    backbone = cv2.dnn.readNetFromONNX(backbone_path)
    template_backbone = cv2.dnn.readNetFromONNX(template_backbone_path)
    head = cv2.dnn.readNetFromONNX(head_path)
    backbone_outputs = list(backbone.getUnconnectedOutLayersNames())
    template_array = template.detach().cpu().numpy()
    search_array = search.detach().cpu().numpy()

    template_backbone.setInput(template_array, 'input')
    if len(backbone_outputs) == 1:
        z_features = (template_backbone.forward(),)
    else:
        z_features = tuple(template_backbone.forward(backbone_outputs))

    backbone.setInput(search_array, 'input')
    if len(backbone_outputs) == 1:
        x_features = (backbone.forward(),)
    else:
        x_features = tuple(backbone.forward(backbone_outputs))
    if len(z_features) != 1 or len(x_features) != 1:
        raise ValueError(
            'OpenCV profiling currently expects a single-branch BAN')

    def head_forward():
        head.setInput(z_features[0], 'input1')
        head.setInput(x_features[0], 'input2')
        return head.forward(['output1', 'output2'])

    def full_forward():
        backbone.setInput(search_array, 'input')
        current_x = backbone.forward()
        head.setInput(z_features[0], 'input1')
        head.setInput(current_x, 'input2')
        return head.forward(['output1', 'output2'])

    return {
        'head': measure_latency(
            head_forward, warmup, iterations, lambda: None),
        'graph_only': measure_latency(
            full_forward, warmup, iterations, lambda: None),
    }


def profile_opencv_asym(template_path, search_path, prediction_path,
                        template, search, warmup, iterations):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            'OpenCV profiling requires opencv-python') from error
    template_net = cv2.dnn.readNetFromONNX(template_path)
    search_net = cv2.dnn.readNetFromONNX(search_path)
    prediction_net = cv2.dnn.readNetFromONNX(prediction_path)
    template_array = template.detach().cpu().numpy()
    search_array = search.detach().cpu().numpy()
    template_net.setInput(template_array, 'image')
    template_outputs = template_net.forward(
        ['raw_z9', 'k8', 'v8', 'k9', 'v9'])
    search_net.setInput(search_array, 'image')
    for name, value in zip(
            ('k8', 'v8', 'k9', 'v9'), template_outputs[1:]):
        search_net.setInput(value, name)
    raw_x9 = search_net.forward('raw_x9')

    def prediction_forward():
        prediction_net.setInput(template_outputs[0], 'raw_z9')
        prediction_net.setInput(raw_x9, 'raw_x9')
        return prediction_net.forward(['cls', 'loc'])

    def graph_forward():
        search_net.setInput(search_array, 'image')
        for name, value in zip(
                ('k8', 'v8', 'k9', 'v9'), template_outputs[1:]):
            search_net.setInput(value, name)
        current_raw_x9 = search_net.forward('raw_x9')
        prediction_net.setInput(template_outputs[0], 'raw_z9')
        prediction_net.setInput(current_raw_x9, 'raw_x9')
        return prediction_net.forward(['cls', 'loc'])

    return {
        'head': measure_latency(
            prediction_forward, warmup, iterations, lambda: None),
        'graph_only': measure_latency(
            graph_forward, warmup, iterations, lambda: None),
    }


def main():
    parser = argparse.ArgumentParser(description='Profile NanoTrack inference')
    parser.add_argument('--config', required=True)
    parser.add_argument('--snapshot', default='')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--skip-flops', action='store_true')
    parser.add_argument('--report', default='')
    parser.add_argument('--baseline-report', default='',
                        help='Optional profile JSON for automatic ratios')
    parser.add_argument('--opencv-backbone', default='',
                        help='Optional exported search backbone ONNX')
    parser.add_argument('--opencv-template-backbone', default='',
                        help='Optional exported template backbone ONNX')
    parser.add_argument('--opencv-head', default='',
                        help='Optional exported head ONNX')
    parser.add_argument('--opencv-template-encoder', default='',
                        help='Optional Asym template encoder ONNX')
    parser.add_argument('--opencv-search-encoder', default='',
                        help='Optional Asym search encoder ONNX')
    parser.add_argument('--opencv-prediction', default='',
                        help='Optional Asym prediction ONNX')
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    cfg.CUDA = device.type == 'cuda'

    model = ModelBuilder()
    if args.snapshot:
        model = load_pretrain(model, args.snapshot)
    model.eval().to(device)
    template = torch.randn(
        1, 3, cfg.TRACK.EXEMPLAR_SIZE, cfg.TRACK.EXEMPLAR_SIZE,
        device=device)
    search = torch.randn(
        1, 3, cfg.TRACK.INSTANCE_SIZE, cfg.TRACK.INSTANCE_SIZE,
        device=device)

    with torch.no_grad():
        model.template(template)
        if getattr(model.backbone, 'is_template_conditioned', False):
            raw_x9 = model.backbone.encode_search(
                search, model.k8, model.v8, model.k9, model.v9)
            x_features = raw_x9
        else:
            x_features = model.backbone(search)
        if cfg.ADJUST.ADJUST:
            x_features = model.neck(x_features)

        def head_forward():
            return model.ban_head(model.zf, x_features)

        def graph_forward():
            return model.track(search)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        head_latency = measure_latency(
            head_forward, args.warmup, args.iterations,
            lambda: synchronize(device))
        head_peak_vram = None
        if device.type == 'cuda':
            head_peak_vram = torch.cuda.max_memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)

        graph_latency = measure_latency(
            graph_forward, args.warmup, args.iterations,
            lambda: synchronize(device))
        graph_peak_vram = None
        if device.type == 'cuda':
            graph_peak_vram = torch.cuda.max_memory_allocated(device)

        head_flops = None
        graph_flops = None
        if not args.skip_flops:
            head_flops = count_flops(head_forward, device)
            graph_flops = count_flops(graph_forward, device)

        # Full tracker loop includes crop/resize, tensor conversion, neural
        # graphs, softmax, bbox decode, penalties, and state update.
        rng = np.random.RandomState(123456)
        frame = rng.randint(0, 256, size=(720, 1280, 3),
                            dtype=np.uint8)
        tracker = build_tracker(model)
        tracker.init(frame, [480.0, 260.0, 120.0, 90.0])
        initial_center = tracker.center_pos.copy()
        initial_size = tracker.size.copy()

        def e2e_forward():
            tracker.center_pos = initial_center.copy()
            tracker.size = initial_size.copy()
            return tracker.track(frame)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        e2e_latency = measure_latency(
            e2e_forward, args.warmup, args.iterations,
            lambda: synchronize(device))
        e2e_peak_vram = None
        if device.type == 'cuda':
            e2e_peak_vram = torch.cuda.max_memory_allocated(device)

    params = sum(param.numel() for param in model.parameters())
    head_params = sum(param.numel()
                      for param in model.ban_head.parameters())
    trainable = sum(
        param.numel() for param in model.parameters()
        if param.requires_grad)
    report = {
        'config': args.config,
        'snapshot': args.snapshot or None,
        'device': str(device),
        'parameters': params,
        'head_parameters': head_params,
        'trainable_parameters': trainable,
        'pytorch': {
            'head': dict(
                head_latency,
                peak_vram_bytes=head_peak_vram,
                flops=head_flops,
                approx_macs=None if head_flops is None
                else head_flops / 2.0),
            'graph_only': dict(
                graph_latency,
                peak_vram_bytes=graph_peak_vram,
                flops=graph_flops,
                approx_macs=None if graph_flops is None
                else graph_flops / 2.0),
            'e2e_tracker_loop': dict(
                e2e_latency,
                peak_vram_bytes=e2e_peak_vram),
        },
        # Compatibility aliases for existing report consumers.
        'mean_latency_ms': graph_latency['mean_latency_ms'],
        'p95_latency_ms': graph_latency['p95_latency_ms'],
        'fps': graph_latency['fps'],
        'peak_vram_bytes': graph_peak_vram,
        'flops_per_track': graph_flops,
        'approx_macs_per_track': None if graph_flops is None
        else graph_flops / 2.0,
        'warmup_iterations': args.warmup,
        'measured_iterations': args.iterations,
    }
    if bool(args.opencv_backbone) != bool(args.opencv_head):
        raise ValueError(
            '--opencv-backbone and --opencv-head must be provided together')
    if args.opencv_backbone:
        report['opencv_dnn'] = profile_opencv(
            args.opencv_backbone,
            args.opencv_template_backbone or args.opencv_backbone,
            args.opencv_head, template, search, args.warmup,
            args.iterations)
    asym_opencv_paths = (
        args.opencv_template_encoder, args.opencv_search_encoder,
        args.opencv_prediction)
    if any(asym_opencv_paths) and not all(asym_opencv_paths):
        raise ValueError(
            'all three Asym OpenCV graph paths must be provided')
    if all(asym_opencv_paths):
        if args.opencv_backbone:
            raise ValueError('provide baseline or Asym OpenCV graphs, not both')
        report['opencv_dnn'] = profile_opencv_asym(
            *asym_opencv_paths, template, search,
            args.warmup, args.iterations)
    if args.baseline_report:
        with open(args.baseline_report, encoding='utf-8') as baseline_file:
            baseline = json.load(baseline_file)
        comparison = {
            'parameter_ratio': report['parameters'] /
            baseline['parameters'],
        }
        comparison['parameters_within_5_percent'] = \
            comparison['parameter_ratio'] <= 1.05
        for runtime in ('pytorch', 'opencv_dnn'):
            if runtime not in report or runtime not in baseline:
                continue
            head_ratio = report[runtime]['head']['mean_latency_ms'] / \
                baseline[runtime]['head']['mean_latency_ms']
            graph_fps_ratio = report[runtime][
                'graph_only']['fps'] / baseline[runtime]['graph_only']['fps']
            comparison[runtime] = {
                'head_latency_ratio': head_ratio,
                'head_within_2x': head_ratio <= 2.0,
                'graph_only_fps_ratio': graph_fps_ratio,
                'graph_only_fps_gate_passed': graph_fps_ratio >= 0.82,
            }
        e2e_fps_ratio = report['pytorch']['e2e_tracker_loop']['fps'] / \
            baseline['pytorch']['e2e_tracker_loop']['fps']
        comparison['pytorch']['e2e_fps_ratio'] = e2e_fps_ratio
        comparison['pytorch']['e2e_fps_gate_passed'] = \
            e2e_fps_ratio >= 0.82
        comparison['performance_gate_passed'] = bool(
            comparison['pytorch']['graph_only_fps_gate_passed'] and
            comparison['pytorch']['e2e_fps_gate_passed'])
        asym_vram = report['pytorch']['graph_only'][
            'peak_vram_bytes']
        baseline_vram = baseline['pytorch']['graph_only'][
            'peak_vram_bytes']
        if asym_vram is not None and baseline_vram:
            vram_ratio = asym_vram / baseline_vram
            comparison['peak_vram_ratio'] = vram_ratio
            comparison['peak_vram_within_20_percent'] = vram_ratio <= 1.20
        report['comparison_to_baseline'] = comparison
    print(json.dumps(report, indent=2))
    if args.report:
        report_dir = os.path.dirname(args.report)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.report, 'w', encoding='utf-8') as report_file:
            json.dump(report, report_file, indent=2)


if __name__ == '__main__':
    main()
