"""Benchmark exported split/merged/cached trackers on the same GOT-10k frames.

CPU/OpenCV-CUDA/ORT-CUDA use the same tracker crop and postprocessing. FPS
excludes image decoding. The template is initialized once per sequence.
"""
import argparse
import json
import math
import platform
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import onnx

from common import (environment, import_tensorrt, latency_stats, ort_session_options,
                    sha256, write_csv, write_json)
from nanotrack.core.config import cfg
from preprocessing_candidates import ReusableROICropper


class TRTEngine:
    """Static-shape TensorRT 8.6+/10 engine with named CUDA tensor bindings."""
    def __init__(self, path, output_names, trt):
        import torch
        self.trt = trt
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError('Cannot deserialize ' + str(path))
        self.context = self.engine.create_execution_context()
        if not hasattr(self.context, 'execute_async_v3'):
            raise RuntimeError('TensorRT execute_async_v3 required (TensorRT 8.6+)')
        self.stream = torch.cuda.Stream()
        self.output_names = output_names
        self.inputs = {}
        self.outputs = {}
        types = {trt.float32: torch.float32, trt.float16: torch.float16,
                 trt.int32: torch.int32, trt.int8: torch.int8, trt.bool: torch.bool}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.context.get_tensor_shape(name))
            if any(d <= 0 for d in shape):
                raise ValueError('Dynamic-shape engines need an explicit optimization profile: ' + name)
            dtype = types.get(self.engine.get_tensor_dtype(name))
            if dtype is None:
                raise TypeError('Unsupported TensorRT dtype for ' + name)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = (shape, dtype)
            else:
                self.outputs[name] = torch.empty(shape, dtype=dtype, device='cuda')
        if set(self.outputs) != set(output_names):
            raise ValueError('Engine/ONNX output names differ: ' + str(set(self.outputs) ^ set(output_names)))

    def run(self, feeds):
        torch = self.torch
        if set(feeds) != set(self.inputs):
            raise ValueError('Engine input names differ: ' + str(set(feeds) ^ set(self.inputs)))
        with torch.cuda.stream(self.stream):
            inputs = {}
            for name, value in feeds.items():
                shape, dtype = self.inputs[name]
                if tuple(value.shape) != shape:
                    raise ValueError('Input shape differs for ' + name)
                inputs[name] = torch.from_numpy(np.ascontiguousarray(value)).to(
                    device='cuda', dtype=dtype)
                self.context.set_tensor_address(name, inputs[name].data_ptr())
            for name, value in self.outputs.items():
                self.context.set_tensor_address(name, value.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError('TensorRT enqueue failed')
        self.stream.synchronize()
        return [self.outputs[name].cpu().numpy().copy() for name in self.output_names]


class Runtime:
    def __init__(self, directory, backend, target, threads, engine_dir=None,
                 profile_dir=None, tensorrt_python_path=None, ort_profile=False):
        # OpenCV also implements crops/resizing for ORT and TensorRT runs.
        # Apply the requested CPU thread limit consistently across backends.
        cv2.setNumThreads(threads)
        self.directory = Path(directory)
        self.backend = backend
        self.metadata = json.loads((self.directory / 'export.json').read_text())
        self.variant = self.metadata['variant']
        self.split = self.variant == 'split'
        self.prediction_input_names = {
            v.name for v in onnx.load(self.directory / 'prediction.onnx').graph.input
        }
        self.template_names = [
            v.name for v in onnx.load(self.directory / 'template.onnx').graph.output
        ]
        self.search_names = ([
            v.name for v in onnx.load(self.directory / 'search.onnx').graph.output
        ] if self.split else [])
        self.search_input_names = ({v.name for v in onnx.load(
            self.directory / 'search.onnx').graph.input} if self.split else set())
        if backend == 'opencv':
            self.template = cv2.dnn.readNetFromONNX(str(self.directory / 'template.onnx'))
            self.prediction = cv2.dnn.readNetFromONNX(str(self.directory / 'prediction.onnx'))
            self.search = cv2.dnn.readNetFromONNX(str(self.directory / 'search.onnx')) if self.split else None
            networks = [self.template, self.prediction] + ([self.search] if self.search else [])
            if target.startswith('cuda'):
                available = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)
                selected = cv2.dnn.DNN_TARGET_CUDA_FP16 if target == 'cuda_fp16' else cv2.dnn.DNN_TARGET_CUDA
                if selected not in available:
                    raise RuntimeError('OpenCV CUDA target unavailable: ' + str(available))
                for net in networks:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    net.setPreferableTarget(selected)
            elif target != 'cpu':
                raise ValueError('OpenCV target must be cpu/cuda/cuda_fp16')
            self.provider = 'opencv_' + target
        elif backend == 'ort':
            import onnxruntime as ort
            provider = 'CUDAExecutionProvider' if target == 'cuda' else 'CPUExecutionProvider'
            if target not in ('cpu', 'cuda'):
                raise ValueError('ONNX Runtime target must be cpu/cuda')
            if provider not in ort.get_available_providers():
                raise RuntimeError(provider + ' unavailable')
            ort.set_default_logger_severity(3)
            def session(name):
                # ORT's default prefix contains only a timestamp, so sessions
                # created in the same second can overwrite each other's logs.
                prefix = Path(profile_dir or self.directory) / (Path(name).stem + '_ort')
                options = ort_session_options(ort, threads, prefix if ort_profile else None)
                s = ort.InferenceSession(str(self.directory / name), sess_options=options, providers=[provider])
                if s.get_providers()[0] != provider:
                    raise RuntimeError('Requested provider not active for ' + name)
                return s
            self.template = session('template.onnx')
            self.prediction = session('prediction.onnx')
            self.search = session('search.onnx') if self.split else None
            self.provider = provider
        else:
            trt = import_tensorrt(tensorrt_python_path)
            self.tensorrt_python_module = str(Path(trt.__file__).resolve())
            import torch
            if target != 'cuda' or not torch.cuda.is_available():
                raise RuntimeError('TensorRT backend requires --target cuda and available CUDA')
            if engine_dir is None:
                raise ValueError('--engine-dir required for TensorRT')
            engine_manifest = json.loads((Path(engine_dir) / 'manifest.json').read_text())
            for graph, record in engine_manifest['graphs'].items():
                if sha256(self.directory / graph) != record['sha256']:
                    raise ValueError('TensorRT engine was built from a different ONNX graph: ' + graph)
            self.precision = engine_manifest['precision']
            def engine(name, outputs):
                return TRTEngine(Path(engine_dir) / Path(name).stem / 'engine.plan', outputs, trt)
            self.template = engine('template.onnx', self.template_names)
            self.prediction = engine('prediction.onnx', ['cls', 'loc'])
            self.search = engine('search.onnx', self.search_names) if self.split else None
            self.provider = 'TensorRT ' + trt.__version__

    def _run(self, session, feeds, output_names=None):
        if self.backend == 'ort':
            return session.run(output_names, feeds)
        if self.backend == 'trt':
            return session.run(feeds)
        for name, value in feeds.items():
            session.setInput(value, name)
        return session.forward(output_names) if output_names else session.forward()

    def encode_template(self, patch):
        result = self._run(self.template, {'image': patch}, self.template_names)
        self.template_cache = dict(zip(self.template_names, result))
        return tuple(result)

    def encode_search(self, patch):
        if not self.split:
            return (patch,)
        feeds = dict(self.template_cache, image=patch)
        return tuple(self._run(self.search, {name: feeds[name] for name in self.search_input_names}, self.search_names))

    def predict(self, template, search):
        names = self.template_names
        feeds = dict(zip(names, template))
        if self.split:
            feeds.update(dict(zip(self.search_names, search)))
        else:
            feeds['image'] = search[0]
        # Pruned cache inputs do not appear in the prediction graph.
        feeds = {name: feeds[name] for name in self.prediction_input_names}
        return self._run(self.prediction, feeds, ['cls', 'loc'])


class Tracker:
    """Keep the repository's OpenCV tracker equations but swap graph execution."""
    def __init__(self, runtime, crop_method='legacy'):
        if crop_method not in ('legacy', 'roi_opencv'):
            raise ValueError('Unknown crop method: ' + crop_method)
        from bin.test_onnx_opencv import OpenCVDNNNanoTracker
        class Adapter(OpenCVDNNNanoTracker):
            def __init__(self, owner):
                self.owner = owner
                self.window = None
                self.points = None
                self.times = {}
                self.roi_cropper = ReusableROICropper() if crop_method == 'roi_opencv' else None
            def _get_subwindow(self, *args):
                t = time.perf_counter_ns()
                out = self.roi_cropper(*args) if self.roi_cropper is not None else super()._get_subwindow(*args)
                self.times['preprocess_ms'] = (time.perf_counter_ns() - t) / 1e6
                return out
            def _forward_backbone(self, patch, template=False):
                t = time.perf_counter_ns()
                out = self.owner.encode_template(patch) if template else self.owner.encode_search(patch)
                self.times['template_ms' if template else 'backbone_ms'] = (time.perf_counter_ns() - t) / 1e6
                return out
            def _forward_head(self, zf, xf):
                t = time.perf_counter_ns()
                out = self.owner.predict(zf, xf)
                self.times['prediction_ms'] = (time.perf_counter_ns() - t) / 1e6
                return out
        self.impl = Adapter(runtime)
    def init(self, image, box):
        self.impl.init(image, box)
    def track(self, image):
        return self.impl.track(image)
    @property
    def times(self):
        return self.impl.times


def boxes(path):
    out = []
    for line in path.read_text().splitlines():
        row = [float(v) for v in re.split(r'[,\s]+', line.strip()) if v]
        if len(row) != 4:
            raise ValueError('Expected xywh ground truth in ' + str(path))
        out.append(row)
    return out


def overlap(a, b):
    x = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - x * y
    return x * y / union if union > 0 else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=['opencv', 'ort', 'trt'], default='opencv')
    p.add_argument('--target', choices=['cpu', 'cuda', 'cuda_fp16'], default='cpu')
    p.add_argument('--engine-dir', type=Path,
                   help='Output directory made by check_tensorrt.py on this Jetson')
    p.add_argument('--tensorrt-python-path', type=Path,
                   help='Directory containing installed TensorRT bindings compatible with this Python')
    p.add_argument('--ort-profile', action='store_true',
                   help='Record ORT node events; use short diagnostic runs, not full FPS measurements')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--crop-method', choices=['legacy', 'roi_opencv'], default='legacy',
                   help='Crop implementation; roi_opencv preserves pixels and reuses contiguous output buffers')
    p.add_argument('--warmup-frames', type=int, default=10)
    p.add_argument('--videos', nargs='*')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.threads < 1 or a.warmup_frames < 0:
        p.error('threads >= 1 and warmup-frames >= 0 required')
    a.output.mkdir(parents=True)
    cfg.merge_from_file(a.config)
    cfg.CUDA = False
    runtime = Runtime(a.export, a.backend, a.target, a.threads, a.engine_dir,
                      profile_dir=a.output, tensorrt_python_path=a.tensorrt_python_path,
                      ort_profile=a.ort_profile)
    manifest = {'model_id': a.model_id, 'checkpoint_id': runtime.metadata['checkpoint_sha256'],
                'dataset': 'GOT-10k', 'split': 'val', 'run_id': a.run_id,
                'variant': runtime.variant, 'backend': a.backend, 'provider': runtime.provider,
                'precision': getattr(runtime, 'precision', 'input FP32; backend target controls arithmetic'),
                'target': a.target, 'threads': a.threads, 'warmup_frames': a.warmup_frames,
                'tensorrt_python_module': getattr(runtime, 'tensorrt_python_module', None),
                'ort_profiling': a.backend == 'ort' and a.ort_profile,
                'crop_method': a.crop_method,
                'graph_hashes': runtime.metadata['graphs'], 'config_sha256': sha256(a.config),
                'engine_hashes': ({path.stem: sha256(a.engine_dir / path.stem / 'engine.plan')
                                   for path in a.export.glob('*.onnx')} if a.backend == 'trt' else None),
                'environment': environment(), 'image_decode_in_timing': False,
                'measurement': 'synchronous tracker wall clock; preparation and postprocessing included',
                'memory_peak': 'not measured; use tegrastats/Nsight separately'}
    write_json(a.output / 'manifest.json', manifest)
    ids = {k: manifest[k] for k in ('model_id', 'checkpoint_id', 'dataset', 'split', 'run_id', 'crop_method')}
    seqs = sorted(d for d in a.dataset_root.iterdir() if d.is_dir() and (d / 'groundtruth.txt').exists())
    if a.videos:
        seqs = [s for s in seqs if s.name in set(a.videos)]
        if len(seqs) != len(set(a.videos)):
            raise ValueError('Requested sequence missing')
    if not seqs:
        raise ValueError('No sequences')
    frame_rows, latency_rows, seq_rows = [], [], []
    sustained_starts = []
    sustained_end = None
    for seq in seqs:
        gt = boxes(seq / 'groundtruth.txt')
        cover_path = seq / 'cover.label'
        covers = [float(v) for v in cover_path.read_text().split()] if cover_path.exists() else None
        if covers is not None and len(covers) != len(gt):
            raise ValueError('cover.label length differs for ' + seq.name)
        image_dir = seq / 'img' if (seq / 'img').is_dir() else seq
        frames = sorted(v for v in image_dir.iterdir() if v.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if len(frames) != len(gt):
            raise ValueError('Frame/GT mismatch for ' + seq.name)
        tracker = Tracker(runtime, a.crop_method)
        valid_ious = []
        for index, (path, target) in enumerate(zip(frames, gt)):
            frame_wall_start = time.perf_counter_ns()
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError('Unreadable image ' + str(path))
            tracker.times.clear()
            t = time.perf_counter_ns()
            if index == 0:
                tracker.init(image, target)
                pred = target
            else:
                pred = tracker.track(image)['bbox']
            elapsed = (time.perf_counter_ns() - t) / 1e6
            is_warmup = index > 0 and index <= a.warmup_frames
            if index > a.warmup_frames:
                sustained_starts.append(frame_wall_start)
                sustained_end = time.perf_counter_ns()
            iou = overlap(target, pred)
            valid = index > 0 and (covers is None or covers[index] > 0)
            if valid:
                valid_ious.append(iou)
            frame_rows.append(dict(ids, sequence=seq.name, frame=index, gt_x=target[0], gt_y=target[1],
                gt_w=target[2], gt_h=target[3], pred_x=pred[0], pred_y=pred[1],
                pred_w=pred[2], pred_h=pred[3], iou=iou, valid=valid,
                cover='' if covers is None else covers[index]))
            latency_rows.append(dict(ids, sequence=seq.name, frame=index,
                phase='init' if index == 0 else ('warmup' if is_warmup else 'track'),
                tracker_ms=elapsed, preprocess_ms=tracker.times.get('preprocess_ms', ''),
                backbone_ms=tracker.times.get('backbone_ms', ''),
                prediction_ms=tracker.times.get('prediction_ms', ''),
                template_ms=tracker.times.get('template_ms', ''),
                postprocess_residual_ms=elapsed - sum(tracker.times.values())))
        seq_rows.append(dict(ids, sequence=seq.name, frames=len(valid_ious),
                             ao=float(np.mean(valid_ious)), sr05=float(np.mean(np.array(valid_ious) >= 0.5))))
    track_times = [r['tracker_ms'] for r in latency_rows if r['phase'] == 'track']
    if not track_times:
        raise ValueError('No measured frames after warmup')
    sustained_wall_ms = (sustained_end - sustained_starts[0]) / 1e6
    quality_rows = [r for r in frame_rows if r['valid']]
    summary = dict(ids, backend=a.backend, target=a.target, variant=runtime.variant,
                   **latency_stats(track_times),
                   sustained_fps=1000 * len(track_times) / sustained_wall_ms,
                   sustained_includes_image_decode=True,
                   initialization_mean_ms=float(np.mean([r['tracker_ms'] for r in latency_rows if r['phase'] == 'init'])),
                   ao=float(np.mean([r['iou'] for r in quality_rows])),
                   sr05=float(np.mean([r['iou'] >= 0.5 for r in quality_rows])))
    for filename, rows in (('summary.csv', [summary]), ('per_sequence.csv', seq_rows),
                           ('per_frame.csv', frame_rows), ('latency.csv', latency_rows)):
        write_csv(a.output / filename, rows)
    if a.backend == 'ort' and a.ort_profile:
        providers = {}
        for name in ('template', 'prediction', 'search'):
            session = getattr(runtime, name)
            if session is None:
                continue
            profile_path = Path(session.end_profiling())
            events = json.loads(profile_path.read_text())
            for event in events:
                provider = event.get('args', {}).get('provider')
                if provider:
                    providers[provider] = providers.get(provider, 0) + 1
            profile_path.replace(a.output / (name + '_ort_profile.json'))
        manifest['ort_node_events_by_provider'] = providers
        write_json(a.output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
