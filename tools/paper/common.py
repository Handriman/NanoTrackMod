"""Shared, explicit conventions for paper experiments (no work on import)."""
import csv
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'unavailable': str(error)}


def environment():
    import cv2
    import torch
    return {
        'platform': platform.platform(), 'python': sys.version,
        'torch': torch.__version__, 'cuda_build': torch.version.cuda,
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(),
        'opencv_build': cv2.getBuildInformation(),
        'opencv_cuda_targets': [int(target) for target in
                                cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)],
        'git_commit': command(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']),
        'git_status': command(['git', '-C', str(ROOT), 'status', '--porcelain']),
        'nvpmodel': command(['nvpmodel', '-q', '--verbose']),
        'jetson_clocks': command(['jetson_clocks', '--show']),
    }


def json_default(value):
    """Preserve numeric types from NumPy-based backends in JSON metadata."""
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError('Object of type {} is not JSON serializable'.format(type(value).__name__))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False, default=json_default))


def ort_session_options(ort, threads, profile_prefix):
    """Profile only explicit diagnostic runs, with unique session prefixes."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = profile_prefix is not None
    if profile_prefix is not None:
        options.profile_file_prefix = str(Path(profile_prefix).resolve())
    return options


def import_tensorrt(python_path=None):
    """Optionally expose explicitly selected bindings to a Jetson venv."""
    if python_path is not None:
        path = Path(python_path).resolve()
        if not path.is_dir():
            raise FileNotFoundError('TensorRT Python package directory does not exist: ' + str(path))
        # Keep the active environment's existing packages ahead of system ones.
        if str(path) not in sys.path:
            sys.path.append(str(path))
        importlib.invalidate_caches()
    try:
        return importlib.import_module('tensorrt')
    except ModuleNotFoundError as error:
        if error.name != 'tensorrt':
            raise RuntimeError('TensorRT bindings were found, but dependency {} is missing; '
                               'check their Python ABI and installation'.format(error.name)) from error
        raise RuntimeError(
            'TensorRT Python bindings are unavailable in {} (Python {}). '
            'trtexec is a separate executable and does not prove Python bindings are installed. '
            'Use --tensorrt-python-path to expose an installed compatible package directory, '
            'or install matching bindings in this environment.'.format(
                sys.executable, platform.python_version())) from error


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text('')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latency_stats(values):
    import numpy as np
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {}
    return {'frames': len(a), 'mean_ms': float(a.mean()),
            'median_ms': float(np.median(a)), 'p90_ms': float(np.percentile(a, 90)),
            'p95_ms': float(np.percentile(a, 95)),
            'fps': float(1000 / a.mean())}


def load_model(config, checkpoint, device, fusion='learned'):
    import torch
    threads = os.environ.get('NANOTRACK_PAPER_THREADS')
    if threads:
        torch.set_num_threads(int(threads))
    from nanotrack.core.config import cfg
    from nanotrack.models.model_builder import ModelBuilder
    cfg.merge_from_file(str(config))
    cfg.CUDA = str(device).startswith('cuda')
    if cfg.CUDA and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    model = ModelBuilder()
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = blob.get('state_dict', blob)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    mismatch = model.load_state_dict(state, strict=False)
    missing = [k for k in mismatch.missing_keys if not k.endswith('num_batches_tracked')]
    if missing:
        raise ValueError('Incomplete model checkpoint: ' + ', '.join(missing))
    if fusion != 'learned' and not hasattr(model.ban_head, 'set_fusion_mode'):
        raise ValueError('Fusion ablation requires MultiBAN')
    if hasattr(model.ban_head, 'set_fusion_mode'):
        model.ban_head.set_fusion_mode(fusion)
    metadata = {k: blob[k] for k in ('epoch', 'seed') if k in blob and isinstance(blob[k], (int, float, str))}
    metadata['unused_checkpoint_keys'] = mismatch.unexpected_keys
    return model.eval().to(device), cfg, metadata


def array_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, dict):
        return {k: array_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [array_tree(v) for v in value]
    return value
