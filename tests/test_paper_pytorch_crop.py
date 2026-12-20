"""Synthetic crop/device tests and planning only; no model inference."""
import ast
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.paper.preprocessing_candidates import configure_pytorch_crop
from tools.paper.run_suite import plan


def test_pytorch_roi_matches_actual_legacy_cpu_crop_and_owns_buffers():
    torch = pytest.importorskip('torch')
    path = Path(__file__).resolve().parents[1] / 'nanotrack/tracker/base_tracker.py'
    tree = ast.parse(path.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SiameseTracker')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == 'get_subwindow')
    namespace = dict(torch=torch, cv2=cv2, np=np, cfg=SimpleNamespace(CUDA=False))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    Tracker = type('Tracker', (), {'get_subwindow': namespace['get_subwindow']})
    old, new, other = Tracker(), Tracker(), Tracker()
    configure_pytorch_crop(new, 'roi_opencv', torch.device('cpu'))
    configure_pytorch_crop(other, 'roi_opencv', torch.device('cpu'))
    image = np.random.default_rng(2026).integers(0, 256, (13, 17, 3), dtype=np.uint8)
    average = np.array([10.9, 20.5, 30.1])
    for pos in ((8.5, 6.5), (0, 0), (-2, 15), (100, -100), 4.25):
        for side in (5, 17, 39):
            for output in (5, 9):
                a = old.get_subwindow(image, pos, output, side, average)
                b = new.get_subwindow(image, pos, output, side, average)
                assert torch.equal(a, b)
                assert b.is_contiguous() and b.dtype == torch.float32
    args = (image, (0, 0), 5, 17, average)
    template = new.get_subwindow(*args)
    saved = template.clone()
    search = new.get_subwindow(image, (8, 6), 9, 17, average)
    assert torch.equal(template, saved)
    assert template.data_ptr() != search.data_ptr()
    assert new.get_subwindow(*args).data_ptr() == template.data_ptr()
    assert other.get_subwindow(*args).data_ptr() != template.data_ptr()


def test_legacy_selection_does_not_replace_existing_crop():
    tracker = SimpleNamespace(get_subwindow=object())
    original = tracker.get_subwindow
    configure_pytorch_crop(tracker, 'legacy', 'cpu')
    assert tracker.get_subwindow is original
    with pytest.raises(ValueError, match='Unknown'):
        configure_pytorch_crop(tracker, 'invalid', 'cpu')


def test_mixed_suite_passes_same_crop_and_warmup_to_both_backends(tmp_path):
    config, checkpoint = tmp_path / 'config.yaml', tmp_path / 'weights.pth'
    config.write_text('BAN:\n  TYPE: DepthwiseBAN\n')
    checkpoint.touch()
    args = SimpleNamespace(stages=['tracking', 'jetson'], output=tmp_path / 'output',
        device='cuda', threads=1, dataset_root=tmp_path / 'dataset', videos=None, run_id='mixed',
        variants=['split', 'cached_matmul'], backends=['ort_cuda'], crop_method='roi_opencv',
        warmup_frames=10, verify_samples=5, ort_profile=False, tensorrt_python_path=None)
    model = dict(model_id='baseline', config=str(config), checkpoint=str(checkpoint),
                 comparison_group='controlled', selection_rule='fixed')
    jobs, skipped, quality, _, benchmarks = plan(args, {}, [model])
    assert not skipped and len(quality) == 1 and len(benchmarks) == 2
    measured = [j for j in jobs if '/tracking/' in j['id'] or '/jetson/' in j['id']]
    assert len(measured) == 3
    for job in measured:
        command = job['command']
        assert command[command.index('--crop-method') + 1] == 'roi_opencv'
        assert command[command.index('--warmup-frames') + 1] == '10'
    assert not args.output.exists()
