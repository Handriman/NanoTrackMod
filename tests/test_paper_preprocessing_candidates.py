"""Pixel-level crop checks on tiny synthetic arrays, without models/benchmarks."""
import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.paper.preprocessing_candidates import (
    ReusableROICropper, direct_remap_crop, legacy_crop, legacy_uint8_crop, roi_crop)


@pytest.fixture(scope='module')
def reference_crop():
    # Isolate the actual tracker method so tests do not import its evaluation
    # framework, PyTorch model modules, checkpoints or CUDA backends.
    path = Path(__file__).resolve().parents[1] / 'bin/test_onnx_opencv.py'
    tree = ast.parse(path.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OpenCVDNNNanoTracker')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '_get_subwindow')
    namespace = {'np': np, 'cv2': cv2}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return lambda *args: namespace['_get_subwindow'](None, *args)


@pytest.mark.parametrize('side', [1, 2, 7, 13, 31, 61])
@pytest.mark.parametrize('model_size', [1, 5, 13])
def test_exact_candidates_match_tracker_for_fractional_centers_and_borders(reference_crop, side, model_size):
    image = np.random.default_rng(2026).integers(0, 256, (9, 13, 3), dtype=np.uint8)
    average = np.array([10.9, 20.5, 30.1])
    for position in [(6, 4), (6.25, 4.75), (0, 0), (13, 9), (-2.5, 4),
                     (6, -3), (100, -100)]:
        args = image, position, model_size, side, average
        expected = reference_crop(*args)
        for method in (legacy_crop, legacy_uint8_crop, roi_crop):
            actual = method(*args)
            np.testing.assert_array_equal(actual, expected)
        assert roi_crop(*args).flags.c_contiguous


def test_roi_reuses_contiguous_output_and_preserves_input(reference_crop):
    image = np.arange(9 * 13 * 3, dtype=np.uint8).reshape(9, 13, 3)
    before = image.copy()
    args = image, (0, 0), 5, 13, np.array([10.9, 20.5, 30.1])
    output = np.empty((1, 3, 5, 5), dtype=np.float32)
    assert roi_crop(*args, output=output) is output
    np.testing.assert_array_equal(output, reference_crop(*args))
    np.testing.assert_array_equal(image, before)


def test_direct_remap_preserves_constant_bgr_and_output_contract():
    color = np.array([3, 21, 77], dtype=np.uint8)
    image = np.empty((9, 13, 3), dtype=np.uint8)
    image[:] = color
    out = direct_remap_crop(image, (0, 0), 5, 61, color)
    assert out.shape == (1, 3, 5, 5) and out.dtype == np.float32 and out.flags.c_contiguous
    np.testing.assert_array_equal(out, np.broadcast_to(color[None, :, None, None], out.shape))


def test_buffered_cropper_keeps_template_and_search_outputs_separate(reference_crop):
    image = np.arange(9 * 13 * 3, dtype=np.uint8).reshape(9, 13, 3)
    average = np.array([10.9, 20.5, 30.1])
    cropper = ReusableROICropper()
    template = cropper(image, (0, 0), 5, 13, average)
    template_saved = template.copy()
    search = cropper(image, (6, 4), 7, 9, average)
    assert not np.shares_memory(template, search)
    np.testing.assert_array_equal(template, template_saved)
    assert cropper(image, (6, 4), 7, 9, average) is search
    np.testing.assert_array_equal(search, reference_crop(image, (6, 4), 7, 9, average))
