"""Metadata regressions; no model loading, export or benchmark execution."""
import json

import numpy as np
import pytest

from tools.paper.common import write_json


def test_backend_metadata_preserves_numpy_numeric_types(tmp_path):
    path = tmp_path / 'manifest.json'
    write_json(path, {'opencv_cuda_targets': [np.int32(6), np.int64(7)],
                     'enabled': np.bool_(True), 'latency': np.float32(1.25),
                     'shape': np.array([1, 3, 127, 127], dtype=np.int32)})
    assert json.loads(path.read_text()) == {
        'opencv_cuda_targets': [6, 7], 'enabled': True, 'latency': 1.25,
        'shape': [1, 3, 127, 127]}


@pytest.mark.parametrize('value', [float('nan'), np.float32('inf'),
                                 np.array([float('-inf')])])
def test_metadata_rejects_nonfinite_numbers(tmp_path, value):
    path = tmp_path / 'invalid.json'
    with pytest.raises(ValueError):
        write_json(path, {'value': value})
    assert not path.exists()


def test_metadata_rejects_unsupported_objects(tmp_path):
    path = tmp_path / 'invalid.json'
    with pytest.raises(TypeError, match='not JSON serializable'):
        write_json(path, {'value': object()})
    assert not path.exists()
