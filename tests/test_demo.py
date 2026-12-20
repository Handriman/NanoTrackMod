"""Exercise demo input handling and the CPU tracking lifecycle without a GUI."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch


@pytest.fixture
def demo():
    path = Path(__file__).resolve().parents[1] / 'bin/demo.py'
    spec = importlib.util.spec_from_file_location('nanotrack_demo', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_video_preserves_first_frame_and_releases_capture(demo, monkeypatch):
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(3)]
    pending = iter(frames)
    capture = SimpleNamespace(
        isOpened=lambda: True,
        read=lambda: (True, frame) if (frame := next(pending, None)) is not None
        else (False, None),
        release=lambda: released.append(True))
    released = []
    monkeypatch.setattr(demo.cv2, 'VideoCapture', lambda source: capture)
    actual = list(demo.get_frames('video.MP4'))
    assert len(actual) == 3
    assert actual[0] is frames[0]
    assert released == [True]

    stream = demo.get_frames('video.MP4')
    next_stream_frames = iter(frames)
    capture.read = lambda: (True, next(next_stream_frames))
    next(stream)
    stream.close()
    assert released == [True, True]


def test_image_sequence_uses_natural_order_and_supports_png(demo, tmp_path):
    for name, value in [('frame10.png', 10), ('frame2.jpg', 2), ('frame1.png', 1)]:
        assert cv2.imwrite(str(tmp_path / name), np.full((8, 8, 3), value, np.uint8))
    frames = list(demo.get_frames(str(tmp_path)))
    assert [int(frame[0, 0, 0]) for frame in frames] == [1, 2, 10]


def test_invalid_sources_fail_clearly(demo, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='No images'):
        list(demo.get_frames(str(tmp_path)))
    with pytest.raises(FileNotFoundError, match='does not exist'):
        list(demo.get_frames(str(tmp_path / 'missing')))
    released = []
    capture = SimpleNamespace(isOpened=lambda: False,
                              release=lambda: released.append(True))
    monkeypatch.setattr(demo.cv2, 'VideoCapture', lambda source: capture)
    with pytest.raises(RuntimeError, match='Could not open'):
        list(demo.get_frames('missing.mp4'))
    assert released == [True]


def test_demo_tracks_on_cpu_and_cleans_up_after_quit(demo, monkeypatch):
    calls = []
    model = torch.nn.Linear(1, 1)
    tracker = SimpleNamespace(
        init=lambda frame, bbox: calls.append(('init', tuple(bbox))),
        track=lambda frame: calls.append(('track', torch.is_inference_mode_enabled()))
        or {'bbox': [1, 2, 3, 4]})
    monkeypatch.setattr(demo, 'cfg', SimpleNamespace(
        CUDA=True, merge_from_file=lambda path: None))
    monkeypatch.setattr(demo.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(demo, 'ModelBuilder', lambda: model)
    monkeypatch.setattr(demo, 'load_pretrain', lambda model, path: model)
    monkeypatch.setattr(demo, 'build_tracker', lambda model: tracker)

    def frames(source):
        try:
            for _ in range(3):
                yield np.zeros((16, 16, 3), np.uint8)
        finally:
            calls.append(('closed', True))

    monkeypatch.setattr(demo, 'get_frames', frames)
    monkeypatch.setattr(demo.cv2, 'namedWindow', lambda *args: None)
    monkeypatch.setattr(demo.cv2, 'imshow', lambda *args: None)
    keys = iter([-1, ord('q')])
    monkeypatch.setattr(demo.cv2, 'waitKey', lambda delay: next(keys))
    monkeypatch.setattr(demo.cv2, 'destroyAllWindows',
                        lambda: calls.append(('destroyed', True)))
    demo.main(['--bbox', '1', '2', '3', '4'])
    assert model.weight.device.type == 'cpu'
    assert not model.training
    assert calls == [('init', (1, 2, 3, 4)), ('track', True),
                     ('closed', True), ('destroyed', True)]
