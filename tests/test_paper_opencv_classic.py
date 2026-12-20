"""Protocol checks for OpenCV adapters and paired paper comparisons."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.paper import run_opencv_classic as classic
from tools.paper import compare_classic as comparison


def test_factory_prefers_current_and_supports_legacy(monkeypatch):
    current, legacy = lambda: 'current', lambda: 'legacy'
    monkeypatch.setattr(classic, 'cv2', SimpleNamespace(
        TrackerKCF_create=current, legacy=SimpleNamespace(TrackerKCF_create=legacy)))
    assert classic.factory('KCF')[0]() == 'current'
    monkeypatch.setattr(classic, 'cv2', SimpleNamespace(legacy=SimpleNamespace(TrackerKCF_create=legacy)))
    assert classic.factory('KCF')[0]() == 'legacy'
    with pytest.raises(RuntimeError, match='unavailable'):
        classic.factory('MOSSE')


@pytest.mark.parametrize('init_result', [None, True])
def test_loss_does_not_reset_and_recovery_is_allowed(monkeypatch, init_result):
    calls = []
    updates = iter([(False, (4, 4, 5, 5)), (True, (6, 7, 8, 9)), (True, (np.nan, 0, 1, 1))])
    backend = SimpleNamespace(init=lambda image, box: calls.append(box) or init_result,
                              update=lambda image: next(updates))
    monkeypatch.setattr(classic, 'factory', lambda _: (lambda: backend, 'fake'))
    tracker = classic.ClassicTracker('KCF', 42)
    image = np.zeros((20, 20, 3), np.uint8)
    tracker.init(image, [1.2, 2.8, 5.4, 6.1])
    assert calls == [(1, 3, 5, 6)]
    assert tracker.track(image) == {'bbox': [0., 0., 0., 0.], 'best_score': None, 'update_ok': False}
    assert tracker.track(image)['bbox'] == [6., 7., 8., 9.]
    assert tracker.track(image)['update_ok'] is False
    assert len(calls) == 1


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fake_run(path, model, ious):
    path.mkdir()
    manifest = {'model_id': model, 'dataset': 'GOT-10k', 'split': 'val',
                'sr_threshold': .5, 'benchmark_eligible': True}
    (path / 'manifest.json').write_text(json.dumps(manifest))
    rows = [dict(model_id=model, sequence='seq', frame=i, valid=i > 0,
                 iou=iou, gt_x=0, gt_y=0, gt_w=10, gt_h=10,
                 pred_x=0, pred_y=0, pred_w=10, pred_h=10) for i, iou in enumerate(ious)]
    save_csv(path / 'per_frame.csv', rows)
    save_csv(path / 'latency.csv', [dict(sequence='seq', frame=i, tracker_ms=10,
             phase='init' if i == 0 else 'track') for i in range(len(ious))])
    return rows


def test_pairing_rejects_coverage_gt_and_visibility_mismatches(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    fake_run(a, 'a', [1, .2, .8])
    fake_run(b, 'b', [1, .3])
    with pytest.raises(ValueError, match='coverage'):
        comparison.load_runs([a, b])
    rows = fake_run(tmp_path / 'c', 'c', [1, .3, .7])
    c = tmp_path / 'c'
    rows[1]['gt_x'] = 1
    save_csv(c / 'per_frame.csv', rows)
    with pytest.raises(ValueError, match='Ground truth'):
        comparison.load_runs([a, c])
    rows[1].update(gt_x=0, valid=False)
    save_csv(c / 'per_frame.csv', rows)
    with pytest.raises(ValueError, match='visibility'):
        comparison.load_runs([a, c])


def test_summary_excludes_init_and_reports_paired_delta(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    fake_run(a, 'a', [1, 0, .5])
    fake_run(b, 'b', [1, .5, 1])
    runs = comparison.load_runs([a, b])
    summary, sequences, pairs, intervals = comparison.summarize(runs, 'a', bootstrap=20)
    assert summary[0]['ao'] == .25
    assert summary[0]['sr50'] == .5
    assert summary[1]['sr75'] == .5
    assert summary[0]['fps'] == 100
    assert pairs[0]['delta_ao'] == .5
    assert intervals[0]['bootstrap_95_low'] == .5


def test_test_split_cannot_be_used_as_validation(tmp_path):
    (tmp_path / 'GOT-10k_Test_000001').mkdir()
    with pytest.raises(ValueError, match='No GOT-10k_Val'):
        classic.dataset_sequences(tmp_path)
