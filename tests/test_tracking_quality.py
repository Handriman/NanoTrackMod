"""Independent geometry, temporal leakage, cohort and cluster uncertainty checks."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools.analyze_tracking_quality import (
    aggregate, bin_values, cluster_interval, frame_metrics, load_predictions,
    load_sequence, overlap, parse_args, run_analysis, sequence_diagnostics,
)


def sequence(root, name, gt, cover=None, fps=10):
    folder = root / name
    folder.mkdir(parents=True)
    np.savetxt(folder / 'groundtruth.txt', gt, delimiter=',')
    (folder / 'meta_info.ini').write_text(
        '[METAINFO]\nresolution: (100, 100)\nanno_fps: {}Hz\n'.format(fps))
    if cover is not None:
        np.savetxt(folder / 'cover.label', cover, fmt='%d')
    return load_sequence(folder)


def test_gt_features_and_visibility_transition_are_prediction_independent(tmp_path):
    gt = np.array([[0, 0, 10, 10], [5, 0, 20, 10], [10, 0, 20, 20]], float)
    seq = sequence(tmp_path, 'seq', gt, [7, 7, 7])
    f = seq['values']
    assert np.isnan(f['motion_frame_relative'][0])
    assert f['size_relative'][1] == pytest.approx(.02)
    assert f['area_pixels'][1] == 200
    assert f['motion_frame_relative'][1] == pytest.approx(10 / np.hypot(100, 100))
    assert f['motion_frame_relative'][2] == pytest.approx(np.sqrt(50) / np.hypot(100, 100))
    assert f['area_change_ratio'][1] == 2
    assert f['aspect_change_ratio'][1] == 2
    assert f['sequence_seconds'][0] == pytest.approx(.2)
    assert f['progress'].tolist() == [0, .5, 1]
    seq['values']['visible'][1] = False
    # Reload with actual absence of visibility to test adjacent GT transitions.
    np.savetxt(tmp_path / 'seq/cover.label', [7, 0, 7], fmt='%d')
    seq = load_sequence(tmp_path / 'seq')
    assert np.isnan(seq['values']['motion_frame_relative']).all()
    data = frame_metrics(seq, gt)
    assert data['eligible'].tolist() == [False, False, True]


def test_iou_modes_match_known_bundled_got10k_clipping_without_mutation():
    gt = np.array([[-5, 0, 10, 10]], float)
    pred = np.array([[0, 0, 10, 10]], float)
    original = gt.copy()
    assert overlap(gt, pred, 100, 100, 'got10k')[0] == pytest.approx(1)
    assert overlap(gt, pred, 100, 100, 'unbounded')[0] == pytest.approx(1 / 3)
    np.testing.assert_array_equal(gt, original)


def test_size_errors_detect_wrong_proportions_even_at_equal_area(tmp_path):
    gt = np.tile([10., 10, 10, 10], (3, 1))
    seq = sequence(tmp_path, 'seq', gt, [7, 7, 7])
    pred = gt.copy()
    pred[1] = [5, 12.5, 20, 5]  # Same center and area; wrong width and height.
    data = frame_metrics(seq, pred)
    assert data['center_error_px'][1] == 0
    assert data['area_error_relative'][1] == pytest.approx(0)
    assert data['width_error_relative'][1] == 1
    assert data['height_error_relative'][1] == .5
    assert data['aspect_error_relative'][1] == 3
    assert data['width_error_signed'][1] > 0
    assert data['height_error_signed'][1] < 0


def test_past_error_features_do_not_see_current_or_future_predictions(tmp_path):
    gt = np.tile([10., 10, 10, 10], (7, 1))
    seq = sequence(tmp_path, 'seq', gt, [7] * 7)
    pred = gt.copy()
    pred[1:3, 0] = 70
    a = frame_metrics(seq, pred)
    changed = pred.copy()
    changed[3:, 0] = 80
    b = frame_metrics(seq, changed)
    for key in ('previous_iou', 'previous_center_error_frame_relative', 'prior_failure_streak', 'prior_mean_iou'):
        np.testing.assert_allclose(a[key][:4], b[key][:4], equal_nan=True)
    assert np.isnan(a['previous_iou'][1])  # Exclude initialized perfect box.
    assert a['prior_failure_streak'][3] == 2
    assert a['prior_mean_iou'][3] == 0
    assert a['cumulative_ao'][3] == pytest.approx(1 / 3)
    args = parse_args(['--output', str(tmp_path / 'out'), '--loss-frames', '2'])
    row, episodes = sequence_diagnostics('seq', a, args)
    assert row['first_sustained_failure'] == 1
    assert episodes[0]['recovery_frame'] == 3
    assert episodes[0]['length'] == 2


def test_missing_annotations_are_unknown_not_fully_visible_codes(tmp_path):
    gt = np.tile([0., 0, 10, 10], (3, 1))
    seq = sequence(tmp_path, 'seq', gt)
    data = frame_metrics(seq, gt)
    assert np.isnan(data['visibility_code']).all()
    assert seq['missing_labels'] == ['cover', 'absence', 'cut_by_image']
    assert data['eligible'].tolist() == [False, True, True]
    codes, labels = bin_values(np.array([0, .1, .5, 1, np.nan]), [0, .5, 1])
    assert codes.tolist() == [0, 0, 1, 1, 2]
    assert labels[-1] == 'missing/out-of-range'
    with pytest.raises(ValueError, match='strictly increase'):
        bin_values(np.array([0.]), [0, 0, 1])


def test_cluster_bootstrap_does_not_treat_repeated_frames_as_independent():
    sums, counts = np.array([0., 10.]), np.array([10, 10])
    a = cluster_interval(sums, counts, 1000, np.random.default_rng(1))
    b = cluster_interval(sums * 100, counts * 100, 1000, np.random.default_rng(1))
    assert a == b
    assert a == (0., 1.)
    assert np.isnan(cluster_interval(np.array([1.]), np.array([2]), 100, np.random.default_rng())[0])


def save_predictions(folder, seq, boxes):
    target = folder / seq
    target.mkdir(parents=True)
    np.savetxt(target / (seq + '_001.txt'), boxes, delimiter=',')


def test_end_to_end_paired_cohort_reconciles_frame_and_sequence_weights(tmp_path):
    dataset = tmp_path / 'dataset'
    first = np.tile([10., 10, 10, 10], (3, 1))
    second = np.tile([10., 10, 10, 10], (5, 1))
    sequence(dataset, 'short', first, [7] * 3)
    sequence(dataset, 'long', second, [7] * 5)
    for name, gt in [('short', first), ('long', second)]:
        save_predictions(tmp_path / 'perfect', name, gt)
        bad = gt.copy()
        if name == 'long':
            bad[1:, 0] = 80
        save_predictions(tmp_path / 'mixed', name, bad)
    output = tmp_path / 'out'
    args = parse_args(['--dataset-root', str(dataset), '--output', str(output),
                       '--run', 'perfect=' + str(tmp_path / 'perfect'),
                       '--run', 'mixed=' + str(tmp_path / 'mixed'),
                       '--baseline', 'perfect', '--bootstrap', '100', '--no-plots',
                       '--min-frames', '1', '--min-sequences', '2', '--save-frames'])
    summaries = run_analysis(args)
    mixed = next(r for r in summaries if r['model'] == 'mixed')
    assert mixed['frames'] == 6
    assert mixed['ao'] == pytest.approx(1 / 3)
    assert mixed['ao_sequence_mean'] == pytest.approx(.5)
    with (output / 'paired_deltas.csv').open() as stream:
        overall = next(csv.DictReader(stream))
    assert float(overall['delta_ao']) == pytest.approx(-2 / 3)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(manifest['sequences']) == 2
    assert manifest['bootstrap']['unit'].startswith('contributing whole sequences')
    assert (output / 'mixed_frames.csv.gz').is_file()
    with pytest.raises(FileExistsError):
        run_analysis(args)
    # Incomplete models must fail before any output directory is created.
    (tmp_path / 'mixed/long/long_001.txt').unlink()
    args.output = tmp_path / 'incomplete'
    with pytest.raises(FileNotFoundError):
        run_analysis(args)
    assert not args.output.exists()


def test_csv_reader_rejects_duplicate_missing_and_wrong_gt_frames(tmp_path):
    gt = np.tile([0., 0, 10, 10], (3, 1))
    seq = sequence(tmp_path, 'seq', gt, [7] * 3)
    path = tmp_path / 'per_frame.csv'
    rows = [dict(sequence='seq', frame=i, **{'pred_' + c: v for c, v in zip('xywh', box)},
                 **{'gt_' + c: v for c, v in zip('xywh', box)}) for i, box in enumerate(gt)]

    def write(values):
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(values)

    write(rows + [rows[1]])
    with pytest.raises(ValueError, match='Duplicate'):
        load_predictions(path, {'seq': seq})
    write(rows[1:])
    with pytest.raises(ValueError, match='Missing/extra'):
        load_predictions(path, {'seq': seq})
    rows[1]['gt_w'] = 11
    write(rows)
    with pytest.raises(ValueError, match='Saved GT differs'):
        load_predictions(path, {'seq': seq})


def test_strict_success_threshold_and_sparse_support(tmp_path):
    args = parse_args(['--output', str(tmp_path / 'out'), '--bootstrap', '0'])
    data = dict(eligible=np.ones(2, bool), iou=np.array([.5, .6]))
    from tools.analyze_tracking_quality import ERRORS
    data.update({key: np.zeros(2) for key in ERRORS})
    result = aggregate(data, np.ones(2, bool), np.array([0, 1]), 2, args, np.random.default_rng(1))
    assert result['sr'] == .5
    assert not result['supported']
    empty = aggregate(data, np.zeros(2, bool), np.array([0, 1]), 2, args, np.random.default_rng(1))
    assert empty['frames'] == 0
    assert np.isnan(empty['ao'])


def test_failed_suite_job_is_not_silently_used(tmp_path):
    from tools.analyze_tracking_quality import resolve_runs
    folder = tmp_path / 'models/example/tracking'
    folder.mkdir(parents=True)
    (folder / 'per_frame.csv').write_text('sequence,frame\n')
    (tmp_path / 'status.json').write_text(json.dumps({
        'jobs': {'example/tracking/learned': {'status': 'failed'}}}))
    args = parse_args(['--paper-suite', str(tmp_path), '--output', str(tmp_path / 'out')])
    with pytest.raises(ValueError, match='not successful'):
        resolve_runs(args)


def test_display_units_preserve_percent_and_multiplier_meaning():
    from tools.analyze_tracking_quality import display_bin_labels, display_value
    assert display_value('size_relative', .01) == 1
    assert display_value('motion_frame_relative', .1) == 10
    assert display_value('progress', .5) == 50
    assert display_bin_labels('size_relative', [0, .01, .1])[:2] == ['[0; 1)', '[1; 10]']
    assert display_bin_labels('area_change_ratio', [1, 2, 4])[:2] == ['[1; 2)', '[2; 4]']
    assert display_bin_labels('motion_px', [0, 3, 10])[:2] == ['[0; 3)', '[3; 10]']


def test_integer_display_bins_do_not_show_fractional_counts_or_binary_ranges():
    from tools.analyze_tracking_quality import display_bin_labels
    assert display_bin_labels('elapsed_frames', [0, 10, 25, float('inf')]) == [
        '0–9', '10–24', '≥ 25', 'Нет данных']
    assert display_bin_labels('prior_failure_streak', [-.5, .5, 1.5, 3.5])[:3] == ['0', '1', '2–3']
    assert display_bin_labels('absence', [-.5, .5, 1.5])[:2] == ['Нет', 'Да']
    assert display_bin_labels('visibility_code', [-.5, .5, 1.5])[:2] == ['0%', '(0; 15]%']
    assert display_bin_labels('visibility_code', [6.5, 7.5, 8.5])[:2] == [
        '(90; 100)%', '100%']


def test_area_change_is_symmetric_and_not_linear_scale(tmp_path):
    gt = np.array([[0., 0, 10, 10], [0, 0, 20, 20], [0, 0, 10, 10]])
    seq = sequence(tmp_path, 'area', gt, [8, 8, 8])
    np.testing.assert_allclose(seq['values']['area_change_ratio'][1:], [4, 4])
    np.testing.assert_allclose(seq['values']['area_change_signed'][1:], [3, -.75])
    pred = gt.copy()
    pred[1, 2:] = [40, 40]
    data = frame_metrics(seq, pred)
    assert data['area_error_relative'][1] == 3  # 300% area error, not 100% linear error.


def test_replot_refuses_old_metric_schema_before_touching_artifacts(tmp_path):
    from tools.analyze_tracking_quality import replot
    (tmp_path / 'manifest.json').write_text(json.dumps({'bins': {}}))
    with pytest.raises(ValueError, match='earlier metric schema'):
        replot(tmp_path, 300)
    assert not (tmp_path / 'figures').exists()
