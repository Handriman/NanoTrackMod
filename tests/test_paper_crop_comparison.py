"""Exercise scheduling and result validation using synthetic files only."""
import csv
import json

import pytest

from tools.paper.run_crop_comparison import compare_outputs, roi_jobs


def test_roi_reuses_artifacts_even_when_baseline_benchmark_failed(tmp_path):
    key = 'baseline/jetson/cached_matmul/trt_fp16'
    dependencies = ['baseline/export/cached_matmul', 'baseline/trt_build/cached_matmul/fp16']
    command = ['python', 'benchmark.py', '--export', '/shared/graphs',
               '--engine-dir', '/shared/engines', '--crop-method', 'legacy',
               '--run-id', 'first', '--output', '/old/output']
    plan = {'jobs': [{'id': key, 'command': command, 'dependencies': dependencies},
                     {'id': dependencies[0], 'command': [], 'dependencies': []}]}
    status = {'jobs': {dep: {'status': 'success'} for dep in dependencies}}
    status['jobs'][key] = {'status': 'failed'}
    jobs = roi_jobs(plan, status, tmp_path)
    assert len(jobs) == 1
    job = jobs[0]
    assert job['blocked_by'] == []
    options = dict(zip(job['command'][2::2], job['command'][3::2]))
    assert options['--export'] == '/shared/graphs'
    assert options['--engine-dir'] == '/shared/engines'
    assert options['--crop-method'] == 'roi_opencv'
    assert options['--run-id'] == 'first_roi'
    assert options['--output'] == str(tmp_path / 'models/baseline/jetson/cached_matmul_trt_fp16')
    assert command[command.index('--crop-method') + 1] == 'legacy'
    status['jobs'][dependencies[1]]['status'] = 'failed'
    assert roi_jobs(plan, status, tmp_path)[0]['blocked_by'] == [dependencies[1]]


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture_pair(root):
    for method, fps, pre in [('legacy', 20, 30), ('roi_opencv', 40, 5)]:
        folder = root / method / 'models/baseline/jetson/cached_matmul_ort_cuda'
        folder.mkdir(parents=True)
        manifest = dict(checkpoint_id='checkpoint', config_sha256='config',
                        graph_hashes={'prediction': 'sha'}, engine_hashes=None,
                        backend='ort', target='cuda', precision='fp32', threads=1,
                        warmup_frames=10, dataset='GOT-10k', split='val',
                        ort_profiling=False, crop_method=method)
        (folder / 'manifest.json').write_text(json.dumps(manifest))
        write_csv(folder / 'summary.csv', [dict(frames=2, checkpoint_id='checkpoint',
                  fps=fps, sustained_fps=fps - 1, ao=0.6, sr05=0.7)])
        write_csv(folder / 'latency.csv', [dict(phase='init', preprocess_ms=1000),
                  dict(phase='track', preprocess_ms=pre), dict(phase='track', preprocess_ms=pre)])
        write_csv(folder / 'per_frame.csv', [dict(sequence='seq1', frame=1, valid=True),
                  dict(sequence='seq1', frame=2, valid=True)])
    key = 'baseline/jetson/cached_matmul/ort_cuda'
    status = {'jobs': {key: {'status': 'success'}}}
    return [{'id': key}], status


def test_comparison_includes_speed_and_quality(tmp_path):
    jobs, status = fixture_pair(tmp_path)
    row, = compare_outputs(tmp_path, jobs, status, status)
    assert row['comparison_valid']
    assert row['tracker_speedup'] == 2
    assert row['preprocessing_speedup'] == 6
    assert row['delta_ao'] == 0
    assert row['delta_sr05'] == 0
    assert (tmp_path / 'comparisons.csv').is_file()


@pytest.mark.parametrize('change', ['hash', 'coverage', 'failed', 'missing'])
def test_incomplete_or_nonmatching_runs_are_not_valid_comparisons(tmp_path, change):
    jobs, status = fixture_pair(tmp_path)
    second = json.loads(json.dumps(status))
    folder = tmp_path / 'roi_opencv/models/baseline/jetson/cached_matmul_ort_cuda'
    if change == 'hash':
        path = folder / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['graph_hashes'] = {'prediction': 'different'}
        path.write_text(json.dumps(manifest))
    elif change == 'coverage':
        write_csv(folder / 'per_frame.csv', [dict(sequence='seq2', frame=1, valid=True)])
    elif change == 'failed':
        second['jobs'][jobs[0]['id']]['status'] = 'failed'
    else:
        (folder / 'manifest.json').unlink()
    row, = compare_outputs(tmp_path, jobs, status, second)
    assert not row['comparison_valid']
    assert row['reason']
    assert 'tracker_speedup' not in row
