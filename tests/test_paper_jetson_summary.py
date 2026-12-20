"""Aggregate saved CSV fixtures without inference, export or GPU initialization."""
import csv
import json

import pytest

from tools.paper.summarize_jetson import collect_tables


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def make_run(root, variant, status):
    folder = root / 'models/baseline/jetson' / (variant + '_ort_cuda')
    folder.mkdir(parents=True)
    manifest = dict(model_id='baseline', checkpoint_id='hash', dataset='GOT-10k',
                    split='val', run_id=variant, variant=variant, backend='ort', target='cuda')
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    for name, row in [('summary', {'fps': 20}), ('per_sequence', {'sequence': 'seq1'}),
                      ('per_frame', {'sequence': 'seq1', 'frame': 1}),
                      ('latency', {'sequence': 'seq1', 'frame': 1, 'tracker_ms': 50})]:
        with (folder / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    return ('baseline/jetson/' + variant + '/ort_cuda',
            {'status': status, 'returncode': -9 if status == 'failed' else 0})


def test_relocated_suite_preserves_failed_status_and_backend_identity(tmp_path):
    suite = tmp_path / 'copied_suite'
    jobs = dict([make_run(suite, 'split', 'failed'),
                 make_run(suite, 'cached_matmul', 'success')])
    jobs['baseline/jetson/merged/ort_cuda'] = {'status': 'blocked', 'reason': 'export failed'}
    (suite / 'status.json').write_text(json.dumps({'jobs': jobs}))
    output = tmp_path / 'tables'
    collect_tables(suite, output)
    rows = read(output / 'summary.csv')
    assert len(rows) == 2
    assert {r['variant']: r['suite_job_status'] for r in rows} == {
        'split': 'failed', 'cached_matmul': 'success'}
    assert all(r['backend'] == 'ort' and r['ort_profiling'] == 'True' for r in rows)
    assert len(read(output / 'per_frame.csv')) == 2
    statuses = read(output / 'run_status.csv')
    assert len(statuses) == 3
    assert statuses[-1]['summary_csv_present'] == 'False'
    assert json.loads((output / 'sources.json').read_text())['runs'][0]['manifest_sha256']
    assert jobs['baseline/jetson/split/ort_cuda']['status'] == 'failed'
    with pytest.raises(FileExistsError):
        collect_tables(suite, output)
