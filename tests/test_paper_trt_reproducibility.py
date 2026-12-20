"""Only synthetic saved files and mocked processes; never run inference."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.paper import check_trt_reproducibility as repro


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def saved_run(folder, value=1.0, engine='engine'):
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps(dict(engine_hashes={'prediction': engine},
        checkpoint_id='ckpt', config_sha256='cfg', graph_hashes={'prediction.onnx': 'graph'},
        crop_method='legacy', provider='TensorRT', precision='fp16')))
    table(folder / 'per_frame.csv', [dict(sequence='seq', frame=i, valid=i > 0, cover=7,
        gt_x=0, gt_y=0, gt_w=10, gt_h=10, pred_x=0 if i == 0 else value,
        pred_y=0, pred_w=10, pred_h=10, iou=1 if i == 0 else .8) for i in range(3)])
    table(folder / 'summary.csv', [dict(ao=.8)])


def test_exact_and_divergent_repeats(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    saved_run(b)
    assert repro.compare_frames(a, b)['exact_predictions']
    rows = repro.read_csv(b / 'per_frame.csv')
    rows[1]['pred_x'] = 1.000001
    table(b / 'per_frame.csv', rows)
    result = repro.compare_frames(a, b)
    assert result['comparable'] and not result['exact_predictions']
    assert result['first_different_frame'] == '1'
    assert result['different_rows'] == 1


def test_different_engine_only_allowed_for_cross_engine_comparison(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    saved_run(b, engine='other')
    assert not repro.compare_frames(a, b)['comparable']
    assert repro.compare_frames(a, b, same_engine=False)['comparable']


@pytest.mark.parametrize('change', ['duplicate', 'gt', 'nan'])
def test_invalid_frames_are_rejected(tmp_path, change):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    saved_run(b)
    rows = repro.read_csv(b / 'per_frame.csv')
    if change == 'duplicate':
        rows.append(rows[-1])
    elif change == 'gt':
        rows[1]['gt_x'] = 100
    else:
        rows[1]['pred_x'] = 'nan'
    table(b / 'per_frame.csv', rows)
    assert not repro.compare_frames(a, b)['comparable']


def test_plan_uses_same_graphs_configs_and_reuses_two_engine_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(repro, 'ROOT', tmp_path)
    monkeypatch.setattr(repro, 'CASES', [('baseline', 'seq')])
    config = tmp_path / 'models/config/test.yaml'
    config.parent.mkdir(parents=True)
    config.write_text('config')
    a, b = tmp_path / 'A', tmp_path / 'B'
    for source in (a, b):
        export = source / 'models/baseline/exports/split'
        export.mkdir(parents=True)
        (export / 'prediction.onnx').write_text('graph')
        graphs = {'prediction.onnx': {'sha256': repro.digest(export / 'prediction.onnx'), 'bytes': 5}}
        (export / 'export.json').write_text(json.dumps(dict(graphs=graphs, checkpoint_sha256='ckpt')))
        engine = source / 'models/baseline/engines/split_fp16/prediction'
        engine.mkdir(parents=True)
        (engine / 'engine.plan').write_text(source.name)
        folder = source / 'models/baseline/jetson/split_trt_fp16'
        folder.mkdir(parents=True)
        (folder / 'manifest.json').write_text(json.dumps(dict(checkpoint_id='ckpt',
            graph_hashes=graphs, config_sha256=repro.digest(config),
            engine_hashes={'prediction': repro.digest(engine / 'engine.plan')})))
    (a / 'plan.json').write_text(json.dumps({'models': [{'model_id': 'baseline', 'config': '/old/test.yaml'}]}))
    args = SimpleNamespace(suite=a, compare_suite=b, variants=['split'], repeats=3,
        crop_method='legacy', output=tmp_path / 'results', dataset_root=tmp_path / 'dataset',
        threads=1, tensorrt_python_path=Path('/bindings'))
    planned = repro.plan(args)
    assert len(planned['jobs']) == 6
    assert [j['source'] for j in planned['jobs']] == ['A', 'B', 'A', 'B', 'A', 'B']
    commands = [j['command'] for j in planned['jobs']]
    assert len({c[c.index('--export') + 1] for c in commands}) == 1
    assert len({c[c.index('--engine-dir') + 1] for c in commands}) == 2
    assert not args.output.exists()
    assert all('check_tensorrt.py' not in str(c) for c in commands)
    engine_file = b / 'models/baseline/engines/split_fp16/prediction/engine.plan'
    engine_file.write_text('changed')
    with pytest.raises(ValueError, match='Engine hash mismatch'):
        repro.plan(args)
