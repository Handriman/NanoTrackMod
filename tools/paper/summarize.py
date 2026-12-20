"""Combine paper runs, difficulty groups, paired sequence differences/bootstrap."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from common import sha256, write_csv, write_json


def read(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path, help='Directories made by collect_tracking.py')
    p.add_argument('--baseline', required=True, help='Baseline model_id')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--occlusion-annotations', type=Path,
                   help='Independent CSV: sequence,frame,occlusion (none/partial/full)')
    p.add_argument('--complexity', type=Path, nargs='*', default=[],
                   help='Output folders from complexity.py')
    p.add_argument('--jetson', type=Path, nargs='*', default=[],
                   help='Output folders from benchmark_onnx.py')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    summaries, seq_rows, frame_rows, latency_rows, loss_rows, manifests = [], [], [], [], [], []
    for folder in a.runs:
        manifest = json.loads((folder / 'manifest.json').read_text())
        manifests.append(manifest)
        summaries.extend(read(folder / 'summary.csv'))
        seq_rows.extend(read(folder / 'per_sequence.csv'))
        frame_rows.extend(read(folder / 'per_frame.csv'))
        latency_rows.extend(read(folder / 'latency.csv'))
        if (folder / 'loss_episodes.csv').exists() and (folder / 'loss_episodes.csv').stat().st_size:
            loss_rows.extend(read(folder / 'loss_episodes.csv'))
    occlusion_rows = []
    if a.occlusion_annotations:
        labels = read(a.occlusion_annotations)
        annotation = {}
        for row in labels:
            if not all(k in row for k in ('sequence', 'frame', 'occlusion')):
                raise ValueError('Occlusion CSV needs sequence,frame,occlusion')
            if row['occlusion'] not in ('none', 'partial', 'full'):
                raise ValueError('Occlusion labels must be none, partial or full')
            key = row['sequence'], int(row['frame'])
            if key in annotation:
                raise ValueError('Duplicate occlusion annotation: {}'.format(key))
            annotation[key] = row['occlusion']
        for row in frame_rows:
            row['occlusion'] = annotation.get((row['sequence'], int(row['frame'])), '')
        if not any(row['occlusion'] for row in frame_rows):
            raise ValueError('No occlusion annotations matched tracked frames')
        for model in sorted({r['model_id'] for r in frame_rows}):
            for value in ('none', 'partial', 'full'):
                subset = [r for r in frame_rows if r['model_id'] == model and
                          r['valid'] == 'True' and r['occlusion'] == value]
                if not subset:
                    continue
                threshold = float(next(s['sr_threshold'] for s in summaries if s['model_id'] == model))
                occlusion_rows.append({'model_id': model, 'dataset': subset[0]['dataset'],
                    'split': subset[0]['split'], 'run_id': subset[0]['run_id'],
                    'occlusion': value, 'frames': len(subset),
                    'ao': float(np.mean([float(r['iou']) for r in subset])),
                    'sr': float(np.mean([float(r['iou']) >= threshold for r in subset]))})
    if len({r['model_id'] for r in summaries}) != len(summaries):
        raise ValueError('Choose one run per model_id to avoid ambiguous paired comparisons')
    for key in ('dataset', 'split', 'sr_threshold', 'difficulty_thresholds',
                'lost_iou_threshold', 'lost_min_frames'):
        if len({json.dumps(m[key], sort_keys=True) for m in manifests}) != 1:
            raise ValueError('Inconsistent {} across runs'.format(key))
    for key, default in (('crop_method', 'legacy'), ('warmup_frames', 0)):
        if len({m.get(key, default) for m in manifests}) != 1:
            raise ValueError('Inconsistent {} across runs'.format(key))
    baseline_rows = {r['sequence']: r for r in seq_rows if r['model_id'] == a.baseline}
    if not baseline_rows:
        raise ValueError('Baseline model_id not found')
    groups_by_model = {m['model_id']: m['comparison_group'] for m in manifests}
    if groups_by_model[a.baseline] != 'controlled':
        raise ValueError('Bootstrap baseline must belong to controlled comparison group')
    comparisons = []
    for row in seq_rows:
        base = baseline_rows.get(row['sequence'])
        if base and row['model_id'] != a.baseline and groups_by_model[row['model_id']] == 'controlled':
            comparisons.append({'model_id': row['model_id'], 'checkpoint_id': row['checkpoint_id'],
                'dataset': row['dataset'], 'split': row['split'], 'run_id': row['run_id'],
                'sequence': row['sequence'], 'delta_ao': float(row['ao']) - float(base['ao']),
                'delta_sr': float(row['sr']) - float(base['sr'])})
    groups = []
    for model in sorted({r['model_id'] for r in frame_rows}):
        rows = [r for r in frame_rows if r['model_id'] == model and r['valid'] == 'True']
        for dimension in ('size_group', 'motion_group', 'scale_group'):
            for value in sorted({r[dimension] for r in rows}):
                subset = [r for r in rows if r[dimension] == value]
                threshold = float(next(s['sr_threshold'] for s in summaries if s['model_id'] == model))
                groups.append({'model_id': model, 'dataset': subset[0]['dataset'],
                    'split': subset[0]['split'], 'run_id': subset[0]['run_id'],
                    'dimension': dimension, 'category': value, 'frames': len(subset),
                    'ao': float(np.mean([float(r['iou']) for r in subset])),
                    'sr': float(np.mean([float(r['iou']) >= threshold for r in subset]))})
    rng = np.random.default_rng(a.seed)
    bootstrap = []
    for model in sorted({r['model_id'] for r in comparisons}):
        diffs = np.asarray([r['delta_ao'] for r in comparisons if r['model_id'] == model])
        if a.bootstrap:
            samples = rng.choice(diffs, size=(a.bootstrap, len(diffs)), replace=True).mean(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975])
        else:
            low = high = float('nan')
        bootstrap.append({'model_id': model, 'baseline': a.baseline,
            'sequences': len(diffs), 'mean_sequence_delta_ao': float(diffs.mean()),
            'bootstrap_95_low': float(low), 'bootstrap_95_high': float(high),
            'resamples': a.bootstrap, 'seed': a.seed,
            'unit': 'sequence; equal sequence weighting'})
    top = []
    for model in sorted({r['model_id'] for r in comparisons}):
        items = sorted([r for r in comparisons if r['model_id'] == model], key=lambda r: r['delta_ao'])
        top.extend([dict(r, rank='worst') for r in items[:5]])
        top.extend([dict(r, rank='best') for r in items[-5:]])
    for filename, rows in (('summary.csv', summaries), ('per_sequence.csv', seq_rows),
        ('per_frame.csv', frame_rows), ('latency.csv', latency_rows),
        ('loss_episodes.csv', loss_rows),
        ('comparisons.csv', comparisons), ('difficulty.csv', groups),
        ('bootstrap.csv', bootstrap), ('extreme_sequences.csv', top),
        ('occlusion.csv', occlusion_rows)):
        write_csv(a.output / filename, rows)
    if a.complexity:
        write_csv(a.output / 'complexity.csv', [row for folder in a.complexity
            for row in read(folder / 'complexity.csv')])
    if a.jetson:
        write_csv(a.output / 'jetson_summary.csv', [row for folder in a.jetson
            for row in read(folder / 'summary.csv')])
    write_json(a.output / 'sources.json', [{'model_id': m['model_id'],
        'checkpoint_id': m['checkpoint_id'], 'run_id': m['run_id'],
        'config_sha256': m['config_sha256'], 'fusion': m['fusion'],
        'crop_method': m.get('crop_method', 'legacy'), 'warmup_frames': m.get('warmup_frames', 0),
        'git_commit': m['environment']['git_commit']} for m in manifests])
    model_rows = []
    for m in manifests:
        config = yaml.safe_load(m['config'])
        training = config.get('TRAIN', {})
        got = config.get('DATASET', {}).get('GOT', {})
        model_rows.append({'model_id': m['model_id'], 'checkpoint_id': m['checkpoint_id'],
            'dataset': m['dataset'], 'split': m['split'], 'run_id': m['run_id'],
            'crop_method': m.get('crop_method', 'legacy'), 'warmup_frames': m.get('warmup_frames', 0),
            'checkpoint_path': m['checkpoint_path'], 'checkpoint_bytes': m['checkpoint_bytes'],
            'config_path': m['config_path'], 'config_sha256': m['config_sha256'],
            'architecture': config.get('META_ARC'), 'backbone': config.get('BACKBONE', {}).get('TYPE'),
            'head': config.get('BAN', {}).get('TYPE'), 'training_dataset': config.get('DATASET', {}).get('NAMES'),
            'epochs': training.get('EPOCH'), 'selected_epoch': m['checkpoint_metadata'].get('epoch'),
            'batch_size': training.get('BATCH_SIZE'), 'base_lr': training.get('BASE_LR'),
            'optimizer': 'SGD' if m['comparison_group'] == 'controlled' else '',
            'seed': m['checkpoint_metadata'].get('seed'), 'frame_range': got.get('FRAME_RANGE'),
            'comparison_group': m['comparison_group'], 'selection_rule': m['selection_rule'],
            'track_penalty_k': config.get('TRACK', {}).get('PENALTY_K'),
            'track_window_influence': config.get('TRACK', {}).get('WINDOW_INFLUENCE'),
            'track_lr': config.get('TRACK', {}).get('LR'), 'fusion': m['fusion'],
            'torch': m['environment']['torch'], 'opencv': m['environment']['opencv'],
            'git_commit': m['environment']['git_commit'].get('stdout', '').strip(),
            'git_dirty': bool(m['environment']['git_status'].get('stdout', '').strip())})
    write_csv(a.output / 'models_manifest.csv', model_rows)
    if a.occlusion_annotations:
        write_json(a.output / 'occlusion_source.json', {
            'path': str(a.occlusion_annotations),
            'sha256': sha256(a.occlusion_annotations),
            'note': 'Independent supplied labels; unlabelled frames excluded from this breakdown'})


if __name__ == '__main__':
    main()
