"""Compare learned/equal/branch0/branch1 on aligned frames of one checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import write_csv, write_json


def table(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for mode in ('learned', 'equal', 'branch0', 'branch1'):
        p.add_argument('--' + mode, type=Path, required=True,
                       help='collect_tracking.py output directory for this fusion mode')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    runs = {mode: getattr(a, mode) for mode in ('learned', 'equal', 'branch0', 'branch1')}
    manifests = {mode: json.loads((folder / 'manifest.json').read_text())
                 for mode, folder in runs.items()}
    shared = ('checkpoint_id', 'config_sha256', 'dataset', 'split',
              'sr_threshold', 'difficulty_thresholds')
    for field in shared:
        if len({json.dumps(m[field], sort_keys=True) for m in manifests.values()}) != 1:
            raise ValueError('Fusion runs differ in ' + field)
    for mode, manifest in manifests.items():
        if manifest['fusion'] != mode:
            raise ValueError('Fusion mode mismatch: ' + mode)
    frames = {}
    for mode, folder in runs.items():
        frames[mode] = {(r['sequence'], int(r['frame'])): r for r in table(folder / 'per_frame.csv')
                        if r['valid'] == 'True'}
    keys = set(frames['learned'])
    if any(set(rows) != keys for rows in frames.values()):
        raise ValueError('Different valid frame sets across fusion modes')
    a.output.mkdir(parents=True)
    detail = []
    for sequence, index in sorted(keys):
        values = {mode: float(frames[mode][(sequence, index)]['iou']) for mode in runs}
        detail.append({'sequence': sequence, 'frame': index, **values,
            'learned_beats_both': values['learned'] > max(values['branch0'], values['branch1']),
            'learned_below_both': values['learned'] < min(values['branch0'], values['branch1'])})
    write_csv(a.output / 'per_frame_ablation.csv', detail)
    rows = []
    for mode in runs:
        values = np.array([r[mode] for r in detail])
        rows.append({'model_id': manifests[mode]['model_id'],
                     'checkpoint_id': manifests[mode]['checkpoint_id'],
                     'dataset': manifests[mode]['dataset'], 'split': manifests[mode]['split'],
                     'run_id': manifests[mode]['run_id'], 'fusion': mode,
                     'frames': len(values), 'ao': float(values.mean()),
                     'sr': float(np.mean(values >= manifests[mode]['sr_threshold'])),
                     'learned_beats_both_fraction': float(np.mean([r['learned_beats_both'] for r in detail]))
                     if mode == 'learned' else ''})
    write_csv(a.output / 'ablation_summary.csv', rows)
    write_json(a.output / 'manifest.json', {'runs': {k: str(v) for k, v in runs.items()},
        'joint_training_note': 'branch0/branch1 are branches of the jointly trained checkpoint',
        'strict_comparison': 'learned IoU > both branch IoUs on identical video/frame indices'})


if __name__ == '__main__':
    main()
