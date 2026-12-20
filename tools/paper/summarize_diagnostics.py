"""Summarize selected architecture diagnostics without changing tracker timing."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import write_csv, write_json


def flatten(value, prefix, result):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(item, prefix + '/' + key if prefix else key, result)
    elif isinstance(value, (list, tuple)):
        try:
            array = np.asarray(value)
        except ValueError:
            array = np.asarray([], dtype=object)
        if array.dtype.kind in 'fiu' and array.size:
            result[prefix] = array.astype(float).reshape(-1)
        else:
            for index, item in enumerate(value):
                flatten(item, prefix + '/{}'.format(index), result)
    elif isinstance(value, (int, float)):
        result[prefix] = np.asarray([float(value)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path,
                   help='Folders from collect_tracking.py with diagnostics.csv')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    frame_stats = []
    pools = defaultdict(list)
    for folder in a.runs:
        with open(folder / 'diagnostics.csv', newline='') as stream:
            source = list(csv.DictReader(stream))
        for row in source:
            if not row.get('diagnostics'):
                continue
            document = json.loads(Path(row['diagnostics']).read_text())
            metrics = {}
            for section in ('head', 'model', 'et', 'asym', 'fusion_neck',
                            'architecture', 'expert_attention'):
                flatten(document.get(section, {}), section, metrics)
            for metric, values in metrics.items():
                finite = values[np.isfinite(values)]
                if not len(finite):
                    continue
                key = row['model_id'], metric
                pools[key].append(finite)
                frame_stats.append({'model_id': row['model_id'],
                    'checkpoint_id': row['checkpoint_id'], 'dataset': row['dataset'],
                    'split': row['split'], 'run_id': row['run_id'],
                    'sequence': row['sequence'], 'frame': row['frame'],
                    'metric': metric, 'values': len(finite),
                    'mean': float(finite.mean()), 'std': float(finite.std()),
                    'minimum': float(finite.min()), 'maximum': float(finite.max())})
    distributions = []
    for (model, metric), chunks in sorted(pools.items()):
        values = np.concatenate(chunks)
        distributions.append({'model_id': model, 'metric': metric, 'frames': len(chunks),
            'values': len(values), 'mean': float(values.mean()), 'std': float(values.std()),
            'min': float(values.min()), 'p05': float(np.percentile(values, 5)),
            'median': float(np.median(values)), 'p95': float(np.percentile(values, 95)),
            'max': float(values.max())})
    write_csv(a.output / 'per_frame_diagnostics.csv', frame_stats)
    write_csv(a.output / 'distributions.csv', distributions)
    write_json(a.output / 'manifest.json', {'runs': [str(x) for x in a.runs],
        'source': 'selected diagnostic frames, not all validation frames',
        'metrics': len(distributions), 'captured_frames': len({
            (r['model_id'], r['sequence'], r['frame']) for r in frame_stats})})


if __name__ == '__main__':
    main()
