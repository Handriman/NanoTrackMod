"""Extract only recorded training history from epoch CSV and TensorBoard events."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import sha256, write_csv, write_json


def read_epoch_metrics(paths):
    result = []
    for path in paths:
        with open(path, newline='') as stream:
            for row in csv.DictReader(stream):
                row['source'] = str(path)
                result.append(row)
    # Resumed training may copy earlier epochs. Keep the last supplied record,
    # and retain the overwritten records separately in raw_epoch_records.csv.
    unique = {}
    for row in result:
        unique[int(row['epoch'])] = row
    return result, [unique[k] for k in sorted(unique)]


def read_events(paths):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    raw = []
    for path in paths:
        accumulator = EventAccumulator(str(path), size_guidance={'scalars': 0, 'tensors': 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get('scalars', []):
            for event in accumulator.Scalars(tag):
                raw.append({'tag': tag, 'step': event.step, 'value': event.value,
                            'wall_time': event.wall_time, 'source': str(path)})
        for tag in accumulator.Tags().get('tensors', []):
            from tensorboard.util import tensor_util
            for event in accumulator.Tensors(tag):
                arr = tensor_util.make_ndarray(event.tensor_proto)
                if arr.size == 1 and np.issubdtype(arr.dtype, np.number):
                    raw.append({'tag': tag, 'step': event.step, 'value': float(arr.reshape(-1)[0]),
                                'wall_time': event.wall_time, 'source': str(path)})
    dedup = {}
    for row in sorted(raw, key=lambda r: (r['wall_time'], r['source'])):
        dedup[(row['tag'], row['step'])] = row
    return raw, sorted(dedup.values(), key=lambda r: (r['tag'], r['step']))


def plot_epoch(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    numeric = defaultdict(list)
    for row in rows:
        for key in ('total_loss', 'cls_loss', 'loc_loss', 'lr'):
            if row.get(key) not in (None, ''):
                numeric[key].append((int(row['epoch']), float(row[key])))
    if not numeric:
        return []
    files = []
    for name, keys in (('loss', ('total_loss', 'cls_loss', 'loc_loss')),
                       ('learning_rate', ('lr',))):
        fig, ax = plt.subplots(figsize=(8, 4))
        plotted = False
        for key in keys:
            if key in numeric:
                points = sorted(numeric[key])
                ax.plot([p[0] for p in points], [p[1] for p in points], label=key)
                plotted = True
        if plotted:
            ax.set(xlabel='Completed epoch', ylabel=name)
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            path = output / (name + '.png')
            fig.savefig(path, dpi=170)
            files.append(str(path))
        plt.close(fig)
    return files


def plot_validation(rows, output):
    if not rows:
        return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    points = sorted((int(r['epoch']), float(r['ao']), float(r['sr'])) for r in rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([r[0] for r in points], [r[1] for r in points], label='AO')
    ax.plot([r[0] for r in points], [r[2] for r in points], label='SR')
    ax.set(xlabel='Completed epoch', ylabel='GOT-10k validation metric', ylim=(0, 1))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output / 'validation_by_epoch.png'
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return [str(path)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', required=True)
    p.add_argument('--checkpoint-id', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--epoch-csv', type=Path, nargs='*', default=[])
    p.add_argument('--event', type=Path, nargs='*', default=[])
    p.add_argument('--validation-csv', type=Path,
                   help='Optional epoch,ao,sr CSV; never inferred from training loss')
    p.add_argument('--validation-sr-threshold', type=float,
                   help='Required when --validation-csv is supplied')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.epoch_csv and not a.event:
        p.error('Provide epoch CSV and/or TensorBoard events')
    if a.validation_csv and a.validation_sr_threshold is None:
        p.error('--validation-sr-threshold required with --validation-csv')
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    ids = {'model_id': a.model_id, 'checkpoint_id': a.checkpoint_id, 'run_id': a.run_id}
    sources = [str(path) for path in a.epoch_csv + a.event]
    raw_epoch, epochs = read_epoch_metrics(a.epoch_csv)
    raw_events, events = read_events(a.event)
    for name, rows in (('raw_epoch_records.csv', raw_epoch), ('epoch_metrics.csv', epochs),
                       ('raw_scalar_events.csv', raw_events), ('scalar_events.csv', events)):
        write_csv(a.output / name, [dict(ids, **row) for row in rows])
    validation = []
    if a.validation_csv:
        with open(a.validation_csv, newline='') as stream:
            validation = list(csv.DictReader(stream))
        for row in validation:
            if not all(k in row for k in ('epoch', 'ao', 'sr')):
                raise ValueError('Validation CSV requires epoch,ao,sr')
            row['sr_threshold'] = a.validation_sr_threshold
        write_csv(a.output / 'validation_by_epoch.csv', [dict(ids, **row) for row in validation])
        sources.append(str(a.validation_csv))
    figures = plot_epoch(epochs, a.output) + plot_validation(validation, a.output)
    write_json(a.output / 'manifest.json', {'ids': ids, 'sources': [
        {'path': name, 'sha256': sha256(name)} for name in sources],
        'epoch_records': len(epochs), 'scalar_records': len(events), 'figures': figures,
        'validation_sr_threshold': a.validation_sr_threshold,
        'deduplication': 'last supplied epoch CSV row; latest wall time for repeated event tag/step',
        'missing_history': 'left absent; never reconstructed from checkpoint weights'})


if __name__ == '__main__':
    main()
