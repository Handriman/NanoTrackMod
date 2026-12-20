"""Compare classical and neural paper runs on exactly matching validation frames.

Accept individual runs, classical suites, or desktop run_suite directories.
Figures use saved predictions; no inference or tuning is performed.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import latency_stats, sha256, write_csv, write_json


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def discover(folders):
    result = []
    for folder in folders:
        if (folder / 'per_frame.csv').is_file():
            candidates = [folder]
        else:
            candidates = sorted(folder.glob('runs/*/per_frame.csv')) + sorted(folder.glob('models/*/tracking/per_frame.csv'))
            candidates = [p.parent for p in candidates]
        if not candidates:
            raise ValueError('No tracking runs in ' + str(folder))
        for candidate in candidates:
            # Classical suite failures can retain a manifest; never consume failed outputs.
            status_path = candidate.parent.parent / 'status.json'
            if candidate.parent.name == 'runs' and status_path.exists():
                status = json.loads(status_path.read_text())
                algorithm = json.loads((candidate / 'manifest.json').read_text()).get('algorithm')
                if algorithm in status and status[algorithm]['status'] != 'success':
                    raise ValueError('Unsuccessful run: ' + str(candidate))
            if candidate.resolve() not in result:
                result.append(candidate.resolve())
    return result


def load_runs(folders, videos=None):
    runs, reference, protocol = [], None, None
    for folder in discover(folders):
        manifest = json.loads((folder / 'manifest.json').read_text())
        if (manifest.get('dataset'), manifest.get('split')) != ('GOT-10k', 'val'):
            raise ValueError('Only GOT-10k validation runs are supported')
        settings = (manifest.get('sr_threshold'), manifest.get('warmup_frames', 0))
        if protocol is not None and protocol != settings:
            raise ValueError('SR threshold/warmup settings differ across runs')
        protocol = settings
        rows = read(folder / 'per_frame.csv')
        if videos:
            rows = [r for r in rows if r['sequence'] in videos]
            if {r['sequence'] for r in rows} != set(videos):
                raise ValueError('Requested sequences missing from ' + str(folder))
        indexed = {}
        for row in rows:
            key = row['sequence'], int(row['frame'])
            if key in indexed:
                raise ValueError('Duplicate frame: ' + str(key))
            indexed[key] = row
            if row['model_id'] != manifest['model_id']:
                raise ValueError('Frame model identity differs from manifest')
            if row['valid'] not in ('True', 'False'):
                raise ValueError('Invalid visibility mask: ' + str(key))
            values = [float(row[k]) for k in ('iou', 'gt_x', 'gt_y', 'gt_w', 'gt_h',
                                              'pred_x', 'pred_y', 'pred_w', 'pred_h')]
            if not np.isfinite(values).all() or not 0 <= values[0] <= 1:
                raise ValueError('Invalid frame metrics: ' + str(key))
        if not indexed:
            raise ValueError('Empty run: ' + str(folder))
        for seq in {k[0] for k in indexed}:
            frames = sorted(k[1] for k in indexed if k[0] == seq)
            if frames != list(range(len(frames))) or len(frames) < 2:
                raise ValueError('Incomplete frame coverage: ' + seq)
            if indexed[(seq, 0)]['valid'] != 'False':
                raise ValueError('Initialization must be excluded from quality')
        if reference is None:
            reference = indexed
        elif reference.keys() != indexed.keys():
            raise ValueError('Frame coverage differs; choose matching runs or explicit --videos')
        else:
            for key, row in indexed.items():
                base = reference[key]
                columns = ('gt_x', 'gt_y', 'gt_w', 'gt_h')
                if row['valid'] != base['valid'] or not np.allclose(
                        [float(row[c]) for c in columns], [float(base[c]) for c in columns], rtol=0, atol=1e-6):
                    raise ValueError('Ground truth/visibility differs: ' + str(key))
        valid = [r for r in rows if r['valid'] == 'True']
        if not valid:
            raise ValueError('No quality frames: ' + str(folder))
        latency = read(folder / 'latency.csv')
        latency_index = {(r['sequence'], int(r['frame'])): r for r in latency}
        if len(latency_index) != len(latency):
            raise ValueError('Duplicate latency frames')
        if not set(indexed).issubset(latency_index):
            raise ValueError('Missing latency frames: ' + str(folder))
        times = []
        for key in indexed:
            row = latency_index[key]
            expected = 'init' if key[1] == 0 else ('warmup' if key[1] <= settings[1] else 'track')
            if row['phase'] != expected:
                raise ValueError('Latency phase differs from warmup protocol')
            value = float(row['tracker_ms'])
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid latency')
            if expected == 'track':
                times.append(value)
        runs.append({'folder': folder, 'manifest': manifest, 'rows': indexed,
                     'valid': valid, 'times': times})
    if len({r['manifest']['model_id'] for r in runs}) != len(runs):
        raise ValueError('Choose one run per model_id')
    return runs


def summarize(runs, baseline, bootstrap=10000, seed=2026):
    ids = [r['manifest']['model_id'] for r in runs]
    if baseline not in ids:
        raise ValueError('Baseline model_id not found: ' + baseline)
    summary, sequence_rows = [], []
    seq_scores = {}
    for run in runs:
        m = run['manifest']
        model = m['model_id']
        ious = np.asarray([float(r['iou']) for r in run['valid']])
        eligible = m.get('benchmark_eligible', False)
        summary.append({'model_id': model, 'family': m.get('family', 'neural'),
            'device': m.get('device', ''),
            'opencv_threads': m.get('environment', {}).get('opencv_threads', ''),
            'quality_frames': len(ious),
            'ao': float(ious.mean()), 'sr50': float((ious >= .5).mean()),
            'sr75': float((ious >= .75).mean()),
            'sr': float((ious >= m['sr_threshold']).mean()), 'sr_threshold': m['sr_threshold'],
            'benchmark_eligible': eligible,
            **(latency_stats(run['times']) if eligible else {})})
        seq_scores[model] = {}
        for seq in sorted({r['sequence'] for r in run['valid']}):
            values = [float(r['iou']) for r in run['valid'] if r['sequence'] == seq]
            score = float(np.mean(values))
            seq_scores[model][seq] = score
            sequence_rows.append({'model_id': model, 'sequence': seq, 'frames': len(values), 'ao': score,
                'sr50': float(np.mean(np.asarray(values) >= .5)),
                'sr75': float(np.mean(np.asarray(values) >= .75))})
    rng = np.random.default_rng(seed)
    pairs, intervals = [], []
    for model in ids:
        if model == baseline:
            continue
        diffs = []
        for seq, ao in seq_scores[model].items():
            delta = ao - seq_scores[baseline][seq]
            diffs.append(delta)
            pairs.append({'model_id': model, 'baseline': baseline, 'sequence': seq, 'delta_ao': delta})
        samples = rng.choice(diffs, size=(bootstrap, len(diffs)), replace=True).mean(axis=1)
        low, high = np.quantile(samples, [.025, .975])
        intervals.append({'model_id': model, 'baseline': baseline, 'sequences': len(diffs),
            'mean_sequence_delta_ao': float(np.mean(diffs)), 'bootstrap_95_low': float(low),
            'bootstrap_95_high': float(high), 'resamples': bootstrap, 'seed': seed,
            'unit': 'paired sequence; equal sequence weighting'})
    return summary, sequence_rows, pairs, intervals


def figures(runs, summary, output, sequences, frames, dataset_root=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    palette = ['#1f77b4', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2',
               '#7f7f7f', '#bcbd22', '#17becf', '#d62728', '#000000']
    colors = {r['manifest']['model_id']: palette[i % len(palette)] for i, r in enumerate(runs)}

    def save(fig, stem):
        fig.tight_layout()
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(output / (stem + '.' + suffix), dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    curves = []
    for run in runs:
        model = run['manifest']['model_id']
        values = np.asarray([float(r['iou']) for r in run['valid']])
        thresholds = np.linspace(0, 1, 101)
        success = [(values >= t).mean() for t in thresholds]
        ax.plot(thresholds, success, label=model, color=colors[model])
        curves.extend({'model_id': model, 'threshold': float(t), 'success': float(s)} for t, s in zip(thresholds, success))
    ax.set(xlabel='IoU threshold', ylabel='Success rate', xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    save(fig, 'success_curves')
    write_csv(output / 'success_curves.csv', curves)
    fig, ax = plt.subplots(figsize=(max(7, len(summary) * .8), 4))
    positions = np.arange(len(summary))
    for shift, key, label in ((-.25, 'ao', 'AO'), (0, 'sr50', 'SR@0.5'), (.25, 'sr75', 'SR@0.75')):
        ax.bar(positions + shift, [r[key] for r in summary], .25, label=label)
    ax.set_xticks(positions, [r['model_id'] for r in summary], rotation=30, ha='right')
    ax.set(ylim=(0, 1), ylabel='Quality')
    ax.legend()
    save(fig, 'quality')
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in summary:
        if 'fps' in row:
            ax.scatter(row['fps'], row['ao'], color=colors[row['model_id']])
            ax.annotate(row['model_id'] + ' (' + row['device'] + ')', (row['fps'], row['ao']),
                        fontsize=8, xytext=(4, 4), textcoords='offset points')
    ax.set(xlabel='Tracker FPS (individual recorded runs)', ylabel='AO', xscale='log', ylim=(0, 1))
    ax.grid(alpha=.3)
    save(fig, 'quality_vs_speed')
    examples = []
    reference = runs[0]['rows']
    for seq in sequences:
        if not any(k[0] == seq for k in reference):
            raise ValueError('Example sequence absent: ' + seq)
        fig, ax = plt.subplots(figsize=(10, 3))
        for run in runs:
            model = run['manifest']['model_id']
            items = sorted((key[1], float(row['iou'])) for key, row in run['rows'].items()
                           if key[0] == seq and row['valid'] == 'True')
            ax.plot([r[0] for r in items], [r[1] for r in items], label=model, color=colors[model], linewidth=1)
        ax.set(xlabel='Frame (zero-based)', ylabel='IoU', ylim=(0, 1), title=seq)
        ax.legend(fontsize=7)
        save(fig, seq + '_iou')
        for frame in frames:
            key = seq, frame
            if key not in reference:
                continue
            row = reference[key]
            path = Path(row['image'])
            if dataset_root:
                seq_root = dataset_root / seq
                if (seq_root / 'img').is_dir():
                    seq_root /= 'img'
                path = seq_root / path.name
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            from matplotlib.patches import Rectangle
            for name, item, prefix, color in [('GT', row, 'gt', 'lime')] + [
                    (r['manifest']['model_id'], r['rows'][key], 'pred', colors[r['manifest']['model_id']]) for r in runs]:
                x, y, w, h = [float(item[prefix + '_' + c]) for c in ('x', 'y', 'w', 'h')]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.7,
                                       linestyle='--' if name == 'GT' else '-', label=name))
            ax.set_title(seq + ' / frame ' + str(frame))
            ax.axis('off')
            ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
            stem = seq + '_frame_%06d' % frame
            save(fig, stem)
            examples.append({'sequence': seq, 'frame': frame, 'image': str(path), 'figure': stem})
    write_csv(output / 'examples.csv', examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='+')
    p.add_argument('--baseline', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--videos', nargs='+', help='Explicit identical subset from every source')
    p.add_argument('--example-sequences', nargs='*', default=[])
    p.add_argument('--example-frames', type=int, nargs='+', default=[1, 20, 50])
    p.add_argument('--dataset-root', type=Path, help='Relocate example images; raw validation folder')
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.bootstrap < 1 or min(a.example_frames) < 0:
        p.error('Require bootstrap >= 1 and nonnegative example frame indices')
    runs = load_runs(a.runs, a.videos)
    summary, seqs, pairs, intervals = summarize(runs, a.baseline, a.bootstrap, a.seed)
    a.output.mkdir(parents=True)
    for name, rows in (('summary.csv', summary), ('per_sequence.csv', seqs),
                       ('comparisons.csv', pairs), ('bootstrap.csv', intervals)):
        write_csv(a.output / name, rows)
    write_json(a.output / 'sources.json', [{'directory': str(r['folder']), 'manifest': r['manifest'],
        'input_sha256': {name: sha256(r['folder'] / name) for name in ('manifest.json', 'per_frame.csv', 'latency.csv')}
        } for r in runs])
    figures(runs, summary, a.output, a.example_sequences, a.example_frames, a.dataset_root)
    report = ['# Классические трекеры OpenCV и NanoTrack: GOT-10k val', '',
        'Сравнение выполнено по одинаковым кадрам, GT и маскам видимости. Первый кадр исключён. '
        'AO — среднее IoU по видимым кадрам; SR использует IoU >= порога, как в collect_tracking.py. '
        'Таблица ниже использует пороги 0.5 и 0.75.', '',
        '| Трекер | Семейство | Устройство | AO | SR@0.5 | SR@0.75 | FPS |', '|---|---|---|---:|---:|---:|---:|']
    for row in summary:
        report.append('| {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {} |'.format(
            row['model_id'], row['family'], row['device'], row['ao'], row['sr50'], row['sr75'],
            '{:.1f}'.format(row['fps']) if 'fps' in row else '—'))
    report += ['', 'FPS измеряет обновление трекера после декодирования изображения; инициализация '
        'и warmup исключены. Значения взяты из отдельных прогонов. Сопоставимость скорости требует '
        'одинаковых оборудования, потоков, нагрузки и условий питания; CPU OpenCV и GPU NanoTrack '
        'обозначают разные режимы исполнения. Диагностические прогоны не дают FPS.', '',
        'bootstrap.csv: парная разность AO относительно ' + a.baseline +
        ', равный вес последовательностей, 95% percentile bootstrap. '
        'Это сравнение алгоритмов на валидации, а не контролируемая абляция обучения и не тестовая оценка.', '',
        'Примеры кадров выбраны явными аргументами; они иллюстрируют поведение и не заменяют общую оценку. '
        'Полные параметры и происхождение источников сохранены в sources.json.', '',
        '![Качество](quality.png)', '![Кривые успеха](success_curves.png)',
        '![Качество и скорость](quality_vs_speed.png)']
    report += ['', 'Выборка: {} последовательностей, {} валидных кадров на алгоритм.'.format(
        len({key[0] for key in runs[0]['rows']}), len(runs[0]['valid']))]
    for seq in a.example_sequences:
        report += ['', '![IoU по кадрам](' + seq + '_iou.png)']
        for frame in a.example_frames:
            filename = seq + '_frame_%06d.png' % frame
            if (a.output / filename).exists():
                report += ['', '![{} / кадр {}]({})'.format(seq, frame, filename)]
    (a.output / 'report_ru.md').write_text('\n'.join(report) + '\n')


if __name__ == '__main__':
    main()
