"""Repeat tracking with existing, hash-verified FP16 engines in fresh processes.

No exports or engine builds. Default is planning only; --execute starts tracking.
Optional --compare-suite tests two independently built engines in the SAME
current software pipeline. Saved tracking CSVs establish output repeatability,
not layer-level numerical equivalence or universal determinism.
"""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

try:
    from .run_suite import ROOT, digest, save
except ImportError:
    from run_suite import ROOT, digest, save


CASES = [('baseline', 'GOT-10k_Val_000062'),
         ('multiban2', 'GOT-10k_Val_000175'),
         ('original_v3', 'GOT-10k_Val_000021')]


def load(path):
    return json.loads(path.read_text())


def plan(args):
    models = {m['model_id']: m for m in load(args.suite / 'plan.json')['models']}
    jobs, artifacts = [], []
    sources = [('A', args.suite)]
    if args.compare_suite:
        sources.append(('B', args.compare_suite))
    for model, sequence in CASES:
        config = ROOT / 'models/config' / Path(models[model]['config']).name
        for variant in args.variants:
            export = args.suite / 'models' / model / 'exports' / variant
            metadata = load(export / 'export.json')
            graph_hashes = {name: digest(export / name) for name in metadata['graphs']}
            if any(graph_hashes[name] != item['sha256'] for name, item in metadata['graphs'].items()):
                raise ValueError('ONNX hash mismatch: ' + str(export))
            engines = {}
            for label, suite in sources:
                folder = suite / 'models' / model
                manifest = load(folder / 'jetson' / (variant + '_trt_fp16') / 'manifest.json')
                if (manifest['checkpoint_id'] != metadata['checkpoint_sha256'] or
                        manifest['config_sha256'] != digest(config) or
                        manifest['graph_hashes'] != metadata['graphs']):
                    raise ValueError('Checkpoint/config/graphs differ: ' + str(folder))
                engine = folder / 'engines' / (variant + '_fp16')
                actual = {name: digest(engine / name / 'engine.plan') for name in graph_hashes_to_stems(graph_hashes)}
                if actual != manifest['engine_hashes']:
                    raise ValueError('Engine hash mismatch: ' + str(engine))
                engines[label] = engine
                artifacts.append(dict(model_id=model, sequence=sequence, variant=variant,
                    source=label, suite=str(suite), config=str(config),
                    config_sha256=digest(config), checkpoint_id=metadata['checkpoint_sha256'],
                    graph_hashes=graph_hashes, engine_hashes=actual))
            for repeat in range(1, args.repeats + 1):
                for label, _ in sources:
                    key = '/'.join((model, variant, label, 'repeat_%02d' % repeat))
                    output = args.output / key
                    command = [sys.executable, str(ROOT / 'tools/paper/benchmark_onnx.py'),
                        '--export', str(export), '--engine-dir', str(engines[label]),
                        '--config', str(config), '--dataset-root', str(args.dataset_root),
                        '--model-id', model, '--run-id', 'trt_repro_' + key.replace('/', '_'),
                        '--output', str(output), '--backend', 'trt', '--target', 'cuda',
                        '--threads', str(args.threads), '--crop-method', args.crop_method,
                        '--warmup-frames', '10', '--videos', sequence]
                    if args.tensorrt_python_path:
                        command += ['--tensorrt-python-path', str(args.tensorrt_python_path)]
                    jobs.append(dict(id=key, model_id=model, sequence=sequence, variant=variant,
                                     source=label, repeat=repeat, output=str(output), command=command))
    return dict(jobs=jobs, artifacts=artifacts, crop_method=args.crop_method,
                dataset_root=str(args.dataset_root), repeats=args.repeats)


def graph_hashes_to_stems(graph_hashes):
    return [Path(name).stem for name in graph_hashes]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compare_frames(reference, candidate, same_engine=True):
    m0, m1 = load(reference / 'manifest.json'), load(candidate / 'manifest.json')
    shared = ['checkpoint_id', 'config_sha256', 'graph_hashes', 'backend', 'target',
              'precision', 'provider', 'threads', 'warmup_frames', 'crop_method', 'variant']
    if same_engine:
        shared.append('engine_hashes')
    differences = [key for key in shared if m0.get(key) != m1.get(key)]
    if differences:
        return dict(comparable=False, reason='Manifest mismatch: ' + ', '.join(differences))
    a, b = read_csv(reference / 'per_frame.csv'), read_csv(candidate / 'per_frame.csv')
    identity = ('sequence', 'frame', 'valid', 'cover', 'gt_x', 'gt_y', 'gt_w', 'gt_h')
    keys_a = [(r['sequence'], r['frame']) for r in a]
    keys_b = [(r['sequence'], r['frame']) for r in b]
    if (not a or len(set(keys_a)) != len(a) or len(set(keys_b)) != len(b) or
            [[r[k] for k in identity] for r in a] != [[r[k] for k in identity] for r in b]):
        return dict(comparable=False, reason='Empty, duplicated or nonmatching frame/GT coverage')
    first, changed, maximum = '', 0, 0.0
    for x, y in zip(a, b):
        values_a = [float(x[k]) for k in ('pred_x', 'pred_y', 'pred_w', 'pred_h', 'iou')]
        values_b = [float(y[k]) for k in ('pred_x', 'pred_y', 'pred_w', 'pred_h', 'iou')]
        if not all(math.isfinite(v) for v in values_a + values_b):
            return dict(comparable=False, reason='Nonfinite predictions')
        differences = [abs(v - w) for v, w in zip(values_a, values_b)]
        if any(differences):
            changed += 1
            if first == '':
                first = x['frame']
        maximum = max(maximum, *differences[:4])
    sa, sb = read_csv(reference / 'summary.csv'), read_csv(candidate / 'summary.csv')
    if len(sa) != 1 or len(sb) != 1:
        return dict(comparable=False, reason='Expected one summary row')
    return dict(comparable=True, reason='', frames=len(a), different_rows=changed,
                exact_predictions=changed == 0, first_different_frame=first,
                max_bbox_abs=maximum, reference_ao=float(sa[0]['ao']),
                candidate_ao=float(sb[0]['ao']), delta_ao=float(sb[0]['ao']) - float(sa[0]['ao']))


def summarize(output, snapshot, status):
    comparisons = []
    for (model, variant), group in itertools.groupby(snapshot['jobs'], key=lambda j: (j['model_id'], j['variant'])):
        group = list(group)
        first = {source: next(j for j in group if j['source'] == source)
                 for source in {j['source'] for j in group}}
        pairs = [(first[j['source']], j, 'same_engine') for j in group if j['repeat'] > 1]
        if 'B' in first:
            pairs.append((first['A'], first['B'], 'cross_engine'))
        for a, b, kind in pairs:
            row = dict(model_id=model, variant=variant, comparison=kind,
                       reference_job=a['id'], candidate_job=b['id'])
            if any(status['jobs'].get(j['id'], {}).get('status') != 'success' for j in (a, b)):
                row.update(comparable=False, reason='Both jobs must succeed')
            else:
                # Reconstruct folders relative to the copied output, not the
                # original device's absolute paths in the plan.
                try:
                    row.update(compare_frames(output / a['id'], output / b['id'], same_engine=kind == 'same_engine'))
                except (OSError, ValueError, KeyError) as error:
                    row.update(comparable=False, reason='Missing/invalid result: ' + str(error))
            comparisons.append(row)
    fields = list(dict.fromkeys(k for row in comparisons for k in row))
    with (output / 'comparisons.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    return comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, default=ROOT / 'article_results/jetson_crop_full_01/legacy')
    p.add_argument('--compare-suite', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, default=ROOT / 'my_got10k/val')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--variants', nargs='+', choices=['split', 'cached_matmul'], default=['split', 'cached_matmul'])
    p.add_argument('--crop-method', choices=['legacy', 'roi_opencv'], default='legacy')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--tensorrt-python-path', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--analyze-only', action='store_true', help='Recompute comparisons from saved outputs only')
    a = p.parse_args()
    for name in ('suite', 'compare_suite', 'output', 'dataset_root', 'tensorrt_python_path'):
        if getattr(a, name):
            setattr(a, name, getattr(a, name).resolve())
    if a.analyze_only:
        if a.execute:
            p.error('--analyze-only cannot be combined with --execute')
        summarize(a.output, load(a.output / 'plan.json'), load(a.output / 'status.json'))
        return
    if a.repeats < 2 or a.threads < 1 or a.output.exists():
        p.error('repeats >= 2, threads >= 1 and a new output directory are required')
    if len(set(a.variants)) != len(a.variants):
        p.error('Duplicate variants')
    snapshot = plan(a)
    print('{} jobs; existing engines only; crop={}'.format(len(snapshot['jobs']), a.crop_method))
    if not a.execute:
        print('Plan only. Add --execute to run. No outputs created.')
        return
    a.output.mkdir(parents=True)
    (a.output / 'logs').mkdir()
    save(a.output / 'plan.json', snapshot)
    status = {'jobs': {}, 'interrupted': False}
    save(a.output / 'status.json', status)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
               NANOTRACK_PAPER_THREADS=str(a.threads), PYTHONHASHSEED='2026')
    interrupted = False
    try:
        for job in snapshot['jobs']:
            key = job['id']
            Path(job['output']).parent.mkdir(parents=True, exist_ok=True)
            log = a.output / 'logs' / (key.replace('/', '__') + '.log')
            status['jobs'][key] = dict(status='running', log=str(log))
            save(a.output / 'status.json', status)
            print('RUN ' + key, flush=True)
            try:
                with log.open('w') as stream:
                    result = subprocess.run(job['command'], cwd=ROOT, env=env, stdout=stream,
                                            stderr=subprocess.STDOUT, check=False)
                status['jobs'][key].update(status='success' if result.returncode == 0 else 'failed',
                                          returncode=result.returncode)
                if result.returncode in (130, -2):
                    raise KeyboardInterrupt
            except OSError as error:
                status['jobs'][key].update(status='failed', error=str(error))
            save(a.output / 'status.json', status)
    except KeyboardInterrupt:
        interrupted = True
        status['interrupted'] = True
        for record in status['jobs'].values():
            if record['status'] == 'running':
                record['status'] = 'interrupted'
    finally:
        save(a.output / 'status.json', status)
    rows = summarize(a.output, snapshot, status)
    print('Saved ' + str(a.output / 'comparisons.csv'))
    failed = any(r['status'] != 'success' for r in status['jobs'].values())
    raise SystemExit(130 if interrupted else (1 if failed or not all(r['comparable'] for r in rows) else 0))


if __name__ == '__main__':
    main()
