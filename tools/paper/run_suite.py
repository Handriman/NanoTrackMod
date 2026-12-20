"""Plan or execute the paper experiment matrix, sequentially and per model.

Planning is the default. Only --execute launches experiment subprocesses.
Registry paths are relative to the repository; outputs are never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STAGES = ['tracking', 'diagnostics', 'timing', 'export', 'complexity',
          'ablation', 'history', 'trajectory', 'figures', 'jetson']


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def registry(path, only):
    raw = json.loads(path.read_text(encoding='utf-8'))
    models = raw['models']
    ids = [m['model_id'] for m in models]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in ids):
        raise ValueError('Model IDs must be unique safe directory names')
    if set(only) - set(ids):
        raise ValueError('Unknown model IDs: ' + ', '.join(sorted(set(only) - set(ids))))
    selected = []
    for m in models:
        if only and m['model_id'] not in only:
            continue
        m = dict(m)
        m['config'] = str(resolve(m['config']).resolve())
        if m.get('checkpoint'):
            m['checkpoint'] = str(resolve(m['checkpoint']).resolve())
        if m.get('comparison_group') not in ('controlled', 'overview', 'external'):
            raise ValueError('Specify comparison_group for ' + m['model_id'])
        if not m.get('selection_rule'):
            raise ValueError('Specify checkpoint selection_rule for ' + m['model_id'])
        selected.append(m)
    if not selected:
        raise ValueError('No models selected')
    return raw, selected


def plan(a, raw, models):
    import yaml
    stages = set(a.stages)
    if 'complexity' in stages or 'jetson' in stages:
        stages.add('export')
    if 'ablation' in stages:
        stages.add('tracking')
    if 'figures' in stages:
        stages.add('diagnostics')
    jobs, skipped = [], []
    quality, complexities, benchmarks = [], [], []
    def add(key, script, args, output, deps=()):
        job = {'id': key, 'command': [sys.executable, str(ROOT / 'tools/paper' / script),
                *map(str, args), '--output', str(output)],
               'output': str(output), 'dependencies': list(deps)}
        jobs.append(job)
        return key

    for m in models:
        mid = m['model_id']
        folder = a.output / 'models' / mid
        config, checkpoint = Path(m['config']), m.get('checkpoint')
        missing = [str(p) if p is not None else 'checkpoint not configured'
                   for p in (config, Path(checkpoint) if checkpoint else None)
                   if p is None or not p.is_file()]
        if missing:
            skipped.append({'model_id': mid, 'reason': 'Missing config/checkpoint: ' + ', '.join(missing)})
            continue
        cfg = yaml.safe_load(config.read_text())
        head = cfg.get('BAN', {}).get('TYPE')
        multiban = head in ('MultiBAN', 'MultiBANLite')
        preflight = add(mid + '/preflight', 'preflight_model.py',
                        ['--config', config, '--checkpoint', checkpoint, '--device', a.device],
                        folder / 'preflight')
        base = ['--model-id', mid, '--config', config, '--checkpoint', checkpoint,
                '--dataset-root', a.dataset_root, '--device', a.device,
                '--crop-method', a.crop_method, '--warmup-frames', a.warmup_frames,
                '--comparison-group', m['comparison_group'], '--selection-rule', m['selection_rule']]
        common = []
        for key, value in raw.get('tracking_options', {}).items():
            if key not in ('sr-threshold', 'lost-iou', 'lost-min-frames', 'small-area',
                           'large-area', 'motion-low', 'motion-high', 'scale-log'):
                raise ValueError('Unknown tracking option ' + key)
            common += ['--' + key, str(value)]
        if a.videos:
            common += ['--videos', *a.videos]
        modes = ['learned', 'equal', 'branch0', 'branch1'] if multiban and 'ablation' in stages else ['learned']
        mode_jobs = {}
        if 'tracking' in stages:
            for mode in modes:
                out = folder / ('tracking' if mode == 'learned' else 'fusion_' + mode)
                key = mid + '/tracking/' + mode
                add(key, 'collect_tracking.py', base + common + [
                    '--fusion', mode, '--run-id', a.run_id + '_' + mid + '_' + mode], out, [preflight])
                mode_jobs[mode] = (key, out)
                if mode == 'learned':
                    quality.append((mid, key, out))
            if len(mode_jobs) == 4:
                args = [v for mode, (_, out) in mode_jobs.items() for v in ('--' + mode, out)]
                add(mid + '/ablation', 'multiban_ablation.py', args, folder / 'ablation',
                    [key for key, _ in mode_jobs.values()])
        if 'timing' in stages:
            add(mid + '/timing', 'collect_tracking.py', base + common + [
                '--timing-mode', 'stages', '--run-id', a.run_id + '_' + mid + '_timing'],
                folder / 'timing', [preflight])
        if 'diagnostics' in stages:
            out = folder / 'diagnostics'
            key = add(mid + '/diagnostics', 'collect_tracking.py', base + common + [
                '--capture-frames', *a.capture_frames, '--run-id', a.run_id + '_' + mid + '_diagnostics'],
                out, [preflight])
            add(mid + '/diagnostics_summary', 'summarize_diagnostics.py', [out],
                folder / 'diagnostics_summary', [key])
            if 'figures' in stages:
                add(mid + '/figures', 'make_figures.py', [
                    '--per-frame', out / 'per_frame.csv', '--diagnostics', out], folder / 'figures', [key])
        if 'export' in stages:
            variants = m.get('export_variants', a.variants)
            if not variants or any(v not in ('split', 'merged', 'cached', 'cached_matmul') for v in variants):
                raise ValueError('Invalid export_variants for ' + mid)
            for variant in variants:
                out = folder / 'exports' / variant
                key = add(mid + '/export/' + variant, 'export_variants.py', [
                    '--config', config, '--checkpoint', checkpoint, '--variant', variant,
                    '--verify-samples', a.verify_samples], out, [preflight])
                graphs = [out / 'template.onnx', out / 'prediction.onnx']
                if variant == 'split':
                    graphs.append(out / 'search.onnx')
                add(mid + '/audit/' + variant, 'audit_onnx.py', graphs,
                    folder / 'audits' / (variant + '.json'), [key])
                if 'complexity' in stages and variant == variants[0]:
                    dest = folder / 'complexity'
                    ck = add(mid + '/complexity', 'complexity.py', ['--model-id', mid,
                        '--config', config, '--checkpoint', checkpoint, '--export', out], dest, [key])
                    complexities.append((ck, dest))
                if 'jetson' in stages:
                    builds = {}
                    for backend in a.backends:
                        engine_args, dependencies = [], [key]
                        if backend.startswith('trt_'):
                            precision = backend.split('_', 1)[1]
                            engine_dir = folder / 'engines' / (variant + '_' + precision)
                            if precision not in builds:
                                builds[precision] = add(mid + '/trt_build/' + variant + '/' + precision,
                                    'check_tensorrt.py', ['--export', out, '--precision', precision], engine_dir, [key])
                            dependencies.append(builds[precision])
                            runtime, target = 'trt', 'cuda'
                            engine_args = ['--engine-dir', engine_dir]
                            if a.tensorrt_python_path:
                                engine_args += ['--tensorrt-python-path', a.tensorrt_python_path]
                        else:
                            runtime, target = backend.split('_', 1)
                        if runtime == 'ort' and a.ort_profile:
                            engine_args += ['--ort-profile']
                        dest = folder / 'jetson' / (variant + '_' + backend)
                        bk = add(mid + '/jetson/' + variant + '/' + backend, 'benchmark_onnx.py', [
                            '--export', out, '--config', config, '--dataset-root', a.dataset_root,
                            '--model-id', mid, '--run-id', a.run_id + '_' + mid + '_' + variant + '_' + backend,
                            '--backend', runtime, '--target', target, '--threads', a.threads,
                            '--crop-method', a.crop_method,
                            '--warmup-frames', a.warmup_frames, *engine_args,
                            *(['--videos', *a.videos] if a.videos else [])], dest, dependencies)
                        benchmarks.append((bk, dest))
        if 'history' in stages:
            history = m.get('history', {})
            args = []
            for name, flag in (('epoch_csv', '--epoch-csv'), ('events', '--event')):
                paths = sorted({str(p) for pattern in history.get(name, [])
                                for p in resolve(pattern).parent.glob(resolve(pattern).name) if p.is_file()})
                if paths:
                    args += [flag, *paths]
            if args:
                # Identity is the same checkpoint file used by every step; hash only at execution time.
                add(mid + '/history', 'training_history.py', ['--model-id', mid,
                    '--checkpoint-id', '@sha256:' + checkpoint, '--run-id', a.run_id + '_' + mid,
                    *args], folder / 'history', [preflight])
            else:
                skipped.append({'model_id': mid, 'stage': 'history', 'reason': 'No recorded training history'})
        if 'trajectory' in stages:
            neck = cfg.get('ADJUST', {}).get('TYPE')
            asym = cfg.get('BACKBONE', {}).get('TYPE') == 'mobilenetv3_small_v3_asym'
            if multiban or asym or neck == 'MultiScaleFusionNeck':
                paths = sorted(Path(checkpoint).parent.glob('checkpoint_e*.pth'))
                if paths:
                    add(mid + '/trajectory', 'checkpoint_trajectory.py', [*paths,
                        '--model-id', mid, '--run-id', a.run_id + '_' + mid,
                        '--config', config], folder / 'trajectory', [preflight])
                else:
                    skipped.append({'model_id': mid, 'stage': 'trajectory', 'reason': 'No epoch checkpoints'})
    return jobs, skipped, quality, complexities, benchmarks


def execute(a, snapshot, jobs, skipped, quality, complexities, benchmarks):
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'logs').mkdir()
    save(a.output / 'plan.json', snapshot)
    records = {}
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
               NANOTRACK_PAPER_THREADS=str(a.threads), PYTHONHASHSEED='2026')
    interrupted = False

    def run(job):
        key = job['id']
        failed = [dep for dep in job['dependencies'] if records.get(dep, {}).get('status') != 'success']
        if failed:
            records[key] = {'status': 'blocked', 'reason': 'Unsuccessful dependencies: ' + ', '.join(failed)}
        else:
            cmd = [digest(Path(v.removeprefix('@sha256:'))) if v.startswith('@sha256:') else v
                   for v in job['command']]
            log = a.output / 'logs' / (key.replace('/', '__') + '.log')
            Path(job['output']).parent.mkdir(parents=True, exist_ok=True)
            started = time.time()
            print('RUN ' + key, flush=True)
            records[key] = {'status': 'running', 'command': cmd, 'log': str(log)}
            save(a.output / 'status.json', {'jobs': records, 'skipped': skipped})
            try:
                with log.open('w') as stream:
                    process = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream,
                                             stderr=subprocess.STDOUT, check=False)
                records[key].update(status='success' if process.returncode == 0 else 'failed',
                                    returncode=process.returncode, elapsed_sec=time.time() - started)
            except KeyboardInterrupt:
                records[key].update(status='interrupted', elapsed_sec=time.time() - started)
                raise
            except OSError as error:
                records[key].update(status='failed', error=str(error), elapsed_sec=time.time() - started)
        print(key + ': ' + records[key]['status'], flush=True)
        save(a.output / 'status.json', {'jobs': records, 'skipped': skipped})

    try:
        for job in jobs:
            run(job)
        # Include only clean learned-mode runs, and only successful optional tables.
        good = [(mid, key, out) for mid, key, out in quality if records[key]['status'] == 'success']
        if good and any(mid == a.baseline for mid, _, _ in good):
            args = [str(out) for _, _, out in good] + ['--baseline', a.baseline]
            for flag, items in (('--complexity', complexities), ('--jetson', benchmarks)):
                paths = [str(out) for key, out in items if records[key]['status'] == 'success']
                if paths:
                    args += [flag, *paths]
            run({'id': 'summary', 'command': [sys.executable, str(ROOT / 'tools/paper/summarize.py'),
                *args, '--output', str(a.output / 'tables')],
                'output': str(a.output / 'tables'), 'dependencies': []})
        elif quality:
            skipped.append({'stage': 'summary', 'reason': 'No successful selected baseline run'})
        if benchmarks:
            # A Jetson-only matrix has no PyTorch quality runs. It still needs
            # common tables, including explicit labels for incomplete jobs.
            destination = a.output / ('jetson_tables' if quality else 'tables')
            run({'id': 'jetson_summary', 'command': [sys.executable,
                str(ROOT / 'tools/paper/summarize_jetson.py'), str(a.output),
                '--output', str(destination)], 'output': str(destination), 'dependencies': []})
    except KeyboardInterrupt:
        interrupted = True
    save(a.output / 'status.json', {'jobs': records, 'skipped': skipped, 'interrupted': interrupted})
    failed = sum(r['status'] != 'success' for r in records.values())
    print('Status: ' + str(a.output / 'status.json'), flush=True)
    return 130 if interrupted else (1 if failed or any('stage' not in r for r in skipped) else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, default=ROOT / 'tools/paper/models.json')
    p.add_argument('--dataset-root', type=Path, default=ROOT / 'my_got10k/val')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-id', default='paper_01')
    p.add_argument('--only', nargs='+', default=[])
    p.add_argument('--baseline', default='baseline')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES[:-1])
    p.add_argument('--variants', nargs='+', choices=['split', 'merged', 'cached', 'cached_matmul'],
                   default=['split', 'merged', 'cached', 'cached_matmul'])
    p.add_argument('--backends', nargs='+', choices=['opencv_cpu', 'opencv_cuda', 'opencv_cuda_fp16',
        'ort_cpu', 'ort_cuda', 'trt_fp32', 'trt_fp16'],
        default=['opencv_cpu', 'opencv_cuda', 'opencv_cuda_fp16', 'ort_cuda', 'trt_fp16'])
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--crop-method', choices=['legacy', 'roi_opencv'], default='legacy',
                   help='Crop implementation for PyTorch collection and ONNX benchmarks')
    p.add_argument('--ort-profile', action='store_true',
                   help='Enable ORT node-event profiling for short diagnostic runs')
    p.add_argument('--tensorrt-python-path', type=Path,
                   help='Directory of installed, Python-ABI-compatible TensorRT bindings (Jetson venvs)')
    p.add_argument('--verify-samples', type=int, default=5)
    p.add_argument('--warmup-frames', type=int, default=10)
    p.add_argument('--capture-frames', type=int, nargs='+', default=[20, 50])
    p.add_argument('--videos', nargs='+')
    p.add_argument('--execute', action='store_true', help='Actually launch experiments; otherwise print the plan')
    a = p.parse_args()
    if a.threads < 1 or a.verify_samples < 1 or a.warmup_frames < 0:
        p.error('threads and verify-samples must be positive; warmup-frames nonnegative')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.run_id):
        p.error('--run-id must use letters, digits, underscores or hyphens')
    a.output = a.output.resolve()
    a.dataset_root = a.dataset_root.resolve()
    if a.output.exists():
        p.error('Output exists; choose a new suite directory')
    raw, models = registry(a.registry.resolve(), a.only)
    jobs, skipped, quality, complexities, benchmarks = plan(a, raw, models)
    if not jobs:
        p.error('No runnable models: ' + json.dumps(skipped, ensure_ascii=False))
    print('{} model(s), {} task(s)'.format(len(models), len(jobs)), flush=True)
    for item in skipped:
        print('SKIP ' + json.dumps(item, ensure_ascii=False), flush=True)
    if not a.execute:
        for job in jobs:
            print(job['id'] + ': ' + shlex.join(job['command']))
        print('Plan only. Add --execute to run. No outputs were created.')
        return
    if any(s in a.stages for s in ('tracking', 'diagnostics', 'timing', 'ablation', 'figures', 'jetson')):
        if not a.dataset_root.is_dir() or not any(a.dataset_root.glob('*/groundtruth.txt')):
            p.error('--dataset-root must contain GOT-10k sequence folders with groundtruth.txt')
    # Capture exact identities so later file changes cannot silently alter provenance.
    inputs = {m['model_id']: {key: {'path': m[key], 'sha256': digest(Path(m[key]))}
              for key in ('config', 'checkpoint')} for m in models
              if m.get('checkpoint') and Path(m['checkpoint']).is_file() and Path(m['config']).is_file()}
    snapshot = {'models': models, 'jobs': jobs, 'skipped': skipped, 'inputs': inputs,
                'registry_sha256': digest(a.registry.resolve()), 'threads': a.threads,
                'dataset_root': str(a.dataset_root), 'run_id': a.run_id}
    raise SystemExit(execute(a, snapshot, jobs, skipped, quality, complexities, benchmarks))


if __name__ == '__main__':
    main()
