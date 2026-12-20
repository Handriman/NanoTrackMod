"""Run complete legacy/ROI Jetson matrices sequentially on shared artifacts.

Defaults to every model with a configured checkpoint and the full dataset.
Only --execute launches experiments. Export and TensorRT builds happen in the
first suite; the ROI suite replays its benchmark commands on identical files.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

try:
    from .run_suite import ROOT, registry, save
except ImportError:
    from run_suite import ROOT, registry, save


def replace_option(command, flag, value):
    command = list(command)
    index = command.index(flag)
    command[index + 1] = str(value)
    return command


def roi_jobs(first_plan, first_status, output):
    jobs = []
    for original in first_plan['jobs']:
        if '/jetson/' not in original['id']:
            continue
        parts = original['id'].split('/')
        if len(parts) != 4:
            raise ValueError('Unexpected benchmark ID: ' + original['id'])
        model, _, variant, backend = parts
        destination = output / 'models' / model / 'jetson' / (variant + '_' + backend)
        command = replace_option(original['command'], '--crop-method', 'roi_opencv')
        command = replace_option(command, '--output', destination)
        original_id = command[command.index('--run-id') + 1]
        command = replace_option(command, '--run-id', original_id + '_roi')
        blocked = [dependency for dependency in original['dependencies']
                   if first_status['jobs'].get(dependency, {}).get('status') != 'success']
        jobs.append({'id': original['id'], 'command': command,
                     'output': str(destination), 'artifact_dependencies': original['dependencies'],
                     'blocked_by': blocked})
    return jobs


def read_summary(folder):
    path = folder / 'summary.csv'
    if not path.exists():
        return None
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError('Expected one summary row: ' + str(path))
    return rows[0]


def crop_mean(folder):
    count, total = 0, 0.0
    with (folder / 'latency.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['phase'] == 'track':
                count += 1
                total += float(row['preprocess_ms'])
    return total / count if count else None


def compare_outputs(root, jobs, first_status, second_status):
    rows = []
    for job in jobs:
        key = job['id']
        model, _, variant, backend = key.split('/')
        subfolder = Path('models') / model / 'jetson' / (variant + '_' + backend)
        original = root / 'legacy' / subfolder
        roi = root / 'roi_opencv' / subfolder
        status0 = first_status['jobs'].get(key, {}).get('status', 'missing')
        status1 = second_status['jobs'].get(key, {}).get('status', 'missing')
        row = {'model_id': model, 'variant': variant, 'runtime': backend,
               'legacy_status': status0, 'roi_status': status1,
               'comparison_valid': False, 'reason': ''}
        if status0 != 'success' or status1 != 'success':
            row['reason'] = 'Both benchmark jobs must succeed'
        elif any(not (folder / name).is_file() for folder in (original, roi)
                 for name in ('manifest.json', 'summary.csv', 'per_frame.csv', 'latency.csv')):
            row['reason'] = 'Missing benchmark result files'
        else:
            a, b = read_summary(original), read_summary(roi)
            m0 = json.loads((original / 'manifest.json').read_text())
            m1 = json.loads((roi / 'manifest.json').read_text())
            shared = ('checkpoint_id', 'config_sha256', 'graph_hashes', 'engine_hashes',
                      'backend', 'target', 'precision', 'threads', 'warmup_frames',
                      'dataset', 'split', 'ort_profiling')
            differences = [key for key in shared if m0.get(key) != m1.get(key)]
            if a is None or b is None:
                row['reason'] = 'Missing summary CSV'
            elif m0.get('crop_method') != 'legacy' or m1.get('crop_method') != 'roi_opencv':
                row['reason'] = 'Unexpected preprocessing methods'
            elif int(a['frames']) <= 0 or int(b['frames']) <= 0:
                row['reason'] = 'No measured frames'
            elif differences or a['frames'] != b['frames']:
                row['reason'] = 'Nonmatching artifacts/settings/frames: ' + ', '.join(differences)
            else:
                # Compare full frame keys and validity; this is independent of
                # the measured-frame count, which excludes warmup frames.
                def frame_keys(folder):
                    with (folder / 'per_frame.csv').open() as stream:
                        return [(r['sequence'], r['frame'], r['valid']) for r in csv.DictReader(stream)]
                if frame_keys(original) != frame_keys(roi):
                    row['reason'] = 'Sequence/frame coverage differs'
                else:
                    p0, p1 = crop_mean(original), crop_mean(roi)
                    row.update(comparison_valid=True, frames=int(a['frames']),
                        checkpoint_id=a['checkpoint_id'], legacy_fps=float(a['fps']),
                        roi_fps=float(b['fps']), tracker_speedup=float(b['fps']) / float(a['fps']),
                        legacy_sustained_fps=float(a['sustained_fps']),
                        roi_sustained_fps=float(b['sustained_fps']),
                        legacy_preprocess_ms=p0, roi_preprocess_ms=p1,
                        preprocessing_speedup=p0 / p1 if p1 else '',
                        legacy_ao=float(a['ao']), roi_ao=float(b['ao']),
                        delta_ao=float(b['ao']) - float(a['ao']),
                        legacy_sr05=float(a['sr05']), roi_sr05=float(b['sr05']),
                        delta_sr05=float(b['sr05']) - float(a['sr05']))
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / 'comparisons.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def execute(a, command, selection, excluded):
    a.output.mkdir(parents=True, exist_ok=False)
    state = {'selected_models': selection, 'excluded_without_checkpoint': excluded,
             'legacy_command': command, 'dataset_root': str(a.dataset_root),
             'artifact_policy': 'ROI reuses first-suite ONNX and TensorRT engines', 'stage': 'legacy'}
    save(a.output / 'status.json', state)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
               NANOTRACK_PAPER_THREADS=str(a.threads), PYTHONHASHSEED='2026')
    records = {}
    second = a.output / 'roi_opencv'
    try:
        # Do not use check=True: an individual baseline runtime can fail while
        # its artifacts remain valid for the second preprocessing implementation.
        result = subprocess.run(command, cwd=ROOT, env=env, check=False)
        state['legacy_returncode'] = result.returncode
        if result.returncode in (130, -2):
            raise KeyboardInterrupt
        first = a.output / 'legacy'
        if not (first / 'status.json').exists() or not (first / 'plan.json').exists():
            raise RuntimeError('Legacy suite did not create a valid plan/status; see its console output')
        first_status = json.loads((first / 'status.json').read_text())
        if first_status.get('interrupted'):
            raise KeyboardInterrupt
        plan = json.loads((first / 'plan.json').read_text())
        jobs = roi_jobs(plan, first_status, second)
        if not jobs:
            raise RuntimeError('No benchmark commands in legacy suite')
        second.mkdir(parents=True, exist_ok=False)
        (second / 'logs').mkdir()
        save(second / 'plan.json', {'jobs': jobs, 'source_suite': str(first),
                                  'models': plan['models'], 'inputs': plan['inputs']})
        state['stage'] = 'roi_opencv'
        save(a.output / 'status.json', state)
        skipped = first_status.get('skipped', [])
        for job in jobs:
            key = job['id']
            if job['blocked_by']:
                records[key] = {'status': 'blocked', 'reason': 'Artifact dependencies: ' + ', '.join(job['blocked_by'])}
            else:
                destination = Path(job['output'])
                destination.parent.mkdir(parents=True, exist_ok=True)
                log = second / 'logs' / (key.replace('/', '__') + '.log')
                records[key] = {'status': 'running', 'command': job['command'], 'log': str(log)}
                save(second / 'status.json', {'jobs': records, 'skipped': skipped})
                print('ROI RUN ' + key, flush=True)
                start = time.time()
                try:
                    with log.open('w') as stream:
                        process = subprocess.run(job['command'], cwd=ROOT, env=env,
                            stdout=stream, stderr=subprocess.STDOUT, check=False)
                    records[key].update(status='success' if process.returncode == 0 else 'failed',
                                        returncode=process.returncode, elapsed_sec=time.time() - start)
                except KeyboardInterrupt:
                    records[key]['status'] = 'interrupted'
                    raise
                except OSError as error:
                    records[key].update(status='failed', error=str(error))
            print(key + ': ' + records[key]['status'], flush=True)
            save(second / 'status.json', {'jobs': records, 'skipped': skipped})
        second_status = {'jobs': records, 'skipped': skipped, 'interrupted': False}
        save(second / 'status.json', second_status)
        aggregate = [sys.executable, str(ROOT / 'tools/paper/summarize_jetson.py'),
                     str(second), '--output', str(second / 'tables')]
        aggregated = subprocess.run(aggregate, cwd=ROOT, env=env, check=False)
        state['roi_aggregation_returncode'] = aggregated.returncode
        rows = compare_outputs(a.output, jobs, first_status, second_status)
        state.update(stage='finished', roi_jobs=len(jobs),
                     valid_comparisons=sum(r['comparison_valid'] for r in rows))
        failed = result.returncode != 0 or aggregated.returncode != 0 or any(
            row['status'] != 'success' for row in records.values())
        state['all_success'] = not failed and all(r['comparison_valid'] for r in rows)
        save(a.output / 'status.json', state)
        print('Comparison: ' + str(a.output / 'comparisons.csv'), flush=True)
        return 0 if state['all_success'] else 1
    except KeyboardInterrupt:
        if second.exists():
            save(second / 'status.json', {'jobs': records, 'interrupted': True})
        state.update(stage='interrupted', all_success=False)
        save(a.output / 'status.json', state)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        state.update(stage='failed', error=str(error), all_success=False)
        save(a.output / 'status.json', state)
        print(str(error), file=sys.stderr)
        return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, default=ROOT / 'my_got10k/val')
    p.add_argument('--registry', type=Path, default=ROOT / 'tools/paper/models.json')
    p.add_argument('--only', nargs='+', default=[])
    p.add_argument('--variants', nargs='+', choices=['split', 'merged', 'cached', 'cached_matmul'],
                   default=['split', 'cached_matmul'])
    p.add_argument('--backends', nargs='+', choices=['ort_cuda', 'trt_fp16', 'trt_fp32'],
                   default=['ort_cuda', 'trt_fp16'])
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--warmup-frames', type=int, default=10)
    p.add_argument('--tensorrt-python-path', type=Path)
    p.add_argument('--videos', nargs='+', help='Optional smoke subset; omit for a complete validation run')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.threads < 1 or a.warmup_frames < 0:
        p.error('threads must be positive and warmup-frames nonnegative')
    a.output, a.dataset_root, a.registry = a.output.resolve(), a.dataset_root.resolve(), a.registry.resolve()
    if a.output.exists():
        p.error('Output exists; choose a new comparison directory')
    _, models = registry(a.registry, a.only)
    excluded = [m['model_id'] for m in models if not m.get('checkpoint')]
    selection = [m['model_id'] for m in models if m.get('checkpoint')]
    if not selection:
        p.error('No configured checkpoints')
    command = [sys.executable, str(ROOT / 'tools/paper/run_suite.py'),
        '--output', str(a.output / 'legacy'), '--run-id', 'crop_legacy',
        '--dataset-root', str(a.dataset_root), '--registry', str(a.registry),
        '--only', *selection, '--stages', 'jetson', '--crop-method', 'legacy',
        '--variants', *a.variants, '--backends', *a.backends, '--threads', str(a.threads),
        '--warmup-frames', str(a.warmup_frames), '--execute']
    if a.tensorrt_python_path:
        command += ['--tensorrt-python-path', str(a.tensorrt_python_path)]
    if a.videos:
        command += ['--videos', *a.videos]
    print('Selected models ({}): {}'.format(len(selection), ', '.join(selection)), flush=True)
    print('Not configured: ' + (', '.join(excluded) or 'none'), flush=True)
    print('First suite: ' + shlex.join(command), flush=True)
    print('Second suite: replay every benchmark with roi_opencv on identical graphs/engines.', flush=True)
    if not a.execute:
        print('Plan only. Add --execute to start both suites. No outputs created.')
        return
    raise SystemExit(execute(a, command, selection, excluded))


if __name__ == '__main__':
    main()
