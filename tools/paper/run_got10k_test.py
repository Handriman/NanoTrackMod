"""Prepare GOT-10k test submissions for registered models using PyTorch FP32.

Only --execute runs inference. No hidden-test metrics or automatic uploads.
One fresh process per model; default three tracking repetitions per sequence.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile

try:
    from .run_suite import ROOT, digest, registry, save
except ImportError:
    from run_suite import ROOT, digest, registry, save


def sequences(root):
    result = sorted(p for p in root.glob('GOT-10k_Test_*') if p.is_dir())
    if not result:
        raise ValueError('No GOT-10k_Test_* folders in ' + str(root))
    listing = root / 'list.txt'
    if listing.exists() and set(listing.read_text().split()) != {p.name for p in result}:
        raise ValueError('Test list.txt and available sequence folders differ')
    return result


def sequence_input(folder):
    # Only initialization is read. Never invent per-frame test ground truth.
    lines = (folder / 'groundtruth.txt').read_text().splitlines()
    initial = [float(v) for v in lines[0].replace(',', ' ').split()]
    if len(initial) != 4 or not all(math.isfinite(v) for v in initial) or min(initial[2:]) <= 0:
        raise ValueError('Invalid initial box: ' + str(folder))
    image_root = folder / 'img' if (folder / 'img').is_dir() else folder
    images = sorted(p for p in image_root.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not images:
        raise ValueError('No images: ' + str(folder))
    return initial, images


def package(folder, destination, expected, repeats):
    wanted = {Path(name) / (name + '_%03d.txt' % r) for name in expected for r in range(1, repeats + 1)}
    wanted |= {Path(name) / (name + '_time.txt') for name in expected}
    actual = {p.relative_to(folder) for p in folder.rglob('*.txt')}
    if wanted != actual:
        raise ValueError('Incomplete or unexpected submission files')
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(wanted):
            archive.write(folder / relative, relative.as_posix())


def worker(a, model):
    # Imports deliberately stay out of planning/tests; do not import CUDA there.
    import time
    import cv2
    import numpy as np
    import torch
    from common import environment, load_model
    from nanotrack.tracker.tracker_builder import build_tracker

    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, _, metadata = load_model(model['config'], model['checkpoint'], a.device)
    folder = a.output / 'results' / model['model_id']
    folder.mkdir(parents=True, exist_ok=False)
    checked = []
    with torch.inference_mode():
        for seq in sequences(a.dataset_root):
            initial, images = sequence_input(seq)
            destination = folder / seq.name
            destination.mkdir()
            times = []
            for repeat in range(1, a.repeats + 1):
                tracker = build_tracker(net)
                boxes, durations = [], []
                for index, image_path in enumerate(images):
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError('Unreadable image: ' + str(image_path))
                    if a.device == 'cuda':
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    if index == 0:
                        tracker.init(image, initial)
                        bbox = initial
                    else:
                        bbox = tracker.track(image)['bbox']
                    if a.device == 'cuda':
                        torch.cuda.synchronize()
                    durations.append(time.perf_counter() - start)
                    bbox = np.asarray(bbox, dtype=np.float64)
                    if bbox.shape != (4,) or not np.isfinite(bbox).all() or (bbox[2:] <= 0).any():
                        raise ValueError('Invalid prediction: ' + seq.name + '/' + str(index))
                    boxes.append(bbox.copy())
                np.savetxt(destination / (seq.name + '_%03d.txt' % repeat), boxes, delimiter=',', fmt='%.17g')
                times.append(durations)
            np.savetxt(destination / (seq.name + '_time.txt'), np.array(times).T, delimiter=',', fmt='%.9f')
            checked.append(dict(sequence=seq.name, frames=len(images), initialization_sha256=digest(seq / 'groundtruth.txt')))
            print(model['model_id'] + ': ' + seq.name, flush=True)
    manifest = dict(model=model, backend='pytorch', precision='FP32; TF32 disabled; no autocast',
        checkpoint_sha256=digest(Path(model['checkpoint'])), config_sha256=digest(Path(model['config'])),
        dataset='GOT-10k', split='test', repeats=a.repeats, seed=2026,
        device=a.device, metadata=metadata, environment=environment(), sequences=checked,
        metrics='Hidden test annotations: evaluation requires server submission')
    save(a.output / 'manifests' / (model['model_id'] + '.json'), manifest)
    archive = a.output / 'submissions' / (model['model_id'] + '.zip')
    package(folder, archive, [s['sequence'] for s in checked], a.repeats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=ROOT / 'my_got10k/test')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--registry', type=Path, default=ROOT / 'tools/paper/models.json')
    p.add_argument('--only', nargs='+', default=[])
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--worker-model', help=argparse.SUPPRESS)
    a = p.parse_args()
    a.output, a.dataset_root, a.registry = a.output.resolve(), a.dataset_root.resolve(), a.registry.resolve()
    if a.threads < 1 or a.repeats < 1:
        p.error('threads and repeats must be positive')
    _, models = registry(a.registry, a.only)
    if a.worker_model:
        if not a.execute:
            p.error('Worker requires --execute')
        worker(a, next(m for m in models if m['model_id'] == a.worker_model))
        return
    if a.output.exists():
        p.error('Choose a new output directory')
    excluded = [m['model_id'] for m in models if not m.get('checkpoint')]
    models = [m for m in models if m.get('checkpoint')]
    if not models:
        p.error('No checkpoints selected')
    for model in models:
        for key in ('config', 'checkpoint'):
            if not Path(model[key]).is_file():
                p.error('Missing ' + model['model_id'] + ': ' + model[key])
    seqs = sequences(a.dataset_root)
    if len(seqs) != 180:
        p.error('Full GOT-10k test requires 180 sequences; found ' + str(len(seqs)))
    for seq in seqs:
        sequence_input(seq)
    print('{} models, 180 test sequences, {} repetitions; PyTorch {}'.format(len(models), a.repeats, a.device))
    print('Excluded without checkpoint: ' + ', '.join(excluded))
    if not a.execute:
        print('Plan only. Add --execute; no outputs created.')
        return
    a.output.mkdir(parents=True)
    for name in ('logs', 'submissions', 'manifests'):
        (a.output / name).mkdir()
    snapshot = dict(models=models, excluded_without_checkpoint=excluded, dataset_root=str(a.dataset_root),
        repeats=a.repeats, device=a.device, registry_sha256=digest(a.registry),
        inputs={m['model_id']: {key: digest(Path(m[key])) for key in ('config', 'checkpoint')} for m in models})
    save(a.output / 'plan.json', snapshot)
    status = dict(jobs={}, interrupted=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
        NANOTRACK_PAPER_THREADS=str(a.threads), PYTHONHASHSEED='2026', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        for model in models:
            mid = model['model_id']
            command = [sys.executable, str(Path(__file__).resolve()), '--dataset-root', str(a.dataset_root),
                '--output', str(a.output), '--registry', str(a.registry), '--device', a.device,
                '--threads', str(a.threads), '--repeats', str(a.repeats), '--worker-model', mid, '--execute']
            status['jobs'][mid] = dict(status='running', command=command)
            save(a.output / 'status.json', status)
            print('RUN ' + mid, flush=True)
            with (a.output / 'logs' / (mid + '.log')).open('w') as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            status['jobs'][mid].update(status='success' if result.returncode == 0 else 'failed', returncode=result.returncode)
            print(mid + ': ' + status['jobs'][mid]['status'], flush=True)
            if result.returncode in (130, -2):
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        status['interrupted'] = True
        for job in status['jobs'].values():
            if job['status'] == 'running':
                job['status'] = 'interrupted'
    finally:
        save(a.output / 'status.json', status)
    raise SystemExit(130 if status['interrupted'] else int(any(j['status'] != 'success' for j in status['jobs'].values())))


if __name__ == '__main__':
    main()
