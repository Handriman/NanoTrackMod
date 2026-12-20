"""Run model-free OpenCV trackers with the paper validation collector.

Default is a read-only plan; --execute launches one fresh process per tracker.
"""
import argparse
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, sha256, write_json

TRACKERS = {'CSRT': 'CSRT', 'KCF': 'KCF', 'MOSSE': 'MOSSE', 'MIL': 'MIL',
            'MEDIANFLOW': 'MedianFlow', 'TLD': 'TLD', 'BOOSTING': 'Boosting'}


def factory(name):
    """Prefer the current API, then legacy; never substitute another algorithm."""
    stem = 'Tracker' + TRACKERS[name]
    for namespace, prefix in ((cv2, 'cv2'), (getattr(cv2, 'legacy', None), 'cv2.legacy')):
        if namespace is None:
            continue
        create = getattr(namespace, stem + '_create', None)
        if callable(create):
            return create, prefix + '.' + stem + '_create'
        create = getattr(getattr(namespace, stem, None), 'create', None)
        if callable(create):
            return create, prefix + '.' + stem + '.create'
    raise RuntimeError(name + ' unavailable; a build with OpenCV contrib tracking is required')


def inventory():
    result = {}
    for name in TRACKERS:
        try:
            create, api = factory(name)
            create()  # A Python symbol can exist even when the constructor fails.
            result[name] = {'available': True, 'api': api}
        except Exception as error:
            result[name] = {'available': False, 'error': str(error)}
    return result


class ClassicTracker:
    def __init__(self, name, seed):
        self.name, self.seed = name, seed
        self.size = np.zeros(2)

    def init(self, image, bbox):
        cv2.setRNGSeed(self.seed)
        self.tracker = factory(self.name)[0]()
        # Modern Python bindings require integer Rect, legacy accepts Rect2d.
        x, y, w, h = [int(round(float(v))) for v in bbox]
        right, bottom = min(image.shape[1], x + w), min(image.shape[0], y + h)
        x, y = max(0, x), max(0, y)
        if right <= x or bottom <= y:
            raise ValueError('Initial box is outside the image')
        self.initial_bbox = [x, y, right - x, bottom - y]
        ok = self.tracker.init(image, tuple(self.initial_bbox))
        if ok is not None and not ok:
            raise RuntimeError(self.name + ' initialization failed')
        self.size = np.asarray(self.initial_bbox[2:])

    def track(self, image):
        ok, bbox = self.tracker.update(image)
        bbox = np.asarray(bbox, dtype=float)
        ok = bool(ok) and bbox.shape == (4,) and np.isfinite(bbox).all() and min(bbox[2:]) > 0
        # An API-reported loss contributes zero IoU. Continue updates without GT resets.
        bbox = bbox.tolist() if ok else [0., 0., 0., 0.]
        self.size = np.asarray(bbox[2:])
        return {'bbox': bbox, 'best_score': None, 'update_ok': bool(ok)}


class ClassicBackend:
    def __init__(self, name, seed, dataset_root, videos):
        self.name, self.seed = name, seed
        self.dataset_root, self.videos = dataset_root, videos

    def create(self):
        return ClassicTracker(self.name, self.seed)

    def manifest(self):
        _, seqs = dataset_sequences(self.dataset_root, self.videos)
        return {'checkpoint_id': '', 'algorithm': self.name, 'family': 'opencv_classical',
                'factory': factory(self.name)[1], 'parameters': 'OpenCV defaults',
                'seed': self.seed, 'seed_policy': 'reset OpenCV RNG before each sequence',
                'initialization_box': 'round to integer, intersect image bounds; saved in frame 0',
                'failure_policy': 'zero box/IoU on update=False or invalid box; continue; no reset',
                'dataset_root': str(self.dataset_root),
                'input_labels': {seq.name: {name: sha256(seq / name)
                    for name in ('groundtruth.txt', 'cover.label') if (seq / name).is_file()} for seq in seqs},
                'runner_sha256': sha256(__file__),
                'collector_sha256': sha256(Path(__file__).with_name('collect_tracking.py'))}


def dataset_sequences(root, videos=None):
    root = root / 'val' if (root / 'val').is_dir() else root
    seqs = sorted(p for p in root.glob('GOT-10k_Val_*') if p.is_dir())
    listing = root / 'list.txt'
    if listing.exists() and set(listing.read_text().split()) != {p.name for p in seqs}:
        raise ValueError('Validation list.txt and available sequence folders differ')
    if videos:
        seqs = [p for p in seqs if p.name in set(videos)]
        if {p.name for p in seqs} != set(videos):
            raise ValueError('Missing requested validation sequences')
    if not seqs:
        raise ValueError('No GOT-10k_Val_* sequences in ' + str(root))
    for seq in seqs:
        folder = seq / 'img' if (seq / 'img').is_dir() else seq
        frames = [p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        gt = (seq / 'groundtruth.txt').read_text().splitlines()
        if len(gt) != len(frames) or len(gt) < 2:
            raise ValueError('Full per-frame validation GT required: ' + str(seq))
        boxes = np.asarray([[float(v) for v in line.replace(',', ' ').split()] for line in gt])
        if boxes.shape != (len(frames), 4) or not np.isfinite(boxes).all() or (boxes[:, 2:] <= 0).any():
            raise ValueError('Invalid validation GT: ' + str(seq))
        cover = seq / 'cover.label'
        if cover.exists():
            values = np.asarray([float(v) for v in cover.read_text().split()])
            if len(values) != len(frames) or not np.isfinite(values).all():
                raise ValueError('Invalid cover.label: ' + str(seq))
    return root.resolve(), seqs


def worker(a):
    from collect_tracking import run
    cv2.setNumThreads(a.threads)
    if hasattr(cv2, 'ocl'):
        cv2.ocl.setUseOpenCL(False)
    options = SimpleNamespace(**vars(a), model_id='opencv_' + a.worker.lower(), device='cpu',
        fusion='not_applicable', comparison_group='classical', selection_rule='OpenCV defaults; no validation tuning',
        config=None, checkpoint=None, crop_method='full_frame', timing_mode='clean',
        capture_module=[], capture_frames=[], small_area=0.005, large_area=0.05,
        motion_low=0.2, motion_high=0.5, scale_log=math.log(1.2), lost_iou=0.1, lost_min_frames=5)
    run(options, backend=ClassicBackend(a.worker, a.seed, a.dataset_root, a.videos))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--dataset-root', type=Path, default=ROOT / 'my_got10k' / 'val')
    p.add_argument('--trackers', nargs='+', type=str.upper, choices=list(TRACKERS) + ['ALL'], default=['ALL'])
    p.add_argument('--list-trackers', action='store_true')
    p.add_argument('--videos', nargs='+')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--warmup-frames', type=int, default=0)
    p.add_argument('--sr-threshold', type=float, default=0.5)
    p.add_argument('--run-id', default='opencv_classic_01')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--worker', choices=list(TRACKERS), help=argparse.SUPPRESS)
    a = p.parse_args()
    available = inventory()
    if a.list_trackers:
        import json
        print(json.dumps(available, indent=2))
        return
    if not a.output or a.threads < 1 or a.warmup_frames < 0 or not 0 <= a.sr_threshold <= 1:
        p.error('Require --output, threads >= 1, warmup >= 0 and 0 <= sr-threshold <= 1')
    if not -(2 ** 31) <= a.seed < 2 ** 31:
        p.error('seed must be a signed 32-bit integer')
    if a.output.exists():
        raise FileExistsError(a.output)
    a.dataset_root, seqs = dataset_sequences(a.dataset_root, a.videos)
    if a.worker:
        worker(a)
        return
    selected = list(TRACKERS) if 'ALL' in a.trackers else list(dict.fromkeys(a.trackers))
    jobs = []
    for name in selected:
        if not available[name]['available']:
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', name,
               '--output', str(a.output.resolve() / 'runs' / ('opencv_' + name.lower())),
               '--dataset-root', str(a.dataset_root), '--threads', str(a.threads),
               '--seed', str(a.seed), '--warmup-frames', str(a.warmup_frames),
               '--sr-threshold', str(a.sr_threshold), '--run-id', a.run_id]
        if a.videos:
            cmd += ['--videos', *a.videos]
        jobs.append({'tracker': name, 'command': cmd})
    plan = {'dataset_root': str(a.dataset_root), 'sequences': [s.name for s in seqs],
            'inventory': available, 'selected': selected, 'jobs': jobs,
            'opencv': cv2.__version__, 'run_id': a.run_id}
    import json
    print(json.dumps(plan, indent=2))
    if not a.execute:
        return
    if not jobs:
        raise RuntimeError('No selected trackers available')
    a.output.mkdir(parents=True)
    (a.output / 'logs').mkdir()
    write_json(a.output / 'plan.json', plan)
    status = {name: {'status': 'pending' if available[name]['available'] else 'unavailable',
                     **available[name]} for name in selected}
    write_json(a.output / 'status.json', status)
    try:
        for job in jobs:
            name = job['tracker']
            status[name]['status'] = 'running'
            write_json(a.output / 'status.json', status)
            print('Running ' + name, flush=True)
            with (a.output / 'logs' / (name + '.log')).open('w') as log:
                result = subprocess.run(job['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status[name].update(status='success' if result.returncode == 0 else 'failed',
                                returncode=result.returncode)
            write_json(a.output / 'status.json', status)
    except KeyboardInterrupt:
        status[name]['status'] = 'interrupted'
        write_json(a.output / 'status.json', status)
        raise
    if any(item['status'] == 'failed' for item in status.values()):
        raise SystemExit(1)
    if 'ALL' not in a.trackers and any(item['status'] == 'unavailable' for item in status.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
