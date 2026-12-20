"""Check bounded ROI crop against current ONNX crop; report edge-case cost."""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np
from common import write_csv, write_json
from preprocessing_candidates import METHODS


def bounded_crop(image, pos, model_size, original_size, average):
    h, w = image.shape[:2]
    c = (original_size + 1) / 2
    x_min = int(np.floor(pos[0] - c + 0.5))
    y_min = int(np.floor(pos[1] - c + 0.5))
    x0, y0 = max(0, x_min), max(0, y_min)
    x1, y1 = min(w, x_min + original_size), min(h, y_min + original_size)
    patch = np.empty((original_size, original_size, 3), dtype=np.uint8)
    patch[:] = average
    if x1 > x0 and y1 > y0:
        patch[y0 - y_min:y1 - y_min, x0 - x_min:x1 - x_min] = image[y0:y1, x0:x1]
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size))
    return patch.transpose(2, 0, 1)[None].astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, nargs='+', required=True)
    p.add_argument('--model-size', type=int, default=255)
    p.add_argument('--original-size', type=int, default=400)
    p.add_argument('--original-sizes', type=int, nargs='+',
                   help='Sweep crop side lengths; overrides --original-size')
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--methods', nargs='+', choices=list(METHODS),
                   default=['legacy', 'legacy_uint8', 'roi_opencv', 'direct_remap'])
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    sizes = a.original_sizes or [a.original_size]
    if a.iterations < 1 or a.threads < 1 or a.model_size < 1 or any(s < 1 for s in sizes) or a.warmup < 0:
        p.error('Sizes, iterations and threads must be positive; warmup must be nonnegative')
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    cv2.setNumThreads(a.threads)
    rng = np.random.default_rng(a.seed)
    from bin.test_onnx_opencv import OpenCVDNNNanoTracker
    reference = OpenCVDNNNanoTracker.__new__(OpenCVDNNNanoTracker)
    rows = []
    for path in a.images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('Unreadable image ' + str(path))
        h, w = image.shape[:2]
        average = np.mean(image, axis=(0, 1))
        positions = {'center': (w / 2, h / 2), 'left': (1, h / 2),
                     'right': (w - 1, h / 2), 'top': (w / 2, 1),
                     'bottom': (w / 2, h - 1), 'corner': (1, 1),
                     'outside': (-10, -10)}
        for size in sizes:
            for label, pos in positions.items():
                inputs = (image, pos, a.model_size, size, average)
                expected = reference._get_subwindow(*inputs)
                methods = list(a.methods)
                rng.shuffle(methods)
                for name in methods:
                    fn = METHODS[name]
                    actual = fn(*inputs)
                    equal = np.array_equal(actual, expected)
                    difference = np.abs(actual - expected)
                    for _ in range(a.warmup):
                        fn(*inputs)
                    samples = []
                    for _ in range(a.iterations):
                        t = time.perf_counter_ns()
                        fn(*inputs)
                        samples.append((time.perf_counter_ns() - t) / 1e6)
                    rows.append({'image': str(path), 'position': label, 'original_size': size,
                        'model_size': a.model_size, 'method': name, 'equal': equal,
                        'requires_exact_parity': name != 'direct_remap',
                        'max_abs_difference': float(difference.max()),
                        'mean_abs_difference': float(difference.mean()),
                        'changed_values': int(np.count_nonzero(difference)),
                        'contiguous_nchw': bool(actual.flags.c_contiguous),
                        'median_ms': float(np.median(samples)), 'p95_ms': float(np.percentile(samples, 95))})
                    # Save failures before stopping so the device evidence survives.
                    write_csv(a.output / 'crop_parity.csv', rows)
                    if name != 'direct_remap' and not equal:
                        raise AssertionError('Exact crop mismatch: {} {} {} {}'.format(path, label, size, name))
    write_csv(a.output / 'crop_parity.csv', rows)
    write_json(a.output / 'summary.json', {'samples': len(rows),
        'all_exact_candidates_equal': all(r['equal'] for r in rows if r['requires_exact_parity']),
        'methods': a.methods, 'threads': a.threads, 'warmup': a.warmup, 'order_seed': a.seed,
        'approximate_method': 'direct_remap may change interpolation; not cleared for tracking',
        'note': 'Microbenchmark only; full tracker quality and FPS need separate runs. '
                'Candidates are not enabled in the tracking pipeline.'})


if __name__ == '__main__':
    main()
