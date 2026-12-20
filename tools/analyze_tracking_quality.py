"""Analyze saved GOT-10k boxes against ground truth; never runs inference.

See tools/TRACKING_QUALITY.md for definitions, cohort rules and CLI examples.
"""

import argparse
import ast
from collections import defaultdict
import configparser
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 2
DEFAULT_BINS = {
    'size_relative': [0, .001, .005, .02, .05, .15, 1, float('inf')],
    'area_pixels': [0, 256, 1024, 4096, 16384, 65536, 262144, float('inf')],
    'motion_frame_relative': [0, .001, .003, .01, .03, .1, .3, float('inf')],
    'motion_px': [0, 1, 3, 10, 30, 100, float('inf')],
    'area_change_ratio': [1, 1.02, 1.05, 1.1, 1.25, 1.5, 2, 3, 5, float('inf')],
    'aspect_change_ratio': [1, 1.01, 1.03, 1.1, 1.25, 1.5, 2, 3, float('inf')],
    'aspect_ratio': [0, .25, .5, 1, 2, 4, float('inf')],
    'visibility_code': [-.5, .5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, float('inf')],
    'absence': [-.5, .5, 1.5],
    'cut_by_image': [-.5, .5, 1.5],
    'sequence_frames': [0, 100, 200, 400, 800, 1600, float('inf')],
    'sequence_seconds': [0, 5, 10, 20, 40, 80, float('inf')],
    'progress': list(np.linspace(0, 1, 11)),
    'elapsed_frames': [0, 10, 25, 50, 100, 200, 400, 800, float('inf')],
    'elapsed_seconds': [0, 1, 3, 5, 10, 20, 40, 80, float('inf')],
    'previous_iou': [0, .1, .3, .5, .7, .9, 1],
    'previous_center_error_frame_relative': [0, .001, .003, .01, .03, .1, .3, 1, float('inf')],
    'prior_failure_streak': [-.5, .5, 1.5, 3.5, 9.5, 29.5, float('inf')],
    'center_error_frame_relative': [0, .001, .003, .01, .03, .1, .3, 1, float('inf')],
    'area_error_relative': [0, .05, .1, .25, .5, 1, 2, float('inf')],
    'aspect_error_relative': [0, .05, .1, .25, .5, 1, 2, float('inf')],
}
DIAGNOSTIC = {'previous_iou', 'previous_center_error_frame_relative', 'prior_failure_streak',
              'center_error_frame_relative', 'area_error_relative', 'aspect_error_relative'}
DEFAULT_MATRICES = [
    ('size_relative', 'motion_frame_relative'), ('size_relative', 'area_change_ratio'),
    ('motion_frame_relative', 'area_change_ratio'), ('area_change_ratio', 'aspect_change_ratio'),
    ('size_relative', 'visibility_code'), ('motion_frame_relative', 'visibility_code'),
    ('sequence_frames', 'progress'), ('elapsed_frames', 'previous_center_error_frame_relative'),
    ('center_error_frame_relative', 'area_error_relative'),
    ('area_error_relative', 'aspect_error_relative'),
]
ERRORS = ('center_error_px', 'center_error_frame_relative', 'width_error_relative',
          'height_error_relative', 'area_error_relative', 'aspect_error_relative')
FEATURE_LABELS = {
    'size_relative': 'Площадь объекта, % площади изображения',
    'area_pixels': 'Площадь объекта, пикс.²',
    'motion_frame_relative': 'Смещение центра за кадр, % диагонали изображения',
    'motion_px': 'Смещение центра за кадр разметки, пикс.',
    'area_change_ratio': 'Изменение площади объекта за кадр, раз',
    'aspect_change_ratio': 'Изменение отношения сторон за кадр, раз',
    'aspect_ratio': 'Отношение ширины к высоте, безразмерное',
    'visibility_code': 'Видимая часть объекта, %',
    'absence': 'Отсутствие объекта',
    'cut_by_image': 'Обрезание границей изображения',
    'sequence_frames': 'Длина последовательности, кадров разметки',
    'sequence_seconds': 'Продолжительность последовательности, с',
    'progress': 'Положение в последовательности, % её длительности',
    'elapsed_frames': 'Время после инициализации, кадров разметки',
    'elapsed_seconds': 'Время после инициализации, с',
    'previous_iou': 'IoU предыдущего оцениваемого кадра, %',
    'previous_center_error_frame_relative': 'Ошибка центра предыдущего кадра, % диагонали изображения',
    'prior_failure_streak': 'Предшествующая серия с низким IoU, кадров',
    'center_error_frame_relative': 'Ошибка центра, % диагонали изображения',
    'area_error_relative': 'Ошибка площади предсказанной рамки, % эталонной площади',
    'aspect_error_relative': 'Ошибка отношения сторон, % эталонного отношения',
}
PERCENT_FEATURES = {'size_relative', 'motion_frame_relative', 'progress', 'previous_iou',
                    'previous_center_error_frame_relative', 'center_error_frame_relative',
                    'area_error_relative', 'aspect_error_relative'}
INTEGER_FEATURES = {'sequence_frames', 'elapsed_frames', 'prior_failure_streak',
                    'visibility_code', 'absence', 'cut_by_image'}
VISIBILITY_LABELS = {
    0: '0%', 1: '(0; 15]%', 2: '(15; 30]%',
    3: '(30; 45]%', 4: '(45; 60]%', 5: '(60; 75]%',
    6: '(75; 90]%', 7: '(90; 100)%', 8: '100%',
}
FEATURE_NOTES = {
    'size_relative': '1% означает: эталонная рамка занимает 1% площади изображения.',
    'area_pixels': 'Площадь эталонной рамки S = w × h, в квадратных пикселях.',
    'motion_frame_relative': 'Расстояние между эталонными центрами соседних кадров / диагональ изображения; 1% — сотая часть диагонали.',
    'motion_px': 'Расстояние между эталонными центрами на соседних кадрах разметки; это не пиксели в секунду.',
    'area_change_ratio': 'max(Sₜ, Sₜ₋₁) / min(Sₜ, Sₜ₋₁). 1 — площадь не изменилась; 2 — площадь увеличилась или уменьшилась вдвое.',
    'aspect_change_ratio': 'max(rₜ, rₜ₋₁) / min(rₜ, rₜ₋₁), где r = w/h. 2 — отношение сторон изменилось вдвое.',
    'aspect_ratio': 'w/h: 1 — квадрат; 2 — ширина вдвое больше высоты; 0,5 — высота вдвое больше ширины.',
    'visibility_code': 'Приблизительная видимая доля самого объекта: 0%; (0; 15]%; (15; 30]%; '
                       '(30; 45]%; (45; 60]%; (60; 75]%; (75; 90]%; (90; 100)%; 100%. '
                       'Перекрытие и обрезание кадром уменьшают видимость. '
                       '0% означает, что объект не виден; 100% — виден полностью. '
                       'Кадры с нулевой видимостью исключены из AO.',
    'absence': 'Дискретный признак разметки: 0 — отсутствие не отмечено; 1 — объект отсутствует.',
    'cut_by_image': 'Дискретный признак разметки: 1 — объект обрезан границей изображения.',
    'sequence_frames': 'Число аннотированных кадров во всём видео, включая кадр инициализации.',
    'sequence_seconds': 'Время между первым и последним кадром: (N−1) / частота разметки.',
    'progress': '0% — начало видео; 100% — последний кадр. Кадр инициализации исключён из AO.',
    'elapsed_frames': 'Номер кадра относительно инициализации; кадр 0 исключён из AO.',
    'elapsed_seconds': 'Число кадров с начала / частота разметки, а не частота исходного видео.',
    'previous_iou': 'IoU = пересечение / объединение рамок: 100% — полное совпадение; 0% — нет пересечения.',
    'previous_center_error_frame_relative': 'Расстояние между центрами предсказания и GT на предыдущем оцениваемом кадре / диагональ изображения.',
    'prior_failure_streak': 'Число подряд идущих оцениваемых кадров с низким IoU строго до текущего кадра.',
    'center_error_frame_relative': 'Расстояние между центрами предсказания и GT / диагональ изображения; на рисунке в процентах.',
    'area_error_relative': '|Sпред − Sэт| / Sэт. 0% — площади равны; 100% — абсолютная ошибка равна эталонной площади.',
    'aspect_error_relative': '|(wпред/hпред) / (wэт/hэт) − 1|. Выявляет ошибки формы при одинаковой площади.',
}

MODEL_LABELS = {
    'baseline': 'Базовая модель', 'baseline_d2': 'Базовая модель D2',
    'asym': 'AsymNanoTrack', 'multiban2': 'MultiBAN-2', 'multiban_lite': 'MultiBAN-Lite',
    'et': 'ET-голова', 'head_se': 'SE-голова', 'head_se_legacy': 'SE-голова (ранняя версия)',
    'coordatt': 'Координатное внимание', 'coordatt_residual': 'Остаточное координатное внимание',
    'msf_neck': 'Многомасштабное объединение признаков',
    'backbone_large_s16': 'Большая базовая сеть, шаг 16', 'original_v3': 'Исходный NanoTrack V3',
}


def display_value(feature, value):
    """Change display units only; source values, bin membership and AO stay intact."""
    if feature in PERCENT_FEATURES:
        return value * 100
    return value


def display_bin_labels(feature, edges):
    labels = []
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        closed = index == len(edges) - 2
        if feature in INTEGER_FEATURES:
            first = max(0, int(np.ceil(lo))) if np.isfinite(lo) else 0
            last = int(np.floor(hi) if closed else np.ceil(hi) - 1) if np.isfinite(hi) else None
            if last == first:
                label = str(first)
                if feature in {'absence', 'cut_by_image'} and first in (0, 1):
                    label = 'Нет' if first == 0 else 'Да'
                elif feature == 'visibility_code':
                    label = VISIBILITY_LABELS.get(first, 'Неизвестно')
            elif last is None:
                label = 'Неизвестно' if feature == 'visibility_code' else '≥ {}'.format(first)
            elif last < first:
                label = 'Нет целых значений'
            else:
                label = '{}–{}'.format(first, last)
        else:
            lower, upper = display_value(feature, lo), display_value(feature, hi)
            label = '[{:.4g}; {:.4g}{}'.format(lower, upper, ']' if closed else ')')
            label = label.replace('inf', '∞').replace('.', ',')
        labels.append(label)
    return labels + ['Нет данных']



def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def receipt(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_boxes(path):
    rows = [[float(v) for v in re.split(r'[,\s]+', line.strip())]
            for line in Path(path).read_text().splitlines() if line.strip()]
    result = np.asarray(rows, dtype=float)
    if result.ndim != 2 or result.shape[1] != 4 or not np.isfinite(result).all():
        raise ValueError('Expected finite N x 4 boxes: ' + str(path))
    return result


def load_sequence(directory):
    """GT-only features; no use of a tracker's predictions or saved valid flags."""
    gt_path = directory / 'groundtruth.txt'
    gt = read_boxes(gt_path)
    n = len(gt)
    if n < 2:
        raise ValueError('Need at least two annotated frames: ' + str(directory))
    sources = [receipt(gt_path)]
    labels = {}
    for name in ('cover', 'absence', 'cut_by_image'):
        path = directory / (name + '.label')
        if path.exists():
            values = np.loadtxt(path, dtype=float, ndmin=1)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError('Label length/nonfinite values: ' + str(path))
            if np.any(values != np.floor(values)) or np.any(values < 0):
                raise ValueError('Expected nonnegative integer labels: ' + str(path))
            if name != 'cover' and np.any(values > 1):
                raise ValueError('Expected binary labels: ' + str(path))
            labels[name] = values
            sources.append(receipt(path))
        else:
            labels[name] = np.full(n, np.nan)
    meta_path = directory / 'meta_info.ini'
    meta = configparser.ConfigParser()
    if meta_path.exists():
        meta.read(meta_path)
        sources.append(receipt(meta_path))
    info = meta['METAINFO'] if meta.has_section('METAINFO') else {}
    resolution = info.get('resolution')
    if resolution:
        width, height = ast.literal_eval(resolution)
    else:
        from PIL import Image
        folder = directory / 'img' if (directory / 'img').is_dir() else directory
        first = next(iter(sorted(p for p in folder.iterdir()
                                if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})), None)
        if first is None:
            raise ValueError('No resolution metadata or image: ' + str(directory))
        with Image.open(first) as image:
            width, height = image.size
        sources.append(receipt(first))
    if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
        raise ValueError('Invalid resolution: ' + str(directory))
    rate = re.fullmatch(r'\s*([\d.]+)\s*(?:Hz|fps)?\s*', info.get('anno_fps', ''), re.I)
    fps = float(rate[1]) if rate else float('nan')
    if np.isfinite(fps) and fps <= 0:
        raise ValueError('Invalid annotation FPS: ' + str(meta_path))
    valid = (gt[:, 2:] > 0).all(axis=1)
    visible = np.isnan(labels['cover']) | (labels['cover'] > 0)
    area = np.where(valid, gt[:, 2] * gt[:, 3], np.nan)
    aspect = np.divide(gt[:, 2], gt[:, 3], out=np.full(n, np.nan), where=valid)
    center = gt[:, :2] + gt[:, 2:] / 2
    transition = valid[1:] & valid[:-1] & visible[1:] & visible[:-1]
    motion_px = np.full(n, np.nan)
    motion = np.full(n, np.nan)
    scale = np.full(n, np.nan)
    ratio = np.full(n, np.nan)
    ix = np.flatnonzero(transition) + 1
    motion_px[ix] = np.linalg.norm(center[ix] - center[ix - 1], axis=1)
    motion[ix] = motion_px[ix] / np.hypot(width, height)
    scale[ix] = np.maximum(area[ix], area[ix - 1]) / np.minimum(area[ix], area[ix - 1])
    ratio[ix] = np.maximum(aspect[ix], aspect[ix - 1]) / np.minimum(aspect[ix], aspect[ix - 1])
    signed_area_change = np.full(n, np.nan)
    signed_area_change[ix] = (area[ix] - area[ix - 1]) / area[ix - 1]
    frame = np.arange(n)
    values = dict(frame=frame, gt_valid=valid, visible=visible,
                  size_relative=area / (width * height), area_pixels=area, motion_px=motion_px,
                  motion_frame_relative=motion, area_change_ratio=scale,
                  area_change_signed=signed_area_change,
                  aspect_change_ratio=ratio, aspect_ratio=aspect,
                  visibility_code=labels['cover'], absence=labels['absence'],
                  cut_by_image=labels['cut_by_image'],
                  sequence_frames=np.full(n, n),
                  sequence_seconds=np.full(n, (n - 1) / fps),
                  progress=frame / (n - 1), elapsed_frames=frame,
                  elapsed_seconds=frame / fps)
    return dict(name=directory.name, gt=gt, values=values, width=width, height=height,
                fps=fps, sources=sources,
                missing_labels=[k for k, v in labels.items() if np.isnan(v).all()])


def overlap(gt, pred, width, height, mode):
    """Match bundled GOT-10k rect_iou clipping, using copies to protect inputs."""
    gt, pred = gt.copy(), pred.copy()
    if mode == 'got10k':
        for boxes in (gt, pred):
            boxes[:, 0] = np.clip(boxes[:, 0], 0, width)
            boxes[:, 1] = np.clip(boxes[:, 1], 0, height)
            boxes[:, 2] = np.clip(boxes[:, 2], 0, width - boxes[:, 0])
            boxes[:, 3] = np.clip(boxes[:, 3], 0, height - boxes[:, 1])
    intersection = np.maximum(0, np.minimum(gt[:, :2] + gt[:, 2:], pred[:, :2] + pred[:, 2:])
                              - np.maximum(gt[:, :2], pred[:, :2])).prod(axis=1)
    union = gt[:, 2:].prod(axis=1) + pred[:, 2:].prod(axis=1) - intersection
    return np.clip(intersection / (union + np.finfo(float).eps), 0, 1)


def frame_metrics(sequence, pred, mode='got10k', loss_iou=.1, window=20):
    gt = sequence['gt']
    n = len(gt)
    if pred.shape != gt.shape or not np.isfinite(pred).all() or (pred[:, 2:] <= 0).any():
        raise ValueError('Prediction shape/nonfinite/nonpositive sizes: ' + sequence['name'])
    data = {k: v.copy() for k, v in sequence['values'].items()}
    eligible = data['gt_valid'] & data['visible'] & (data['frame'] > 0)
    iou = overlap(gt, pred, sequence['width'], sequence['height'], mode)
    iou[~data['gt_valid']] = np.nan
    valid = data['gt_valid']
    delta = pred[:, :2] + pred[:, 2:] / 2 - (gt[:, :2] + gt[:, 2:] / 2)
    center = np.linalg.norm(delta, axis=1)
    center[~valid] = np.nan
    normalized = center / np.hypot(sequence['width'], sequence['height'])
    relative_wh = np.full((n, 2), np.nan)
    relative_wh[valid] = pred[valid, 2:] / gt[valid, 2:] - 1
    pred_area = pred[:, 2:].prod(axis=1)
    signed_area_error = np.full(n, np.nan)
    signed_area_error[valid] = pred_area[valid] / gt[valid, 2:].prod(axis=1) - 1
    aspect_error = np.full(n, np.nan)
    aspect_error[valid] = np.abs((pred[valid, 2] / pred[valid, 3]) / (gt[valid, 2] / gt[valid, 3]) - 1)
    data.update(iou=iou, eligible=eligible, center_error_px=center,
                center_error_frame_relative=normalized,
                center_x_relative=np.divide(delta[:, 0], gt[:, 2], out=np.full(n, np.nan), where=valid),
                center_y_relative=np.divide(delta[:, 1], gt[:, 3], out=np.full(n, np.nan), where=valid),
                width_error_signed=relative_wh[:, 0], height_error_signed=relative_wh[:, 1],
                width_error_relative=np.abs(relative_wh[:, 0]), height_error_relative=np.abs(relative_wh[:, 1]),
                pred_area_pixels=pred_area, area_error_signed=signed_area_error,
                area_error_relative=np.abs(signed_area_error), aspect_error_relative=aspect_error)
    for name, values in (('previous_iou', iou), ('previous_center_error_frame_relative', normalized)):
        previous = np.full(n, np.nan)
        previous[1:] = np.where(eligible[:-1], values[:-1], np.nan)
        data[name] = previous
    # Past-only features: frame t must never see its own or future errors.
    loss = eligible & (iou < loss_iou)
    prior_streak = np.zeros(n, dtype=int)
    cumulative = np.full(n, np.nan)
    prior_mean = np.full(n, np.nan)
    rolling = np.full(n, np.nan)
    count, total, streak = 0, 0., 0
    for t in range(n):
        prior_streak[t] = streak
        if count:
            prior_mean[t] = total / count
        lo = max(1, t - window + 1)
        selected = eligible[lo:t + 1]
        if selected.any():
            rolling[t] = iou[lo:t + 1][selected].mean()
        if eligible[t]:
            total += iou[t]
            count += 1
            cumulative[t] = total / count
        streak = streak + 1 if loss[t] else 0
    data.update(prior_failure_streak=prior_streak, prior_mean_iou=prior_mean,
                cumulative_ao=cumulative, rolling_ao=rolling)
    for k, axis in enumerate('xywh'):
        data['gt_' + axis] = gt[:, k]
        data['pred_' + axis] = pred[:, k]
    return data


def load_predictions(path, sequences):
    """Require a complete, unique (sequence, zero-based frame) cohort."""
    path = Path(path)
    if path.is_dir() and (path / 'per_frame.csv').exists():
        path = path / 'per_frame.csv'
    sources, metadata = [], {}
    if path.suffix == '.csv':
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        sources.append(receipt(path))
        for key in ('model_id', 'checkpoint_id', 'dataset', 'split', 'run_id', 'crop_method'):
            identities = {r[key] for r in rows if r.get(key)}
            if len(identities) > 1:
                raise ValueError('Mixed {} identities in {}; supply one run'.format(key, path))
            if identities:
                metadata[key] = identities.pop()
        manifest = path.parent / 'manifest.json'
        if manifest.exists():
            metadata['manifest'] = json.loads(manifest.read_text())
            sources.append(receipt(manifest))
        groups = defaultdict(dict)
        for row in rows:
            if row['sequence'] not in sequences:
                continue
            frame = int(row['frame'])
            if frame in groups[row['sequence']]:
                raise ValueError('Duplicate sequence/frame in ' + str(path))
            groups[row['sequence']][frame] = row
        predictions = {}
        for name, seq in sequences.items():
            group = groups[name]
            if set(group) != set(range(len(seq['gt']))):
                raise ValueError('Missing/extra frames in {}: {}'.format(path, name))
            selected = [group[i] for i in range(len(group))]
            predictions[name] = np.asarray([[float(r['pred_' + c]) for c in 'xywh'] for r in selected])
            if all('gt_' + c in selected[0] for c in 'xywh'):
                saved_gt = np.asarray([[float(r['gt_' + c]) for c in 'xywh'] for r in selected])
                if not np.allclose(saved_gt, seq['gt'], rtol=0, atol=1e-3):
                    raise ValueError('Saved GT differs from dataset: ' + name)
    elif path.is_dir():
        predictions = {}
        for name in sequences:
            source = path / name / (name + '_001.txt')
            predictions[name] = read_boxes(source)
            sources.append(receipt(source))
        metadata['repetition'] = '001; no averaging across repetitions'
    else:
        raise ValueError('Expected per_frame.csv or GOT-10k tracker result directory: ' + str(path))
    return predictions, sources, metadata


def bin_values(values, edges):
    edges = np.asarray(edges, dtype=float)
    if len(edges) < 2 or np.isnan(edges).any() or np.any(np.diff(edges) <= 0):
        raise ValueError('Bin edges must strictly increase')
    codes = np.searchsorted(edges, values, side='right') - 1
    codes[values == edges[-1]] = len(edges) - 2
    unknown = ~np.isfinite(values) | (values < edges[0]) | (values > edges[-1])
    codes[unknown] = len(edges) - 1
    labels = ['[{:g}, {:g})'.format(a, b) for a, b in zip(edges[:-1], edges[1:])]
    # Keep interval notation correct for the closed final bin.
    labels[-1] = '[{:g}, {:g}]'.format(edges[-2], edges[-1])
    return codes, labels + ['missing/out-of-range']


def cluster_interval(sums, counts, resamples, rng):
    """Percentile 95% CI for a pooled mean; resample contributing sequences."""
    keep = counts > 0
    sums, counts = sums[keep], counts[keep]
    if not resamples or len(counts) < 2:
        return np.nan, np.nan
    # Bound temporary memory even for large datasets / bootstrap requests.
    estimates = []
    for start in range(0, resamples, 256):
        ids = rng.integers(len(counts), size=(min(256, resamples - start), len(counts)))
        estimates.extend((sums[ids].sum(axis=1) / counts[ids].sum(axis=1)).tolist())
    return tuple(np.quantile(estimates, [.025, .975]))


def aggregate(data, mask, sequence_ids, n_sequences, args, rng, difference=None):
    selected = mask & data['eligible']
    counts = np.bincount(sequence_ids[selected], minlength=n_sequences)
    iou = data['iou'] if difference is None else difference
    sums = np.bincount(sequence_ids[selected], weights=iou[selected], minlength=n_sequences)
    populated = counts > 0
    low, high = cluster_interval(sums, counts, args.bootstrap, rng)
    n = int(selected.sum())
    row = dict(frames_total=int(mask.sum()), frames=n, sequences=int(populated.sum()),
               supported=n >= args.min_frames and populated.sum() >= args.min_sequences,
               ao=float(iou[selected].mean()) if n else np.nan,
               ao_sequence_mean=float(np.mean(sums[populated] / counts[populated])) if n else np.nan,
               ao_ci_low=low, ao_ci_high=high)
    if difference is None:
        row['sr'] = float(np.mean(data['iou'][selected] > args.sr_threshold)) if n else np.nan
        for metric in ERRORS:
            row[metric + '_mean'] = float(data[metric][selected].mean()) if n else np.nan
        for metric in ('center_error_px', 'center_error_frame_relative', 'area_error_relative'):
            row[metric + '_p95'] = float(np.quantile(data[metric][selected], .95)) if n else np.nan
    return row


def sequence_diagnostics(name, data, args):
    valid = data['eligible']
    early = valid & (data['progress'] <= .2)
    late = valid & (data['progress'] >= .8)
    x, y = data['progress'][valid], data['iou'][valid]
    slope = float(np.polyfit(x, y, 1)[0]) if len(y) >= 2 and np.ptp(x) else np.nan
    mean = lambda mask: float(data['iou'][mask].mean()) if mask.any() else np.nan
    low = valid & (data['iou'] < args.loss_iou)
    episodes = []
    t = 1
    while t < len(low):
        if not low[t]:
            t += 1
            continue
        start = t
        while t < len(low) and low[t]:
            t += 1
        if t - start >= args.loss_frames:
            recovery = np.flatnonzero(valid[t:] & (data['iou'][t:] > args.sr_threshold))
            recovered = int(t + recovery[0]) if len(recovery) else None
            episodes.append(dict(sequence=name, start_frame=start, end_frame=t - 1,
                                 length=t - start, recovery_frame=recovered,
                                 recovery_delay=(recovered - start) if recovered is not None else None))
    row = dict(sequence=name, frames_total=len(valid), frames=int(valid.sum()),
               ao=mean(valid), sr=float(np.mean(data['iou'][valid] > args.sr_threshold)) if valid.any() else np.nan,
               early_frames=int(early.sum()), late_frames=int(late.sum()),
               early_ao=mean(early), late_ao=mean(late), late_minus_early_ao=mean(late) - mean(early),
               iou_slope_per_progress=slope, failure_episodes=len(episodes),
               first_sustained_failure=episodes[0]['start_frame'] if episodes else None,
               max_failure_length=max((e['length'] for e in episodes), default=0))
    return row, episodes


def safe_name(value):
    result = re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('.')
    if not result:
        raise ValueError('Empty/unsafe model label')
    return result


def plot_outputs(output, slices, matrices, labels, args):
    import textwrap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams['font.family'] = 'DejaVu Sans'
    ao_format = FuncFormatter(lambda value, position: '{:g}'.format(100 * value).replace('.', ','))
    shown_labels = {key: display_bin_labels(key, edges) for key, edges in args.bins.items()}
    folder = output / 'figures'
    previous_path = output / 'rendering.json'
    previous = json.loads(previous_path.read_text()).get('figures', []) if previous_path.exists() else []
    directories = {'ao': folder / '01_AO', 'diagnostic_ao': folder / '02_Диагностика_AO',
                   'sample_support': folder / '03_Количество_кадров'}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    descriptions = folder / 'Описания'
    descriptions.mkdir(exist_ok=True)
    description_paths = {}
    generated = []
    minimum_frames = args.min_frames
    minimum_sequences = args.min_sequences

    def save(fig, name, kind):
        path = directories[kind] / name
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        generated.append(dict(kind=kind, description=str(description_paths.pop(id(fig)).resolve()),
                              **receipt(path)))

    def describe_plot(fig, features, kind, curve=False):
        title = 'Количество данных для оценки' if kind == 'sample_support' else 'Качество сопровождения AO'
        if kind == 'sample_support':
            lines = ['Это вспомогательная матрица количества данных, а не качества.',
                     'В ячейке сверху — число оцениваемых кадров (шт.), снизу — число видео (шт.).']
        else:
            lines = ['AO (%) = 100 × средний IoU по оцениваемым кадрам.',
                     '100% — полное совпадение рамок, 0% — отсутствие пересечения.']
            if curve:
                lines.append('Полупрозрачная полоса — 95%-й доверительный интервал AO; bootstrap выполняется по целым видео.')
            lines.append('Серые ячейки / пропуски кривой: менее {} кадров или {} видео.'.format(
                minimum_frames, minimum_sequences))
        for axis, feature in zip(('X', 'Y'), features):
            lines.extend(['', '## Ось ' + axis + ': ' + FEATURE_LABELS[feature], FEATURE_NOTES[feature]])
        if kind == 'diagnostic_ao':
            lines.extend(['', '## Интерпретация',
                          'Это диагностика ошибок: связь с AO не означает независимую причину ухудшения качества.'])
        lines.extend(['', '## Оценка и пропуски',
                      'Кадр инициализации и кадры с нулевой видимостью исключены из AO.',
                      '«Нет данных» означает неизвестный признак или значение вне заданных границ.',
                      'Интервалы [a; b) включают a и исключают b; последний численный интервал закрыт.',
                      'Целочисленные интервалы подписаны включительно, например 10–24 кадра.',
                      'Статистика описывает эту validation-выборку; подбор весов и параметров был выполнен на ней же.'])
        filename = kind + '__' + ('curve__' if curve else 'matrix__') + '__'.join(features) + '.md'
        path = descriptions / filename
        path.write_text('# ' + title + '\n\n' + '\n\n'.join(lines) + '\n')
        description_paths[id(fig)] = path
        fig.tight_layout(rect=(0, 0, 1, .94))

    for feature in args.bins:
        kind = 'diagnostic_ao' if feature in DIAGNOSTIC else 'ao'
        fig, ax = plt.subplots(figsize=(max(10, len(labels[feature]) * .9), 5.5))
        for model_index, model in enumerate(sorted({row['model'] for row in slices})):
            rows = [r for r in slices if r['model'] == model and r['feature'] == feature]
            if any(r['supported'] for r in rows):
                x = [r['bin'] for r in rows]
                y = [r['ao'] if r['supported'] else np.nan for r in rows]
                ax.plot(x, y, marker=('o', 's', '^', 'D')[model_index % 4],
                        linestyle=('-', '--', '-.', ':')[model_index % 4],
                        label=MODEL_LABELS.get(model, model))
                low = np.array([r['ao_ci_low'] if r['supported'] else np.nan for r in rows])
                high = np.array([r['ao_ci_high'] if r['supported'] else np.nan for r in rows])
                ax.fill_between(x, low, high, alpha=.12)
        used = [i for i in range(len(labels[feature]))
                if i < len(labels[feature]) - 1 or any(
                    r['feature'] == feature and r['bin'] == i and r['frames_total'] for r in slices)]
        ax.set(xticks=used, xticklabels=[shown_labels[feature][i] for i in used],
               ylabel='AO — средний IoU, %', ylim=(0, 1),
               xlabel=textwrap.fill(FEATURE_LABELS[feature], 70))
        fig.suptitle('Диагностика качества: AO, %' if kind == 'diagnostic_ao'
                     else 'Качество сопровождения: AO, %', fontsize=14)
        ax.yaxis.set_major_formatter(ao_format)
        ax.set_xlim(-.5, max(used) + .5)
        ax.tick_params(axis='x', rotation=40)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=9)
        describe_plot(fig, (feature,), kind, curve=True)
        save(fig, feature + '.png', kind)

    models = sorted({r['model'] for r in matrices})
    grouped = {(model, x, y): [r for r in matrices
                             if r['model'] == model and r['x_feature'] == x and r['y_feature'] == y]
               for model in models for x, y in args.matrices}
    common_support = set()
    for x, y in args.matrices:
        if x in DIAGNOSTIC or y in DIAGNOSTIC:
            continue
        signatures = {tuple((r['x_bin'], r['y_bin'], r['frames'], r['sequences'])
                            for r in sorted(grouped[model, x, y], key=lambda r: (r['x_bin'], r['y_bin'])))
                      for model in models}
        if len(signatures) == 1:
            common_support.add((x, y))

    def matrix_axes(ax, x, y):
        ax.set(xticks=range(len(labels[x])), yticks=range(len(labels[y])),
               xticklabels=shown_labels[x], yticklabels=shown_labels[y],
               xlabel=textwrap.fill(FEATURE_LABELS[x], 60),
               ylabel=textwrap.fill(FEATURE_LABELS[y], 48))
        ax.tick_params(axis='x', rotation=45)

    for model in models:
        for x, y in args.matrices:
            rows = grouped[model, x, y]
            nx, ny = len(labels[x]), len(labels[y])
            values, counts = np.full((ny, nx), np.nan), np.zeros((ny, nx), int)
            for row in rows:
                counts[row['y_bin'], row['x_bin']] = row['frames']
                if row['supported']:
                    values[row['y_bin'], row['x_bin']] = row['ao']
            kind = 'diagnostic_ao' if x in DIAGNOSTIC or y in DIAGNOSTIC else 'ao'
            fig, ax = plt.subplots(figsize=(max(10, nx * .95), max(7, ny * .65)))
            cmap = plt.get_cmap('viridis').copy()
            cmap.set_bad('#dddddd')
            im = ax.imshow(values, origin='lower', vmin=0, vmax=1, aspect='auto', cmap=cmap)
            fig.colorbar(im, ax=ax, label='AO — средний IoU, %', format=ao_format)
            for row in rows:
                if row['supported']:
                    ax.text(row['x_bin'], row['y_bin'], '{:.1f}'.format(100 * row['ao']).replace('.', ','),
                            ha='center', va='center', color='white' if row['ao'] < .5 else 'black', fontsize=9)
            matrix_axes(ax, x, y)
            title = 'Диагностика AO, %' if kind == 'diagnostic_ao' else 'Матрица качества AO, %'
            fig.suptitle(MODEL_LABELS.get(model, model) + ': ' + title, fontsize=14)
            describe_plot(fig, (x, y), kind)
            save(fig, safe_name(model) + '__' + x + '__' + y + '.png', kind)

            # The GT cohort is shared. Emit one support plot, rather than four
            # identical copies, when both axes are independent of predictions.
            if (x, y) in common_support and model != models[0]:
                continue
            fig, ax = plt.subplots(figsize=(max(10, nx * .95), max(7, ny * .65)))
            support = ax.imshow(counts, origin='lower', aspect='auto', cmap='Greys')
            count_format = FuncFormatter(lambda value, position: '{:,.0f}'.format(value).replace(',', ' '))
            fig.colorbar(support, ax=ax, label='Количество оцениваемых кадров, шт.', format=count_format)
            for row in rows:
                if row['frames']:
                    ax.text(row['x_bin'], row['y_bin'], '{}\n{}'.format(row['frames'], row['sequences']),
                            ha='center', va='center', fontsize=9,
                            color='white' if row['frames'] > counts.max() * .5 else 'black')
            matrix_axes(ax, x, y)
            shared = (x, y) in common_support
            subtitle = 'Общая выборка всех моделей' if shared else MODEL_LABELS.get(model, model)
            fig.suptitle('КОЛИЧЕСТВО ДАННЫХ — НЕ AO\n' + subtitle, fontsize=14)
            describe_plot(fig, (x, y), 'sample_support')
            prefix = 'all_models' if shared else safe_name(model)
            save(fig, prefix + '__' + x + '__' + y + '.png', 'sample_support')

    # Replace only unchanged files owned by the previous renderer, after every
    # new plot has been saved. User-added/edited images are left alone.
    current_paths = {item['path'] for item in generated}
    for item in previous:
        path = Path(item['path'])
        if (str(path.resolve()) not in current_paths and path.is_file() and not path.is_symlink()
                and path.resolve().is_relative_to(folder.resolve()) and sha256(path) == item['sha256']):
            path.unlink()
    (folder / 'README.md').write_text('''# Графики качества сопровождения: площади и относительные ошибки

**01_AO/** — основные графики AO по параметрам сцены.
**02_Диагностика_AO/** — AO в зависимости от ошибок самого трекера.
**03_Количество_кадров/** — отдельные служебные матрицы числа кадров и видео.
**Описания/** — отдельные Markdown-файлы для каждого типа кривой и каждой пары
осей матрицы, отдельно для AO и количества данных.

На PNG оставлены заголовки, оси с единицами, легенды и значения в ячейках.
Тексты методики и интерпретации вынесены в файлы описаний. Связь каждой картинки
с её описанием записана в rendering.json.

AO — в процентах среднего IoU. Видимость — только в диапазонах процентов,
без кодов. Площадь — в пикс.² и процентах площади изображения. Изменение площади
и отношения сторон — обычная кратность max/min, без логарифмов. Ошибки площадей,
ширины/высоты и отношения сторон — относительные ошибки в процентах; ошибка
центра — в пикселях и процентах диагонали изображения.

Это версия методики 2. Общие AO/SR используют прежний протокол, но группировки
и ошибки пересчитаны; их нельзя смешивать с таблицами версии 1.
''')

    rendering = dict(script=receipt(Path(__file__)), dpi=args.dpi, language='ru',
                     matplotlib=matplotlib.__version__, schema_version=SCHEMA_VERSION, ao_display='percent; 100 times stored AO',
                     feature_labels=FEATURE_LABELS, feature_notes=FEATURE_NOTES,
                     percent_features=sorted(PERCENT_FEATURES),
                     descriptions=[receipt(path) for path in sorted(descriptions.glob('*.md'))],
                     table_sources=[receipt(output / name) for name in ('slices.csv', 'matrices.csv')],
                     figures=generated)
    (output / 'rendering.json').write_text(json.dumps(rendering, indent=2, ensure_ascii=False) + '\n')


def replot(output, dpi):
    """Render saved estimates only; preserve the original analysis provenance."""
    from types import SimpleNamespace
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('This analysis uses an earlier metric schema; recalculate into a new --output directory before replotting')
    bins = {key: [float(v) for v in values] for key, values in manifest['bins'].items()}
    tables = []
    for filename, indices in [('slices.csv', ('bin',)), ('matrices.csv', ('x_bin', 'y_bin'))]:
        with (output / filename).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row['supported'] = row['supported'] == 'True'
            for key in indices + ('frames_total', 'frames', 'sequences'):
                row[key] = int(row[key])
            for key in ('ao', 'ao_ci_low', 'ao_ci_high'):
                row[key] = float(row[key])
        tables.append(rows)
    labels = {key: bin_values(np.array([np.nan]), edges)[1] for key, edges in bins.items()}
    args = SimpleNamespace(bins=bins, matrices=manifest['matrix_pairs'], dpi=dpi,
                           min_frames=manifest['support']['min_frames'],
                           min_sequences=manifest['support']['min_sequences'])
    plot_outputs(output, tables[0], tables[1], labels, args)
    print('Updated figures in ' + str(output / 'figures'), flush=True)


def resolve_runs(args):
    runs = []
    receipts = []
    for item in args.run:
        label, separator, path = item.partition('=')
        if not separator or not label:
            raise ValueError('--run expects LABEL=PATH')
        runs.append((label, Path(path), {}))
    if args.paper_suite:
        status_path = args.paper_suite / 'status.json'
        status = json.loads(status_path.read_text()).get('jobs', {}) if status_path.exists() else {}
        if status_path.exists():
            receipts.append(receipt(status_path))
        for path in sorted(args.paper_suite.glob('models/*/tracking/per_frame.csv')):
            label = path.parent.parent.name
            job = status.get(label + '/tracking/learned', {})
            runs.append((label, path, {'suite_tracking_status': job.get('status', 'unknown')}))
    if args.tail_best:
        import yaml
        summary_path = args.tail_best / 'suite_summary.json'
        manifest_path = args.tail_best / 'manifest.yaml'
        summary = json.loads(summary_path.read_text())
        manifest = yaml.safe_load(manifest_path.read_text())
        receipts.extend([receipt(summary_path), receipt(manifest_path)])
        configs = {item['LABEL']: item for item in manifest['MODELS']}
        for item in summary['models']:
            if item['status'] != 'completed' or item['best'] is None:
                raise ValueError('Incomplete tail model: ' + item['label'])
            config = configs[item['label']]
            runs.append((item['label'], args.tail_best / 'results' / 'GOT-10k' / item['best']['tracker_name'],
                         dict(selection=item['best'], checkpoint=config['CHECKPOINT'],
                              config=config['CONFIG'], selection_on_validation=True)))
    if args.only:
        runs = [r for r in runs if r[0] in args.only]
        missing = set(args.only) - {r[0] for r in runs}
        if missing:
            raise ValueError('Missing --only models: ' + ', '.join(sorted(missing)))
    if not runs or len({r[0] for r in runs}) != len(runs):
        raise ValueError('Supply at least one run and unique model labels')
    if len({safe_name(r[0]) for r in runs}) != len(runs):
        raise ValueError('Model labels collide as filenames')
    if args.baseline and args.baseline not in {r[0] for r in runs}:
        raise ValueError('Baseline is not among selected runs')
    for label, path, extra in runs:
        if extra.get('suite_tracking_status', 'success') not in ('success', 'unknown'):
            raise ValueError('Selected suite tracking job is not successful: ' + label)
    return runs, receipts


def run_analysis(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    runs, selection_sources = resolve_runs(args)
    dataset = args.dataset_root
    if (dataset / 'val').is_dir():
        dataset = dataset / 'val'
    directories = {p.name: p for p in sorted(dataset.iterdir())
                   if p.is_dir() and (p / 'groundtruth.txt').exists()}
    names = sorted(args.sequences or directories)
    if not names or len(set(names)) != len(names) or set(names) - directories.keys():
        raise ValueError('Empty, duplicate or unknown sequence selection')
    sequences = {name: load_sequence(directories[name]) for name in names}
    sequence_ids = np.concatenate([np.full(len(s['gt']), i, dtype=int) for i, s in enumerate(sequences.values())])
    all_data, provenance, sequence_rows, episodes = {}, [], [], []
    # Validate complete inputs before creating output. Never silently intersect
    # incomplete model cohorts, which could make a failed model look better.
    for label, path, extra in runs:
        predictions, sources, metadata = load_predictions(path, sequences)
        parts = []
        for name, sequence in sequences.items():
            data = frame_metrics(sequence, predictions[name], args.iou_mode, args.loss_iou, args.window)
            row, losses = sequence_diagnostics(name, data, args)
            sequence_rows.append(dict(model=label, **row))
            episodes.extend(dict(model=label, **loss) for loss in losses)
            parts.append(data)
        all_data[label] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        provenance.append(dict(model=label, metadata=dict(metadata, **extra), sources=sources))
        print('Loaded {}: {} sequences, {} eligible frames'.format(
            label, len(names), int(all_data[label]['eligible'].sum())), flush=True)
    args.output.mkdir(parents=True)
    labels = {key: bin_values(np.array([np.nan]), edges)[1] for key, edges in args.bins.items()}
    summary, slices, matrices, paired = [], [], [], []
    baseline = all_data.get(args.baseline)
    for label, data in all_data.items():
        codes = {key: bin_values(data[key], edges)[0] for key, edges in args.bins.items()}
        # Seed independently per run so adding/reordering runs doesn't change CIs.
        rng = np.random.default_rng(args.seed)
        overall = data['frame'] > 0
        summary.append(dict(model=label, **aggregate(data, overall, sequence_ids, len(names), args, rng)))
        masks = [('overall', '', '', '', overall)]
        for feature in args.bins:
            for code, text in enumerate(labels[feature]):
                mask = overall & (codes[feature] == code)
                slices.append(dict(model=label, feature=feature, bin=code, interval=text,
                                   diagnostic=feature in DIAGNOSTIC,
                                   **aggregate(data, mask, sequence_ids, len(names), args, rng)))
                if feature not in DIAGNOSTIC:
                    masks.append(('slice', feature, text, '', mask))
        for x, y in args.matrices:
            for i, text_x in enumerate(labels[x]):
                for j, text_y in enumerate(labels[y]):
                    mask = overall & (codes[x] == i) & (codes[y] == j)
                    matrices.append(dict(model=label, x_feature=x, y_feature=y, x_bin=i, y_bin=j,
                                         x_interval=text_x, y_interval=text_y,
                                         diagnostic=x in DIAGNOSTIC or y in DIAGNOSTIC,
                                         **aggregate(data, mask, sequence_ids, len(names), args, rng)))
                    if x not in DIAGNOSTIC and y not in DIAGNOSTIC:
                        masks.append(('matrix', x + ':' + y, text_x, text_y, mask))
        if baseline is not None and label != args.baseline:
            assert np.array_equal(data['eligible'], baseline['eligible'])
            for kind, feature, x, y, mask in masks:
                row = aggregate(data, mask, sequence_ids, len(names), args, rng,
                                difference=data['iou'] - baseline['iou'])
                paired.append(dict(model=label, baseline=args.baseline, kind=kind,
                                   feature=feature, x_interval=x, y_interval=y,
                                   **{'delta_' + k if k.startswith('ao') else k: v for k, v in row.items()}))
        if args.save_frames:
            with gzip.open(args.output / (safe_name(label) + '_frames.csv.gz'), 'wt', newline='') as stream:
                keys = ['model', 'sequence'] + list(data)
                writer = csv.writer(stream)
                writer.writerow(keys)
                for index, seq_id in enumerate(sequence_ids):
                    writer.writerow([label, names[seq_id]] + [data[k][index] for k in data])
    for filename, rows in [('summary.csv', summary), ('slices.csv', slices),
                           ('matrices.csv', matrices), ('per_sequence.csv', sequence_rows),
                           ('failure_episodes.csv', episodes), ('paired_deltas.csv', paired)]:
        write_csv(args.output / filename, rows)
    serial_bins = {k: [float(v) if np.isfinite(v) else str(v) for v in values]
                   for k, values in args.bins.items()}
    manifest = dict(schema_version=SCHEMA_VERSION, script=receipt(Path(__file__)), command=sys.argv, python=sys.version,
                    numpy=np.__version__, baseline=args.baseline,
                    plots_requested=not args.no_plots, frames_exported=args.save_frames,
                    dataset_root=str(dataset.resolve()), sequences=names,
                    dataset_sources=[s for seq in sequences.values() for s in seq['sources']],
                    missing_labels={name: seq['missing_labels'] for name, seq in sequences.items() if seq['missing_labels']},
                    annotation_fps={name: seq['fps'] if np.isfinite(seq['fps']) else None for name, seq in sequences.items()},
                    runs=provenance, selection_sources=selection_sources, bins=serial_bins,
                    matrix_pairs=args.matrices, iou_mode=args.iou_mode,
                    quality_population='frame > 0; positive GT sizes; cover > 0 when cover exists',
                    success_rule='IoU > {}'.format(args.sr_threshold),
                    bootstrap=dict(resamples=args.bootstrap, seed=args.seed, confidence=.95,
                                   unit='contributing whole sequences; percentile; pooled-frame AO'),
                    support=dict(min_frames=args.min_frames, min_sequences=args.min_sequences),
                    temporal=dict(window=args.window, loss_iou=args.loss_iou, loss_frames=args.loss_frames),
                    interpretation='Descriptive associations, not causal effects. No independent-frame p-values. '
                    'Past-error slices are outcome-dependent; paired deltas use GT/time features only. '
                    'Tail-best results were selected on this validation set, not independent test estimates.')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    if not args.no_plots:
        plot_outputs(args.output, slices, matrices, labels, args)
    print('Wrote ' + str(args.output), flush=True)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('my_got10k/val'))
    parser.add_argument('--run', action='append', default=[], metavar='LABEL=PATH')
    parser.add_argument('--paper-suite', type=Path)
    parser.add_argument('--tail-best', type=Path)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--sequences', nargs='+')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replot', type=Path, help='Redraw existing analysis figures without recalculating statistics')
    parser.add_argument('--dpi', type=int, default=300, help='PNG resolution (default: 300)')
    parser.add_argument('--baseline', help='Label for paired AO differences on identical frames')
    parser.add_argument('--iou-mode', choices=['got10k', 'unbounded'], default='got10k')
    parser.add_argument('--sr-threshold', type=float, default=.5)
    parser.add_argument('--loss-iou', type=float, default=.1)
    parser.add_argument('--loss-frames', type=int, default=5)
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=123456)
    parser.add_argument('--min-frames', type=int, default=30)
    parser.add_argument('--min-sequences', type=int, default=5)
    parser.add_argument('--bins-json', type=Path, help='Override named bin edges; use "inf" for infinity')
    parser.add_argument('--matrix', action='append', metavar='X:Y', help='Overrides default matrix pairs')
    parser.add_argument('--save-frames', action='store_true', help='Write compressed joined per-frame features')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args(argv)
    if args.dpi < 1:
        parser.error('DPI must be positive')
    if (args.output is None) == (args.replot is None):
        parser.error('Provide exactly one of --output or --replot')
    if not 0 <= args.loss_iou < args.sr_threshold <= 1:
        parser.error('Require 0 <= loss-iou < sr-threshold <= 1')
    if min(args.window, args.loss_frames, args.min_frames, args.min_sequences) < 1 or args.bootstrap < 0:
        parser.error('Counts must be positive; bootstrap may be zero')
    args.bins = {k: list(v) for k, v in DEFAULT_BINS.items()}
    if args.bins_json:
        overrides = json.loads(args.bins_json.read_text())
        if set(overrides) - args.bins.keys():
            parser.error('Unknown feature in --bins-json')
        args.bins.update({k: [float(v) for v in values] for k, values in overrides.items()})
    for edges in args.bins.values():
        bin_values(np.array([np.nan]), edges)
    args.matrices = [tuple(value.split(':')) for value in args.matrix] if args.matrix else DEFAULT_MATRICES
    if any(len(pair) != 2 or pair[0] == pair[1] or any(k not in args.bins for k in pair) for pair in args.matrices):
        parser.error('Matrices require two different known features X:Y')
    return args


if __name__ == '__main__':
    arguments = parse_args()
    if arguments.replot:
        replot(arguments.replot, arguments.dpi)
    else:
        run_analysis(arguments)
