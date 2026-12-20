"""Create inspectable IoU curves, example frames and response-map figures."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def rows(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def draw_frame(row, output):
    image = cv2.imread(row['image'])
    if image is None:
        raise FileNotFoundError(row['image'])
    for prefix, color in (('gt', (0, 255, 0)), ('pred', (0, 255, 255))):
        x, y, w, h = [round(float(row[prefix + '_' + k])) for k in ('x', 'y', 'w', 'h')]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise OSError('Cannot write ' + str(output))


def examples(sequence_rows, low, high):
    """Use identical, explicit IoU criteria for all models."""
    valid = [r for r in sequence_rows if r['valid'] == 'True']
    result = {}
    good = [r for r in valid if float(r['iou']) >= high]
    if good:
        result['correct'] = good[0]
    bad = [r for r in valid if float(r['iou']) < low]
    if bad:
        result['loss'] = bad[0]
    had_loss = False
    for row in valid:
        if float(row['iou']) < low:
            had_loss = True
        elif had_loss and float(row['iou']) >= high:
            result['recovery'] = row
            break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--per-frame', type=Path, required=True)
    p.add_argument('--diagnostics', type=Path,
                   help='Directory from collect_tracking.py containing diagnostics/<sequence>/*.npz')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sequences', nargs='*')
    p.add_argument('--loss-iou', type=float, default=0.1)
    p.add_argument('--correct-iou', type=float, default=0.7)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if not 0 <= a.loss_iou < a.correct_iou <= 1:
        p.error('Require 0 <= loss-iou < correct-iou <= 1')
    a.output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = rows(a.per_frame)
    groups = defaultdict(list)
    for row in data:
        if a.sequences and row['sequence'] not in a.sequences:
            continue
        groups[(row['model_id'], row['sequence'])].append(row)
    if not groups:
        raise ValueError('No matching model/sequence rows')
    if a.diagnostics and len({model for model, _sequence in groups}) != 1:
        raise ValueError('Use one model per figure run when --diagnostics is supplied')
    selected = []
    for (model, sequence), items in sorted(groups.items()):
        items.sort(key=lambda r: int(r['frame']))
        directory = a.output / model / sequence
        directory.mkdir(parents=True)
        x = [int(r['frame']) for r in items if r['valid'] == 'True']
        y = [float(r['iou']) for r in items if r['valid'] == 'True']
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(x, y, linewidth=1)
        ax.axhline(a.loss_iou, color='red', linestyle='--', linewidth=0.8)
        ax.set(xlabel='Frame', ylabel='IoU', ylim=(0, 1), title=model + ': ' + sequence)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(directory / 'iou_curve.png', dpi=160)
        plt.close(fig)
        for label, row in examples(items, a.loss_iou, a.correct_iou).items():
            dest = directory / (label + '_frame_%06d.jpg' % int(row['frame']))
            draw_frame(row, dest)
            selected.append({'model_id': model, 'sequence': sequence, 'kind': label,
                             'frame': int(row['frame']), 'iou': float(row['iou']),
                             'image': str(dest)})
        if a.diagnostics:
            source = a.diagnostics / 'diagnostics' / sequence
            for path in sorted(source.glob('*.npz')):
                arrays = np.load(path)
                keys = [k for k in ('score', 'penalty', 'penalized', 'windowed') if k in arrays]
                if not keys:
                    continue
                fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
                for ax, key in zip(np.atleast_1d(axes), keys):
                    values = arrays[key]
                    shown = ax.imshow(values, cmap='viridis', interpolation='nearest')
                    ax.set_title(key)
                    fig.colorbar(shown, ax=ax, fraction=0.046)
                fig.tight_layout()
                fig.savefig(directory / (path.stem + '_response.png'), dpi=160)
                plt.close(fig)
                if 'se_disabled_score' in arrays and 'score' in arrays:
                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    before = arrays['se_disabled_score']
                    after = arrays['score']
                    for ax, title, values in zip(axes,
                            ('SE disabled', 'SE enabled', 'enabled - disabled'),
                            (before, after, after - before)):
                        shown = ax.imshow(values, cmap='viridis', interpolation='nearest')
                        ax.set_title(title)
                        fig.colorbar(shown, ax=ax, fraction=0.046)
                    fig.tight_layout()
                    fig.savefig(directory / (path.stem + '_se_comparison.png'), dpi=160)
                    plt.close(fig)
                if 'branch0_cls' in arrays and 'branch1_cls' in arrays and 'score' in arrays:
                    def positive_probability(logits):
                        logits = logits[0].transpose(1, 2, 0).astype(float)
                        shifted = logits - logits.max(axis=2, keepdims=True)
                        exp = np.exp(shifted)
                        return (exp / exp.sum(axis=2, keepdims=True))[:, :, 1]
                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    maps = (positive_probability(arrays['branch0_cls']),
                            positive_probability(arrays['branch1_cls']), arrays['score'])
                    for ax, title, values in zip(axes, ('branch0', 'branch1', 'fused'), maps):
                        shown = ax.imshow(values, cmap='viridis', vmin=0, vmax=1,
                                          interpolation='nearest')
                        ax.set_title(title)
                        fig.colorbar(shown, ax=ax, fraction=0.046)
                    fig.tight_layout()
                    fig.savefig(directory / (path.stem + '_multiban_branches.png'), dpi=160)
                    plt.close(fig)
                diagnostic_json = path.with_suffix('.json')
                if diagnostic_json.exists():
                    detail = json.loads(diagnostic_json.read_text())
                    for module_name, values in detail.get('architecture', {}).items():
                        if 'weights' in values:
                            weights = np.asarray(values['weights'], dtype=float).reshape(-1)
                            fig, ax = plt.subplots(figsize=(6, 3))
                            ax.hist(weights, bins=20)
                            ax.set(xlabel='SE channel coefficient', ylabel='Channels',
                                   title=module_name)
                            fig.tight_layout()
                            fig.savefig(directory / (path.stem + '_' + module_name.replace('.', '_') + '_se.png'), dpi=160)
                            plt.close(fig)
                        if 'height_attention' in values and 'width_attention' in values:
                            height = np.asarray(values['height_attention'], dtype=float).mean(axis=(0, 1, 3))
                            width = np.asarray(values['width_attention'], dtype=float).mean(axis=(0, 1, 2))
                            fig, ax = plt.subplots(figsize=(4, 4))
                            shown = ax.imshow(np.outer(height, width), cmap='viridis', interpolation='nearest')
                            ax.set_title(module_name + ' mean attention')
                            fig.colorbar(shown, ax=ax)
                            fig.tight_layout()
                            fig.savefig(directory / (path.stem + '_' + module_name.replace('.', '_') + '_coord.png'), dpi=160)
                            plt.close(fig)
    with open(a.output / 'examples.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model_id', 'sequence', 'kind', 'frame', 'iou', 'image'])
        writer.writeheader()
        writer.writerows(selected)
    (a.output / 'manifest.json').write_text(json.dumps({
        'per_frame': str(a.per_frame), 'diagnostics': str(a.diagnostics) if a.diagnostics else None,
        'loss_iou': a.loss_iou, 'correct_iou': a.correct_iou,
        'example_rule': 'first qualifying valid frame; recovery follows any lower-than-loss-IoU frame',
        'selected_examples': len(selected)}, indent=2))


if __name__ == '__main__':
    main()
