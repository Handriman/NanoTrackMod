#!/usr/bin/env python3
"""Run a reproducible constant-LR tail suite sequentially."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    path = Path(path)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def load_manifest(path):
    with path.open(encoding='utf-8') as source:
        manifest = yaml.safe_load(source)
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be a YAML mapping')
    tail = manifest.get('TAIL')
    experiments = manifest.get('EXPERIMENTS')
    if not isinstance(tail, dict) or not isinstance(experiments, list):
        raise ValueError('manifest requires TAIL and EXPERIMENTS')
    lr = float(tail['LR'])
    seed = int(tail['SEED'])
    min_epoch = int(tail['MIN_EPOCH'])
    max_epoch = int(tail['MAX_EPOCH'])
    patience = int(tail['PATIENCE'])
    min_delta = float(tail['MIN_DELTA_AO'])
    dataset = str(tail.get('DATASET', 'GOT-10k'))
    dataset_root = resolve(tail.get('DATASET_ROOT', 'my_got10k'))
    validation_num = int(tail.get('VALIDATION_NUM', 1))
    report_dir = resolve(tail['REPORT_DIR'])
    if lr <= 0 or min_epoch < 1 or max_epoch < min_epoch:
        raise ValueError('invalid TAIL LR/minimum/maximum epoch')
    if patience < 1 or min_delta < 0 or validation_num < 1:
        raise ValueError('invalid TAIL patience/min delta/validation num')
    if not dataset_root.is_dir():
        raise ValueError(
            'validation dataset root does not exist: {}'.format(
                dataset_root))
    labels = set()
    resolved = []
    for raw in experiments:
        label = str(raw['LABEL'])
        if label in labels:
            raise ValueError('duplicate experiment label: {}'.format(label))
        experiment = {
            'label': label,
            'config': resolve(raw['CONFIG']),
            'resume': resolve(raw['RESUME']),
            'snapshot_dir': resolve(raw['SNAPSHOT_DIR']),
            'log_dir': resolve(raw['LOG_DIR']),
            'validation_dir': resolve(raw['VALIDATION_DIR']),
        }
        if not experiment['config'].is_file():
            raise ValueError(
                'config does not exist: {}'.format(experiment['config']))
        if not experiment['resume'].is_file():
            raise ValueError(
                'checkpoint does not exist: {}'.format(experiment['resume']))
        if experiment['snapshot_dir'] == experiment['resume'].parent:
            raise ValueError(
                '{} reuses its source snapshot directory'.format(label))
        labels.add(label)
        resolved.append(experiment)
    return {
        'lr': lr,
        'seed': seed,
        'min_epoch': min_epoch,
        'max_epoch': max_epoch,
        'patience': patience,
        'min_delta': min_delta,
        'dataset': dataset,
        'dataset_root': dataset_root,
        'validation_num': validation_num,
        'report_dir': report_dir,
        'experiments': resolved,
    }


def command_for(suite, experiment):
    return [
        sys.executable,
        'bin/train.py',
        '--cfg', str(experiment['config']),
        '--resume', str(experiment['resume']),
        '--tail-finetune',
        '--tail-lr', str(suite['lr']),
        '--tail-seed', str(suite['seed']),
        '--tail-validate-each-epoch',
        '--tail-label', experiment['label'],
        '--tail-validation-dir', str(experiment['validation_dir']),
        '--tail-dataset', suite['dataset'],
        '--tail-dataset-root', str(suite['dataset_root']),
        '--tail-validation-num', str(suite['validation_num']),
        '--tail-min-epoch', str(suite['min_epoch']),
        '--tail-max-epoch', str(suite['max_epoch']),
        '--tail-patience', str(suite['patience']),
        '--tail-min-delta', str(suite['min_delta']),
        '--snapshot-dir', str(experiment['snapshot_dir']),
        '--log-dir', str(experiment['log_dir']),
    ]


def persist_suite_summary(suite, rows):
    report_dir = suite['report_dir']
    report_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        'label', 'source_checkpoint', 'selected_epoch', 'ao', 'sr',
        'last_validated_epoch', 'stop_reason', 'selected_checkpoint',
    ]
    csv_path = report_dir / 'suite_summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (report_dir / 'suite_summary.json').write_text(
        json.dumps({'selected': rows}, indent=2) + '\n',
        encoding='utf-8')
    lines = [
        '# Tail fine-tuning summary', '',
        '| Model | Selected epoch | AO | SR | Last epoch | Stop reason |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in rows:
        lines.append(
            '| {label} | {selected_epoch} | {ao:.6f} | {sr:.6f} | '
            '{last_validated_epoch} | {stop_reason} |'.format(**row))
    (report_dir / 'suite_summary.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8')


def collect_result(experiment):
    summary_path = experiment['validation_dir'] / 'summary.json'
    if not summary_path.is_file():
        raise RuntimeError(
            '{} completed without validation summary: {}'.format(
                experiment['label'], summary_path))
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    selected = summary.get('selected')
    if not isinstance(selected, dict):
        raise RuntimeError(
            '{} validation selected no checkpoint'.format(
                experiment['label']))
    return {
        'label': experiment['label'],
        'source_checkpoint': str(experiment['resume']),
        'selected_epoch': int(selected['epoch']),
        'ao': float(selected['ao']),
        'sr': float(selected['sr']),
        'last_validated_epoch': int(summary['last_validated_epoch']),
        'stop_reason': str(summary['stop_reason']),
        'selected_checkpoint': str(summary['selected_checkpoint']),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest',
        default='models/config/tail_finetune_D1.yaml')
    parser.add_argument(
        '--only', action='append', default=[],
        help='run only this experiment label; repeatable')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    suite = load_manifest(resolve(args.manifest))
    available = {item['label'] for item in suite['experiments']}
    unknown = set(args.only) - available
    if unknown:
        raise SystemExit(
            'unknown --only labels: {}'.format(', '.join(sorted(unknown))))
    selected = [
        item for item in suite['experiments']
        if not args.only or item['label'] in args.only]
    if not selected:
        raise SystemExit('no experiments selected')

    print(
        'Tail suite: {} experiment(s), e{}-e{}, patience {}, '
        'min delta AO {}, global LR {}, seed {}'.
        format(
            len(selected), suite['min_epoch'], suite['max_epoch'],
            suite['patience'], suite['min_delta'], suite['lr'],
            suite['seed']),
        flush=True)
    environment = os.environ.copy()
    environment['PYTHONHASHSEED'] = str(suite['seed'])
    results = []
    for index, experiment in enumerate(selected, 1):
        existing = sorted(
            experiment['snapshot_dir'].glob('checkpoint_e*.pth'))
        if existing:
            raise SystemExit(
                '{} target already has checkpoints: {}'.format(
                    experiment['label'], experiment['snapshot_dir']))
        command = command_for(suite, experiment)
        print(
            '[{}/{}] {}: {} -> {}'.format(
                index, len(selected), experiment['label'],
                experiment['resume'].name, experiment['snapshot_dir']),
            flush=True)
        print('RUN: {}'.format(' '.join(command)), flush=True)
        if args.dry_run:
            continue
        process = subprocess.run(
            command, cwd=REPOSITORY_ROOT, env=environment, check=False)
        if process.returncode != 0:
            raise SystemExit(
                '{} failed with exit code {}'.format(
                    experiment['label'], process.returncode))
        results.append(collect_result(experiment))
        persist_suite_summary(suite, results)
        print('{}: completed'.format(experiment['label']), flush=True)
    if not args.dry_run:
        print(
            'Suite summary: {}'.format(
                suite['report_dir'] / 'suite_summary.md'),
            flush=True)


if __name__ == '__main__':
    main()
