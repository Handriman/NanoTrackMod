#!/usr/bin/env python3
"""Gated D1 fixed evaluation followed by the bounded coarse/fine sweep."""

import argparse
import csv
import itertools
import re
import subprocess
from pathlib import Path

import yaml


COARSE_PENALTY = (0.04, 0.10, 0.16)
COARSE_WINDOW = (0.30, 0.50)
COARSE_LR = (0.35, 0.45)
FINE_DELTAS = {
    'penalty_k': 0.03,
    'window_influence': 0.05,
    'track_lr': 0.05,
}


def set_nested(config, path, value):
    current = config
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value


def parse_metrics(text):
    values = {}
    for name in ('ao', 'sr', 'speed'):
        match = re.search(
            r'{}[:=]\s*([0-9.]+)'.format(name), text, re.IGNORECASE)
        values[name] = float(match.group(1)) if match else None
    return values


def write_rows(output_path, rows):
    fieldnames = [
        'stage', 'tracker_name', 'config', 'penalty_k',
        'window_influence', 'track_lr', 'ao', 'sr', 'speed',
        'returncode',
    ]
    with output_path.open('w', newline='', encoding='utf-8') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_candidate(args, base_config, config_directory, stage,
                  penalty_k, window_influence, track_lr, index):
    config = yaml.safe_load(yaml.safe_dump(base_config))
    set_nested(config, ['TRACK', 'PENALTY_K'], penalty_k)
    set_nested(config, ['TRACK', 'WINDOW_INFLUENCE'], window_influence)
    set_nested(config, ['TRACK', 'LR'], track_lr)
    tracker_name = (
        '{}_{}_{}_pk{:.3f}_wi{:.3f}_lr{:.3f}'.format(
            args.tracker_prefix, stage, index,
            penalty_k, window_influence, track_lr)
    ).replace('.', 'p')
    config_path = config_directory / '{}.yaml'.format(tracker_name)
    with config_path.open('w', encoding='utf-8') as config_file:
        yaml.safe_dump(
            config, config_file, sort_keys=False, allow_unicode=True)

    command = [
        'python', 'bin/test.py', '--dataset', args.dataset,
        '--dataset_root', args.dataset_root, '--config', str(config_path),
        '--snapshot', args.snapshot, '--tracker_name', tracker_name,
        '--num', str(args.num),
    ]
    print('RUN:', ' '.join(command))
    process = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    print(process.stdout)
    metrics = parse_metrics(process.stdout)
    return {
        'stage': stage,
        'tracker_name': tracker_name,
        'config': str(config_path),
        'penalty_k': penalty_k,
        'window_influence': window_influence,
        'track_lr': track_lr,
        'ao': metrics['ao'],
        'sr': metrics['sr'],
        'speed': metrics['speed'],
        'returncode': process.returncode,
    }


def best_valid(rows):
    valid = [row for row in rows
             if row['returncode'] == 0 and row['ao'] is not None]
    return max(valid, key=lambda row: row['ao']) if valid else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--dataset-root', default='my_got10k')
    parser.add_argument('--dataset', default='GOT-10k')
    parser.add_argument('--tracker-prefix', default='asym_d1')
    parser.add_argument('--num', default='1')
    parser.add_argument('--gate-ao', type=float, default=0.6692)
    parser.add_argument('--out', default='reports/asym_track_param_sweep.csv')
    args = parser.parse_args()

    base_config_path = Path(args.base_config)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_directory = output_path.parent / 'sweep_configs'
    config_directory.mkdir(parents=True, exist_ok=True)
    with base_config_path.open(encoding='utf-8') as config_file:
        base_config = yaml.safe_load(config_file)

    rows = []
    fixed = run_candidate(
        args, base_config, config_directory, 'fixed',
        base_config['TRACK']['PENALTY_K'],
        base_config['TRACK']['WINDOW_INFLUENCE'],
        base_config['TRACK']['LR'], 0)
    rows.append(fixed)
    write_rows(output_path, rows)
    if fixed['returncode'] != 0 or fixed['ao'] is None:
        raise SystemExit('fixed D1 evaluation failed; sweep not started')
    if fixed['ao'] < args.gate_ao:
        print('fixed AO {:.4f} is below {:.4f}; sweep skipped'.format(
            fixed['ao'], args.gate_ao))
        return

    coarse_rows = []
    coarse_values = itertools.product(
        COARSE_PENALTY, COARSE_WINDOW, COARSE_LR)
    for index, values in enumerate(coarse_values, 1):
        row = run_candidate(
            args, base_config, config_directory, 'coarse', *values, index)
        rows.append(row)
        coarse_rows.append(row)
        write_rows(output_path, rows)
    if len(coarse_rows) > 12:
        raise RuntimeError('coarse sweep exceeded the 12-run budget')
    best_coarse = best_valid(coarse_rows)
    if best_coarse is None:
        raise SystemExit('all coarse candidates failed; fine sweep not started')

    center = {
        'penalty_k': best_coarse['penalty_k'],
        'window_influence': best_coarse['window_influence'],
        'track_lr': best_coarse['track_lr'],
    }
    fine_candidates = []
    for key, delta in FINE_DELTAS.items():
        for direction in (-1.0, 1.0):
            candidate = dict(center)
            candidate[key] = max(0.0, candidate[key] + direction * delta)
            fine_candidates.append(candidate)
    for index, candidate in enumerate(fine_candidates, 1):
        row = run_candidate(
            args, base_config, config_directory, 'fine',
            candidate['penalty_k'], candidate['window_influence'],
            candidate['track_lr'], index)
        rows.append(row)
        write_rows(output_path, rows)
    if len(fine_candidates) > 6:
        raise RuntimeError('fine sweep exceeded the 6-run budget')

    best = best_valid(rows)
    print('BEST:', best)
    print('saved:', output_path)


if __name__ == '__main__':
    main()
