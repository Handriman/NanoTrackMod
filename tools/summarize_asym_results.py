#!/usr/bin/env python3
"""Assemble the final fixed/swept quality and fresh FPS comparison report."""

import argparse
import csv
import json
import os


REFERENCES = {
    'baseline': {'ao': 0.6792, 'sr': 0.8154},
    'multiban_2': {'ao': 0.7014, 'sr': 0.8348},
}


def numeric(row, key):
    value = row.get(key)
    return None if value in (None, '') else float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-csv', required=True)
    parser.add_argument('--baseline-profile', required=True)
    parser.add_argument('--asym-profile', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--preflight-report', default='')
    parser.add_argument('--parity-report', default='')
    parser.add_argument('--out', default='reports/asym_final_summary.json')
    args = parser.parse_args()

    with open(args.sweep_csv, newline='', encoding='utf-8') as sweep_file:
        rows = list(csv.DictReader(sweep_file))
    fixed_rows = [row for row in rows if row['stage'] == 'fixed']
    if len(fixed_rows) != 1:
        raise ValueError('sweep CSV must contain exactly one fixed row')
    valid = [row for row in rows
             if numeric(row, 'ao') is not None and
             int(row['returncode']) == 0]
    if not valid:
        raise ValueError('sweep CSV has no successful evaluations')
    fixed = fixed_rows[0]
    selected = max(valid, key=lambda row: numeric(row, 'ao'))

    with open(args.baseline_profile, encoding='utf-8') as profile_file:
        baseline_profile = json.load(profile_file)
    with open(args.asym_profile, encoding='utf-8') as profile_file:
        asym_profile = json.load(profile_file)

    fps = {}
    performance_gate = True
    for runtime in ('pytorch', 'opencv_dnn'):
        if runtime not in baseline_profile or runtime not in asym_profile:
            continue
        fps[runtime] = {}
        modes = ('graph_only', 'e2e_tracker_loop') \
            if runtime == 'pytorch' else ('graph_only',)
        for mode in modes:
            baseline_fps = baseline_profile[runtime][mode]['fps']
            asym_fps = asym_profile[runtime][mode]['fps']
            ratio = asym_fps / baseline_fps
            passed = ratio >= 0.82
            performance_gate = performance_gate and passed
            fps[runtime][mode] = {
                'baseline_fps': baseline_fps,
                'asym_fps': asym_fps,
                'ratio': ratio,
                'gate_0_82_passed': passed,
                'reference_115_fps_only_if_baseline_near_139': bool(
                    abs(baseline_fps - 139.0) / 139.0 <= 0.10 and
                    asym_fps >= 115.0),
            }

    selected_ao = numeric(selected, 'ao')
    selected_sr = numeric(selected, 'sr')
    comparisons = {}
    for name, reference in REFERENCES.items():
        comparisons[name] = {
            'reference': reference,
            'ao_delta': selected_ao - reference['ao'],
            'sr_delta': None if selected_sr is None else
                selected_sr - reference['sr'],
        }
    report = {
        'config': os.path.abspath(args.config),
        'checkpoint': os.path.abspath(args.checkpoint),
        'artifacts': {
            'sweep_csv': os.path.abspath(args.sweep_csv),
            'baseline_profile': os.path.abspath(args.baseline_profile),
            'asym_profile': os.path.abspath(args.asym_profile),
            'preflight_report': os.path.abspath(args.preflight_report)
                if args.preflight_report else None,
            'parity_report': os.path.abspath(args.parity_report)
                if args.parity_report else None,
        },
        'fixed': {
            'ao': numeric(fixed, 'ao'),
            'sr': numeric(fixed, 'sr'),
            'tracker_name': fixed['tracker_name'],
        },
        'selected': {
            'stage': selected['stage'],
            'ao': selected_ao,
            'sr': selected_sr,
            'tracker_name': selected['tracker_name'],
            'penalty_k': numeric(selected, 'penalty_k'),
            'window_influence': numeric(selected, 'window_influence'),
            'track_lr': numeric(selected, 'track_lr'),
        },
        'quality_comparison': comparisons,
        'fps': fps,
        'performance_gate_passed': performance_gate,
    }
    output_directory = os.path.dirname(args.out)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as output_file:
        json.dump(report, output_file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
