"""Validation and early stopping for constant-LR tail fine-tuning."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path


CSV_FIELDS = [
    'epoch', 'ao', 'sr', 'fps', 'significant_improvement',
    'epochs_without_improvement', 'selected', 'checkpoint',
    'tracker_name',
]


class TailEarlyStopping:
    """Track significant AO improvements and the checkpoint to select."""

    def __init__(self, min_epoch, max_epoch, patience, min_delta):
        if min_epoch < 1 or max_epoch < min_epoch:
            raise ValueError('invalid minimum/maximum epoch')
        if patience < 1 or min_delta < 0:
            raise ValueError('patience must be positive and min_delta nonnegative')
        self.min_epoch = int(min_epoch)
        self.max_epoch = int(max_epoch)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.reference_ao = None
        self.best = None
        self.epochs_without_improvement = 0

    def update(self, epoch, ao, sr):
        epoch = int(epoch)
        ao = float(ao)
        sr = float(sr)
        significant = self.reference_ao is None or \
            ao >= self.reference_ao + self.min_delta
        if significant:
            self.reference_ao = ao
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        candidate = {'epoch': epoch, 'ao': ao, 'sr': sr}
        if self.best is None or \
                (ao, sr, -epoch) > (
                    self.best['ao'], self.best['sr'], -self.best['epoch']):
            self.best = candidate

        stop_for_patience = (
            epoch >= self.min_epoch and
            self.epochs_without_improvement >= self.patience)
        stop_for_maximum = epoch >= self.max_epoch
        return {
            'significant_improvement': significant,
            'epochs_without_improvement': self.epochs_without_improvement,
            'stop': stop_for_patience or stop_for_maximum,
            'stop_reason': (
                'max_epoch' if stop_for_maximum else
                'patience' if stop_for_patience else ''),
            'best': dict(self.best),
        }


class TailValidator:
    """Evaluate every completed tail epoch and persist selection reports."""

    def __init__(
            self, repository_root, label, config_path, dataset,
            dataset_root, output_dir, min_epoch, max_epoch, patience,
            min_delta, num=1):
        self.repository_root = Path(repository_root).resolve()
        self.label = str(label)
        self.config_path = Path(config_path).resolve()
        self.dataset = str(dataset)
        self.dataset_root = Path(dataset_root).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.results_dir = self.output_dir / 'results'
        self.logs_dir = self.output_dir / 'logs'
        self.reports_root = self.repository_root / 'reports' / 'GOT-10k'
        self.num = int(num)
        self.stopper = TailEarlyStopping(
            min_epoch, max_epoch, patience, min_delta)
        self.rows = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        self._write_protocol()

    def _write_protocol(self):
        protocol = {
            'label': self.label,
            'config': str(self.config_path),
            'dataset': self.dataset,
            'dataset_root': str(self.dataset_root),
            'min_epoch': self.stopper.min_epoch,
            'max_epoch': self.stopper.max_epoch,
            'patience': self.stopper.patience,
            'min_delta_ao': self.stopper.min_delta,
            'selection': 'maximum AO; SR then earlier epoch break exact AO ties',
        }
        path = self.output_dir / 'protocol.json'
        path.write_text(
            json.dumps(protocol, indent=2) + '\n', encoding='utf-8')

    def _tracker_name(self, epoch):
        return 'tail_validation_{}_e{}'.format(self.label, epoch)

    def _performance(self, tracker_name):
        path = self.reports_root / tracker_name / 'performance.json'
        if not path.is_file():
            raise FileNotFoundError(
                'validation report was not created: {}'.format(path))
        with path.open(encoding='utf-8') as source:
            report = json.load(source)
        overall = report[tracker_name]['overall']
        return (
            float(overall['ao']),
            float(overall['sr']),
            float(overall['speed_fps']),
        )

    def _command(self, checkpoint, tracker_name):
        return [
            sys.executable, 'bin/test.py',
            '--dataset', self.dataset,
            '--dataset_root', str(self.dataset_root),
            '--config', str(self.config_path),
            '--snapshot', str(checkpoint),
            '--tracker_name', tracker_name,
            '--save_path', str(self.results_dir),
            '--tracker_path', str(self.results_dir),
            '--num', str(self.num),
        ]

    def _run(self, epoch, checkpoint):
        tracker_name = self._tracker_name(epoch)
        command = self._command(checkpoint, tracker_name)
        print(
            '{} e{}: validation started'.format(self.label, epoch),
            flush=True)
        print('RUN: {}'.format(' '.join(command)), flush=True)
        started = time.monotonic()
        process = subprocess.Popen(
            command, cwd=self.repository_root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            try:
                output, _ = process.communicate(timeout=30)
                break
            except subprocess.TimeoutExpired:
                elapsed = int(time.monotonic() - started)
                print(
                    '{} e{}: validation is still running ({}m {}s)'.
                    format(
                        self.label, epoch, elapsed // 60, elapsed % 60),
                    flush=True)
        log_path = self.logs_dir / 'e{}.log'.format(epoch)
        log_path.write_text(output or '', encoding='utf-8')
        if process.returncode != 0:
            raise RuntimeError(
                '{} e{} validation failed with exit code {}; see {}'.
                format(self.label, epoch, process.returncode, log_path))
        ao, sr, fps = self._performance(tracker_name)
        elapsed = int(time.monotonic() - started)
        print(
            '{} e{}: validation complete, AO={:.6f}, SR={:.6f}, '
            'FPS={:.2f} ({}m {}s)'.format(
                self.label, epoch, ao, sr, fps,
                elapsed // 60, elapsed % 60),
            flush=True)
        return tracker_name, ao, sr, fps

    def _persist(self, stop_reason=''):
        selected_epoch = (
            None if self.stopper.best is None
            else self.stopper.best['epoch'])
        for row in self.rows:
            row['selected'] = (
                'yes' if row['epoch'] == selected_epoch else '')

        csv_path = self.output_dir / 'epoch_evaluations.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as target:
            writer = csv.DictWriter(
                target, fieldnames=CSV_FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.rows)

        summary = {
            'selected': self.stopper.best,
            'selected_checkpoint': (
                None if selected_epoch is None
                else next(
                    row['checkpoint'] for row in self.rows
                    if row['epoch'] == selected_epoch)),
            'last_validated_epoch': (
                None if not self.rows else self.rows[-1]['epoch']),
            'stop_reason': stop_reason,
            'epochs_without_significant_improvement':
                self.stopper.epochs_without_improvement,
            'rows': self.rows,
        }
        (self.output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2) + '\n', encoding='utf-8')

        lines = [
            '# Tail checkpoint selection', '',
            'Selected checkpoint: `{}`  '.format(
                summary['selected_checkpoint'] or 'not available'),
            'Stop reason: `{}`  '.format(stop_reason or 'running'),
            '', '| Epoch | AO | SR | FPS | Significant | Patience | Selected |',
            '| ---: | ---: | ---: | ---: | --- | ---: | --- |',
        ]
        for row in self.rows:
            lines.append(
                '| {epoch} | {ao:.6f} | {sr:.6f} | {fps:.2f} | '
                '{significant_improvement} | '
                '{epochs_without_improvement} | {selected} |'.format(**row))
        (self.output_dir / 'checkpoint_selection.md').write_text(
            '\n'.join(lines) + '\n', encoding='utf-8')

    def validate(self, epoch, checkpoint):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                'checkpoint to validate does not exist: {}'.format(
                    checkpoint))
        tracker_name, ao, sr, fps = self._run(epoch, checkpoint)
        decision = self.stopper.update(epoch, ao, sr)
        self.rows.append({
            'epoch': int(epoch),
            'ao': ao,
            'sr': sr,
            'fps': fps,
            'significant_improvement': (
                'yes' if decision['significant_improvement'] else ''),
            'epochs_without_improvement':
                decision['epochs_without_improvement'],
            'selected': '',
            'checkpoint': str(checkpoint),
            'tracker_name': tracker_name,
        })
        self._persist(decision['stop_reason'])
        best = decision['best']
        print(
            '{} e{}: best e{} AO={:.6f}; patience {}/{}{}'.
            format(
                self.label, epoch, best['epoch'], best['ao'],
                decision['epochs_without_improvement'],
                self.stopper.patience,
                '; stopping ({})'.format(decision['stop_reason'])
                if decision['stop'] else ''),
            flush=True)
        return decision
