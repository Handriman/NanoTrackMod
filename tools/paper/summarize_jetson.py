"""Aggregate existing Jetson CSVs; retain failed-job status beside saved metrics.

Reads only saved files. It never loads models, starts runtimes or changes the
source suite's status. Transferred suites work without their original paths.
"""
import argparse
import csv
import json
from pathlib import Path

try:
    from .common import sha256, write_csv, write_json
except ImportError:
    from common import sha256, write_csv, write_json


def merge_csv(output, sources):
    """Stream large frame/latency tables and add backend identity to each row."""
    fields = None
    writer = None
    with output.open('w', newline='', encoding='utf-8') as target:
        for path, identity in sources:
            with path.open(newline='', encoding='utf-8') as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames:
                    continue
                current = list(dict.fromkeys([*reader.fieldnames, *identity]))
                if fields is None:
                    fields = current
                    writer = csv.DictWriter(target, fieldnames=fields)
                    writer.writeheader()
                elif set(current) != set(fields):
                    raise ValueError('Inconsistent CSV schema: ' + str(path))
                for row in reader:
                    for key, value in identity.items():
                        if key in row and row[key] != str(value):
                            raise ValueError('Manifest/CSV identity differs for {}: {}'.format(path, key))
                    writer.writerow(dict(row, **identity))


def collect_tables(suite, output):
    suite, output = Path(suite), Path(output)
    status_path = suite / 'status.json'
    status = json.loads(status_path.read_text())
    jobs = [(key, value) for key, value in status['jobs'].items() if '/jetson/' in key]
    if not jobs:
        raise ValueError('No Jetson benchmark jobs in ' + str(status_path))
    output.mkdir(parents=True, exist_ok=False)
    statuses, manifests, sources = [], [], []
    tables = {name: [] for name in ('summary', 'per_sequence', 'per_frame', 'latency')}
    for key, job in jobs:
        parts = key.split('/')
        if len(parts) != 4 or any(p in ('', '.', '..') or '\\' in p for p in parts):
            raise ValueError('Unexpected benchmark job ID: ' + key)
        mid, _, variant, runtime = parts
        folder = suite / 'models' / mid / 'jetson' / (variant + '_' + runtime)
        available = {name: (folder / (name + '.csv')).is_file() and
                     (folder / (name + '.csv')).stat().st_size > 0 for name in tables}
        statuses.append({'job_id': key, 'model_id': mid, 'variant': variant,
            'runtime': runtime, 'status': job['status'], 'returncode': job.get('returncode', ''),
            'reason': job.get('reason', job.get('error', '')),
            **{name + '_csv_present': value for name, value in available.items()},
            'folder': str(folder.relative_to(suite))})
        manifest_path = folder / 'manifest.json'
        if not manifest_path.is_file():
            continue
        m = json.loads(manifest_path.read_text())
        identity = {field: m[field] for field in ('model_id', 'checkpoint_id', 'dataset',
                    'split', 'run_id', 'variant', 'backend', 'target')}
        if m['model_id'] != mid or m['variant'] != variant:
            raise ValueError('Manifest does not match suite job: ' + key)
        # Before this switch existed, all ORT runs enabled profiling.
        identity.update(suite_job_status=job['status'],
                        crop_method=m.get('crop_method', 'legacy'),
                        ort_profiling=m.get('ort_profiling', m['backend'] == 'ort'))
        # CSV values use text, so normalize booleans once for consistent checks.
        identity = {k: str(v) for k, v in identity.items()}
        env = m.get('environment', {})
        manifests.append(dict(identity, precision=m.get('precision', ''),
            config_sha256=m.get('config_sha256', ''), threads=m.get('threads', ''),
            warmup_frames=m.get('warmup_frames', ''), gpu=env.get('gpu', ''),
            platform=env.get('platform', ''), torch=env.get('torch', ''),
            opencv=env.get('opencv', ''), torch_threads=env.get('torch_threads', ''),
            opencv_threads=env.get('opencv_threads', ''),
            ort_provider_profile_available='ort_node_events_by_provider' in m,
            graph_hashes=json.dumps(m.get('graph_hashes', {}), sort_keys=True)))
        record = {'job_id': key, 'suite_job_status': job['status'],
                  'manifest': str(manifest_path.relative_to(suite)),
                  'manifest_sha256': sha256(manifest_path), 'tables': {}}
        for name, present in available.items():
            if present:
                path = folder / (name + '.csv')
                tables[name].append((path, identity))
                record['tables'][name] = {'path': str(path.relative_to(suite)), 'sha256': sha256(path)}
        sources.append(record)
    for name, inputs in tables.items():
        merge_csv(output / (name + '.csv'), inputs)
    write_csv(output / 'run_status.csv', statuses)
    write_csv(output / 'models_manifest.csv', manifests)
    write_json(output / 'sources.json', {
        'suite_status_sha256': sha256(status_path), 'runs': sources,
        'note': 'Saved metrics from failed jobs retain suite_job_status=failed; '
                'CSV presence does not establish a successful or complete run. '
                'ORT profiling changes measurement overhead. No inference was performed.'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', type=Path, help='Suite directory with status.json and models/')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    collect_tables(a.suite, a.output)


if __name__ == '__main__':
    main()
