"""Preserve existing Jetson summaries as historical evidence, with provenance."""
import argparse
import json
from pathlib import Path
from common import sha256, write_csv, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summaries', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    rows = []
    sources = []
    for path in a.summaries:
        document = json.loads(path.read_text())
        sources.append({'path': str(path), 'sha256': sha256(path),
                        'opencv_version': document.get('opencv_version'),
                        'opencv_threads': document.get('opencv_threads'),
                        'onnxruntime': document.get('onnxruntime'),
                        'dataset_root_recorded': document.get('dataset_root')})
        for result in document.get('benchmarks', []):
            latency = result.get('mean_latency_ms')
            rows.append({'source_summary': str(path), 'source_sha256': sha256(path),
                'model_id': result.get('architecture'), 'historical_identity': result.get('identity'),
                'runtime': result.get('runtime'), 'status': result.get('status'),
                'error': result.get('error'), 'sequences': result.get('completed_sequences'),
                'tracking_frames': result.get('tracking_frames'), 'visible_frames': result.get('visible_frames'),
                'ao': result.get('ao'), 'sr': result.get('sr'),
                'mean_latency_ms': latency, 'median_latency_ms': result.get('median_latency_ms'),
                'p95_latency_ms': result.get('p95_latency_ms'),
                'sustained_fps': result.get('sustained_fps'),
                'toolkit_fps': result.get('toolkit_fps'),
                'source_metrics_path': result.get('metrics'),
                'source_metrics_available': Path(result['metrics']).exists() if result.get('metrics') else False,
                'source_log_path': result.get('log'),
                'source_log_available': Path(result['log']).exists() if result.get('log') else False,
                'comparison_status': 'historical; no automatic pooling with controlled new runs'})
    write_csv(a.output / 'historical_jetson.csv', rows)
    write_json(a.output / 'sources.json', sources)


if __name__ == '__main__':
    main()
