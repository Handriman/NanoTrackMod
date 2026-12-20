"""Check TensorRT parser/build and graph latency on Jetson via trtexec.

Runs each ONNX file separately. Graph latency is not tracker FPS. Engine files
are local to --output and must not be reused on another GPU/software stack.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from common import environment, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    p.add_argument('--warmup-ms', type=int, default=500)
    p.add_argument('--duration-sec', type=int, default=10)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    executable = shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
    if not Path(executable).exists():
        raise FileNotFoundError('trtexec not found')
    a.output.mkdir(parents=True)
    version = subprocess.run([executable, '--version'], capture_output=True, text=True, timeout=15)
    record = {'precision': a.precision, 'trtexec_path': executable,
              'trtexec_version_output': (version.stdout + version.stderr)[:4000],
              'environment': environment(), 'graphs': {}}
    # Validate/persist metadata before any expensive engine build starts.
    write_json(a.output / 'manifest.json', record)
    for path in sorted(a.export.glob('*.onnx')):
        output = a.output / path.stem
        output.mkdir()
        command = [executable, '--onnx=' + str(path.resolve()),
                   '--saveEngine=' + str(output / 'engine.plan'),
                   '--exportTimes=' + str(output / 'times.json'),
                   '--exportProfile=' + str(output / 'profile.json'),
                   '--dumpLayerInfo', '--profilingVerbosity=detailed',
                   '--warmUp=' + str(a.warmup_ms), '--duration=' + str(a.duration_sec)]
        if a.precision == 'fp16':
            command.append('--fp16')
        result = subprocess.run(command, capture_output=True, text=True)
        (output / 'stdout.log').write_text(result.stdout)
        (output / 'stderr.log').write_text(result.stderr)
        record['graphs'][path.name] = {'sha256': sha256(path),
            'returncode': result.returncode, 'command': command,
            'engine_created': (output / 'engine.plan').exists(),
            'engine_sha256': sha256(output / 'engine.plan') if (output / 'engine.plan').exists() else None}
        write_json(a.output / 'manifest.json', record)
    if any(g['returncode'] != 0 for g in record['graphs'].values()):
        raise RuntimeError('One or more TensorRT builds failed; see per-graph stderr.log')


if __name__ == '__main__':
    main()
