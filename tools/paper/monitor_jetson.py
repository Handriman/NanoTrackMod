"""Run one benchmark command while collecting Jetson device-wide tegrastats.

RAM readings are system-wide unified-memory usage, not per-process GPU VRAM.
"""
import argparse
import re
import shutil
import subprocess
import time
from pathlib import Path
from common import environment, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--interval-ms', type=int, default=500)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == '--' else a.command
    if not command:
        p.error('Expected benchmark command after --')
    if a.output.exists():
        raise FileExistsError(a.output)
    monitor = shutil.which('tegrastats')
    if not monitor:
        raise FileNotFoundError('tegrastats not found')
    a.output.mkdir(parents=True)
    stats_path = a.output / 'tegrastats.log'
    benchmark_stdout = a.output / 'benchmark.stdout.log'
    benchmark_stderr = a.output / 'benchmark.stderr.log'
    with open(stats_path, 'w') as stats, open(benchmark_stdout, 'w') as out, open(benchmark_stderr, 'w') as err:
        telemetry = subprocess.Popen([monitor, '--interval', str(a.interval_ms)], stdout=stats,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        try:
            start = time.monotonic()
            finished = subprocess.run(command, stdout=out, stderr=err)
            duration = time.monotonic() - start
        finally:
            telemetry.terminate()
            try:
                telemetry.wait(timeout=5)
            except subprocess.TimeoutExpired:
                telemetry.kill()
                telemetry.wait()
    lines = stats_path.read_text(errors='replace').splitlines()
    ram = [int(m.group(1)) for line in lines if (m := re.search(r'RAM\s+(\d+)/\d+MB', line))]
    gpu = [int(m.group(1)) for line in lines if (m := re.search(r'GR3D_FREQ\s+(\d+)%', line))]
    write_json(a.output / 'manifest.json', {'command': command, 'returncode': finished.returncode,
        'duration_sec': duration, 'tegrastats_samples': len(lines), 'interval_ms': a.interval_ms,
        'system_ram_peak_mb': max(ram) if ram else None,
        'gpu_busy_peak_percent': max(gpu) if gpu else None,
        'memory_scope': 'whole Jetson device, not process GPU VRAM',
        'environment': environment()})
    if finished.returncode:
        raise SystemExit(finished.returncode)


if __name__ == '__main__':
    main()
