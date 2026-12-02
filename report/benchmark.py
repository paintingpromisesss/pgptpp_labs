import csv
import random
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20
SIZES = (10, 16 * CHUNK, 537000000)
CONFIGS = ((1, 32), (32, 128), (128, 256), (256, 256), (512, 512), (1024, 1024))
REPEATS = 7


def write_input(file, n):
    if n == 10:
        file.write((ROOT / 'docs/Бинарные данные ЛР5/uchar10').read_bytes())
    else:
        file.write(struct.pack('<I', n))
        rng = random.Random(5)
        for offset in range(0, n, CHUNK):
            file.write(rng.randbytes(min(n - offset, CHUNK)))
    file.flush()


def run(command, source, output):
    source.seek(0)
    result = subprocess.run(command, stdin=source, stdout=output, stderr=subprocess.PIPE,
                            text=True, check=True, timeout=600)
    lines = result.stderr.splitlines()
    if len(lines) != REPEATS or any(line.startswith('ERROR:') for line in lines):
        raise RuntimeError(result.stderr)
    return [statistics.median(column) for column in zip(*(map(float, s.split(',')) for s in lines))]


def compare(actual, expected, n):
    actual.seek(0)
    expected.seek(0)
    for offset in range(0, n, CHUNK):
        size = min(n - offset, CHUNK)
        block = actual.read(size)
        if len(block) != size or block != expected.read(size):
            raise RuntimeError(f'wrong output at byte {offset} for n={n}')
    if actual.read(1) or expected.read(1):
        raise RuntimeError('output longer than n')


def main():
    rows = [('n', 'blocks', 'threads', 'hist_ms', 'scan_ms', 'emit_ms', 'gpu_ms', 'gpu_with_transfers_ms', 'cpu_ms')]
    for n in SIZES:
        with tempfile.TemporaryFile(dir=ROOT) as data, tempfile.TemporaryFile(dir=ROOT) as expected:
            write_input(data, n)
            cpu, = run([ROOT / 'lab5_cpu.exe'], data, expected)
            for blocks, threads in CONFIGS:
                print(f'n={n}: <<< {blocks}, {threads} >>>', flush=True)
                with tempfile.TemporaryFile(dir=ROOT) as actual:
                    times = run([ROOT / 'lab5_bench.exe', str(blocks), str(threads), str(REPEATS)], data, actual)
                    compare(actual, expected, n)
                rows.append((n, blocks, threads, *(f'{ms:.6f}' for ms in (*times, cpu))))
    with (ROOT / 'report/benchmark_results.csv').open('w', newline='') as file:
        csv.writer(file, lineterminator='\n').writerows(rows)


if __name__ == '__main__':
    main()
