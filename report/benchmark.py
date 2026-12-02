import argparse
import csv
from itertools import accumulate
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ((1, 32), (1, 256), (1, 1024), (32, 256),
           (256, 256), (1024, 256), (1024, 1024))


def write_input(path, n):
    patterns = [[(i + 2*j) % 7 - 3 for j in range(n)] for i in range(7)]
    rows = [' '.join(map(str, row)) for row in patterns]
    sums = list(map(sum, patterns))
    offsets = [list(accumulate((len(str(x)) + 1 for x in row), initial=0)) for row in patterns]
    with path.open('w') as stream:
        print(n, file=stream)
        rhs = []
        for i in range(n):
            k = i % 7
            left = offsets[k][i]
            right = left + len(str(patterns[k][i]))
            print(rows[k][:left] + str(4*n) + rows[k][right:], file=stream)
            rhs.append(sums[k] - patterns[k][i] + 4*n)
        print(*rhs, file=stream)


def run(path, n, exe, *args):
    with path.open() as stream:
        proc = subprocess.run([ROOT / exe, *map(str, args)], stdin=stream,
                              capture_output=True, text=True, check=True, timeout=900)
    x = list(map(float, proc.stdout.split()))
    if len(x) != n or not all(math.isclose(v, 1, rel_tol=1e-10) for v in x):
        raise RuntimeError(f'{exe} {args}: invalid solution; stderr: {proc.stderr.strip()}')
    pattern = r'forward_ms=(\d+\.\d+) total_ms=(\d+\.\d+)\n' if args else r'(\d+\.\d+)\n'
    timings = re.fullmatch(pattern, proc.stderr)
    if not timings:
        raise RuntimeError(f'{exe} {args}: unexpected timings: {proc.stderr.strip()}')
    return list(map(float, timings.groups()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=int, nargs='+', default=[64, 1024, 10000])
    parser.add_argument('--output', type=Path, default=ROOT / 'report/benchmark_results.csv')
    parser.add_argument('--input', type=Path, help='only generate input for the selected size')
    opts = parser.parse_args()
    if opts.input:
        if len(opts.sizes) != 1:
            parser.error('--input requires one size')
        write_input(opts.input, opts.sizes[0])
        return

    with tempfile.TemporaryDirectory(dir=ROOT) as temp, opts.output.open('w') as out:
        path = Path(temp) / 'input'
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['n', 'blocks', 'threads', 'repeats', 'cpu_ms', 'forward_ms', 'gpu_total_ms'])
        for n in opts.sizes:
            write_input(path, n)
            repeats = 3 if n < 10000 else 1
            cpu = median(run(path, n, 'report/cpu_ref')[0] for _ in range(repeats))
            configs = CONFIGS if n < 10000 else CONFIGS[3:]
            for blocks, threads in configs:
                # Prime the driver's PTX cache before collecting the smaller trials.
                if n == opts.sizes[0] and (blocks, threads) == configs[0] and repeats > 1:
                    run(path, n, 'main', '--bench', blocks, threads)
                times = [run(path, n, 'main', '--bench', blocks, threads) for _ in range(repeats)]
                gpu = [median(v) for v in zip(*times)]
                row = [n, blocks, threads, repeats, *(f'{x:.6f}' for x in [cpu, *gpu])]
                writer.writerow(row)
                out.flush()
                print(*row, flush=True)


if __name__ == '__main__':
    main()
