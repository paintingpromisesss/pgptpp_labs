import math
import random
import subprocess
import sys


def run(data, *args):
    return subprocess.run([sys.argv[1], *args], input=data, text=True,
                          capture_output=True, check=True, timeout=30)


def check(data, expected, *args):
    result = run(data, *args)
    if args:
        assert result.stderr.startswith('forward_ms='), result.stderr
    else:
        assert not result.stderr, result.stderr
    got = list(map(float, result.stdout.split()))
    assert len(got) == len(expected), (got, expected)
    assert all(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10)
               for x, y in zip(got, expected)), (got, expected)


assert run('2\n1 2\n3 4\n5 6\n').stdout == '-4.0000000000e+00 4.5000000000e+00\n'
check('1\n-2.5e-14\n-5e-14\n', [2])
check('3\n0 0 2\n0 -3 2\n-4 1 4\n4 -5 7\n', [1, 3, 2])

rng = random.Random(42)
n = 67
expected = [rng.randint(-10, 10) for _ in range(n)]
rows = [[rng.randint(-8, 8) for _ in range(n)] for _ in range(n)]
for i, row in enumerate(rows):
    row[i] = n * 8 + 1
rng.shuffle(rows)
b = [sum(a * x for a, x in zip(row, expected)) for row in rows]
data = '\n'.join([str(n), *(' '.join(map(str, row)) for row in rows), ' '.join(map(str, b))])
check(data, expected, '--bench', '1', '32')
check(data, expected, '--bench', '1024', '1024')

for bad in ('', '10001\n', '2\n1 2\n3', '2\n1 2\n2 4\n3 6\n', '1\n0\n1\n'):
    result = run(bad)
    assert not result.stdout and result.stderr.startswith('ERROR: '), result
print('lab4: all tests passed')
