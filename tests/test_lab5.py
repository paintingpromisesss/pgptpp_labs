from pathlib import Path
import random
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def run(blob):
    return subprocess.run([ROOT / 'lab5'], input=blob, capture_output=True, check=True, timeout=60)


def pack(data):
    return struct.pack('<I', len(data)) + data


def main():
    sample = (ROOT / 'docs/Бинарные данные ЛР5/uchar10').read_bytes()
    result = run(sample)
    assert result.stdout == bytes.fromhex('01 01 01 02 02 02 03 03 03 04') and not result.stderr, result

    rng = random.Random(5)
    data_sets = [b'', b'\xff', bytes(range(255, -1, -1)), b'\x00\xff' * 513,
                 b'\xff' * 65537, rng.randbytes(65535), rng.randbytes(65536), rng.randbytes(1000003)]
    for data in data_sets:
        result = run(pack(data))
        assert not result.stderr, result.stderr
        assert result.stdout == bytes(sorted(data)), f'wrong result for {len(data)} bytes'

    malformed = [b'', b'\x01\x00', struct.pack('<I', 2) + b'\x00',
                 struct.pack('<i', -1), struct.pack('<I', 537000001)]
    for blob in malformed:
        result = run(blob)
        assert not result.stdout and result.stderr.startswith(b'ERROR: '), result
    print(f'OK: {1 + len(data_sets) + len(malformed)} tests')


if __name__ == '__main__':
    main()
