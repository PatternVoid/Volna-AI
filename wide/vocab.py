"""Extract a fixed, prompt-independent DFlash2 vocabulary from Liquid AI's frequency table."""
from hashlib import sha256
import math
from pathlib import Path
import struct
import sys

DIGEST = 'ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a'
COUNT = 48000


def select(data):
    # Pinned NumPy v1, shape (125033,), little-endian float64, data starts at byte 128.
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError('Не совпала контрольная сумма таблицы частот Liquid AI')
    freq = struct.unpack_from('<125033d', data, 128)
    if not all(math.isfinite(v) and v >= 0 for v in freq):
        raise ValueError('Неверные частоты')
    top = sorted(range(len(freq)), key=freq.__getitem__, reverse=True)[:COUNT]
    return struct.pack(f'<{COUNT}i', *sorted(top))


if __name__ == '__main__':
    Path(sys.argv[2]).write_bytes(select(Path(sys.argv[1]).read_bytes()))
