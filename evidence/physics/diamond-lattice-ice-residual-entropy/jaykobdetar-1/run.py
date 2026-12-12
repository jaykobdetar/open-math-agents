# SPDX-License-Identifier: Apache-2.0
"""Upper bound on w for diamond ice. The final pass uses only integers.

The nine-step blocking and central-sector argument are in README.md.
"""

import json
import os
import sys
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np

UPPER = Fraction("1.51024")


def check(x):
    if not x:
        raise ArithmeticError("failed ice certificate")


B = 9
A = 4
K = (3 * B + A + 2) // 2
N = 1 << A
NB = 1 << B
C = [comb(B, p) for p in range(B + 1)]


@lru_cache(None)
def short(s):
    return [(i, z) for i in range(N) for z in range(3) if i.bit_count() + z == s]


@lru_cache(None)
def words(p):
    return [j for j in range(NB) if j.bit_count() == p]


def adj(i, z, j):
    x = i >> (A - 1)
    y = j >> (B - 1)
    for e in (0, 1):
        for Y in (0, 1):
            X = y + z - e - Y
            if 0 <= X <= 1 and 0 <= z - Y <= 1:
                yield (2 * i + X) % N, x + e, (2 * j + Y) % NB


class Local:
    def __init__(self, r):
        base = []
        self.sl = {}
        for p in range(B + 1):
            t = len(base)
            base.extend((i, z, j) for i, z in short(r - p) for j in words(p))
            if len(base) > t:
                self.sl[p] = slice(t, len(base))
        self.n = len(base)
        # Group by out-degree. Column 1 occurs on every row.
        # Columns 2 and 3 each occur on a suffix in this order.
        starts = [list(adj(*s)) for s in base]
        self.order = np.argsort([len(t) for t in starts], kind="stable")
        index = {base[i]: k for k, i in enumerate(self.order)}
        self.back = np.argsort(self.order)
        check(len(index) == self.n)
        check(all(1 <= len(row) <= 3 for row in starts))
        self.cols = [
            np.array(
                [index[starts[i][j]] for i in self.order if j < len(starts[i])], np.intp
            )
            for j in range(3)
        ]
        check(len(self.cols[0]) == self.n and max(map(len, starts), default=0) <= 3)

    def multiply(self, u):
        x = u.take(self.order, axis=0, mode="clip")
        y = np.empty_like(x)
        c0, c1, c2 = self.cols
        for _ in range(B):
            np.take(x, c0, axis=0, out=y, mode="clip")
            if len(c1):
                y[-len(c1) :] += x.take(c1, axis=0, mode="clip")
            if len(c2):
                y[-len(c2) :] += x.take(c2, axis=0, mode="clip")
            x, y = y, x
        np.take(x, self.back, axis=0, out=u, mode="clip")


@lru_cache(None)
def loc(r):
    return Local(r)


# A heuristic table of trial values. Only the positive checked
# integers INT will be used in the proof.
ZERO = 109
LUT = np.geomspace(2.0**-18, 2.0**3, 65536, dtype=np.float32)
INT = (LUT.astype(np.float64) * 2**38).astype(np.uint64)
check(INT.dtype == np.uint64 and int(INT.min()) >= 2048 and int(INT.max()) < (1 << 43))


def map_codes():
    v = np.arange((109 << 14), (130 << 14) + 1, dtype=np.uint32)
    floats = (v << 9).view(np.float32)
    return np.searchsorted((LUT[:-1] + LUT[1:]) * 0.5, floats).astype(np.uint16)


MAP = map_codes()


def pack(v):
    ids = ((v.view(np.int32) + 256) >> 9) - (ZERO << 14)
    return MAP.take(ids, mode="clip")


def allocate():
    n = 0
    grid = {}
    for i, j, k in product(range(B + 1), repeat=3):
        l = len(short(K - i - j - k))
        if l:
            grid[i, j, k] = np.full(
                (l, C[i], C[j], C[k]), int(np.searchsorted(LUT, 1.0)), np.uint16
            )
            n += grid[i, j, k].size
    check(n == sum(comb(A + 3 * B, K - z) for z in range(3)))
    check(n == 866262915)
    return grid, n


def batches(f, grid, size):
    # i,j denote weights of the two unchanged 9-bit words.
    for i in range(B + 1):
        for j in range(B + 1):
            r = K - i - j
            if r < 0 or r > A + 2 + B:
                continue
            l = loc(r)
            step = max(1, size // C[j])
            tiles = {}
            for p in l.sl:
                a = [p, i, j]
                b = a[-f:] + a[:-f] if f else a
                v = grid[tuple(b)].transpose(0, f + 1, (f + 1) % 3 + 1, (f + 2) % 3 + 1)
                check(v.shape[1:] == (C[p], C[i], C[j]))
                tiles[p] = v
            for lo in range(0, C[i], step):
                hi = min(C[i], lo + step)
                yield l, i, j, lo, hi, tiles


def gather(l, j, lo, hi, tiles):
    data = np.empty((l.n, (hi - lo) * C[j]), np.uint16)
    for p, sl in l.sl.items():
        src = tiles[p][:, :, lo:hi, :]
        data[sl].reshape(src.shape)[:] = src
    return data


def propose(grid):
    # These vectors merely suggest unsigned 16-bit codes for the integer pass.
    scale = np.float32(1 / 1.510205 ** (2 * B))
    for lap in range(10):
        for f in (2, 1, 0):
            for l, _, j, lo, hi, tiles in batches(f, grid, 288):
                data = gather(l, j, lo, hi, tiles)
                u = LUT.take(data, mode="clip")
                l.multiply(u)
                u *= scale
                b = pack(u)
                for p, sl in l.sl.items():
                    dst = tiles[p][:, :, lo:hi, :]
                    dst[:] = b[sl].reshape(dst.shape)
        print("proposal sweep", lap + 1, file=sys.stderr, flush=True)


def certify(grid, n):
    # Read from the unmodified vector at (U,V,W). Multiplication
    # by the small transfer nine times produces rows at (W,U,V).
    seen = 0
    bound = 0
    for l, i, j, lo, hi, tiles in batches(2, grid, 128):
        codes = gather(l, j, lo, hi, tiles)
        u = INT.take(codes, mode="clip")
        l.multiply(u)
        for p, sl in l.sl.items():
            src = grid[p, i, j][:, :, lo:hi, :]
            codes[sl].reshape(src.shape)[:] = src
        t = INT.take(codes, mode="clip")
        # ceil(2^15 u / t) without forming the large numerator
        level = (u // t) * 32768 + (((u % t) << 15) + t - 1) // t
        bound = max(bound, int(level.max()))
        seen += codes.size
    print("rows and multiplier numerator", seen, bound, file=sys.stderr)
    check(seen == n and Fraction(bound, 32768) <= UPPER ** (2 * B))


if __name__ == "__main__":
    grid, n = allocate()
    propose(grid)
    certify(grid, n)
    print(json.dumps({"interval": ["3/2", str(UPPER)]}))
