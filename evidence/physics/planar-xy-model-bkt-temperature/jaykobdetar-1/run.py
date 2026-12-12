"""Square XY temperature. Verify a trivalent cut argument and a local contour cost."""

import gc
import json
import math
import os
from fractions import Fraction as Q
from functools import cache
from itertools import product

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import mpmath as mp
import numpy as np

mp.iv.dps = 60
B = Q(1003, 1000)
C = Q(27, 200)
X = Q(11905691, 10**7)
Y = Q(19381834, 10**7)
W = 8
ROUND = Q(1, 10**6)


def check(ok):
    if not ok:
        raise ArithmeticError("certificate inequality failed")


@cache
def bessel(n, t):
    """Positive series with a geometric tail. All endpoints rational."""
    x = t / 2
    term = x**n / math.factorial(n)
    s = term
    for k in range(1, 29):
        term *= x * x / (k * (k + n))
        s += term
    r = x * x / (29 * (29 + n))
    check(0 <= r < 1)
    return s, s + term * r / (1 - r)


@cache
def ratio(n, t):
    if not n:
        return Q(1), Q(1)
    lo, hi = bessel(abs(n), t)
    a, b = bessel(0, t)
    return lo / b, hi / a


def cut():
    """Termwise lower bounds for all odd incident subsets, m=0,...,4."""
    weights = [
        [tuple(q**p for q in ratio(n, t)) for n in range(6)]
        for t, p in ((X, 1), (X, 1), (Y, 2))
    ]
    for w in weights:
        r = w[1][1]
        check(Q(47, 100) < w[1][0] <= r < Q(52, 100))
        check((1 + r) * r**2 < 1 and r**2 < (1 - r) * (1 - r**3))
    margins = []
    # -1 denotes a cut. The 0 and 1 states denote F_+ and F_-.
    for types in product((-1, 0, 1), repeat=3):
        if -1 not in types or types.count(1) % 2 == 0:
            continue
        margin = -(Q(1, 2) ** types.count(-1))
        for m in range(5):
            factors = []
            for w, k in zip(weights, types):
                if k == -1:
                    z = w[m + 1][0]
                elif m == 0:
                    z = Q(1)
                elif k == 0:
                    z = (w[m][0] + w[m + 1][0]) / (1 + w[1][1])
                else:
                    z = (w[m][0] - w[m + 1][1]) / (1 - w[1][0])
                check(z > 0)
                factors.append(z)
            margin += math.prod(factors)
        margins.append(margin)
    check(len(margins) == 9 and min(margins) > Q(1, 10**8))
    print(
        "cut inequalities",
        len(margins),
        "least margin",
        float(min(margins)),
        flush=True,
    )


def iv(q):
    return mp.iv.mpf(q.numerator) / q.denominator


def constant(x):
    v = float(x.a)
    check(bool(abs(x - mp.iv.mpf(v)) < mp.iv.mpf("1e-15")))
    return v


def clock(m):
    a = [2 * j * mp.iv.pi / m for j in range(m)]
    h = np.array([constant(mp.iv.exp(iv(B) * mp.iv.cos(t))) for t in a])
    check(np.all((h > 0.35) & (h < 3)))
    z = np.array([complex(constant(mp.iv.cos(t)), constant(mp.iv.sin(t))) for t in a])
    return h, h[(np.arange(m)[:, None] - np.arange(m)) % m], z


def scale(a):
    # A common exact power of two. The same scale is used for all entries.
    b = float(a.max())
    check(math.isfinite(b) and b > 0)
    a *= 2.0 ** (-math.frexp(b)[1])
    check(a.min() > 2.0**-200)
    return a


def axis(v, j):
    return v.reshape((1,) * j + (len(v),) + (1,) * (W - 1 - j))


def diagonal():
    """Central moments in the wired diagonal box |u|<=32, 0<=v<16."""
    m = 8
    h, H, z = clock(m)
    shape = (m,) * W

    def step(a, up):
        # even to odd connects old j and j+1 to new j, reverse for odd to even.
        if not up:
            a = np.ascontiguousarray(a.T)
        a = a.reshape(m, -1) * h[:, None]
        for j in range(W):
            a = a.reshape(m, -1).T @ H
            if j < W - 1:
                a.reshape(m, -1, m)[:] *= H[:, None, :]
        a *= h
        a = a.reshape(shape)
        return a if up else np.ascontiguousarray(a.T)

    a = np.ones(shape)
    for j in range(W):
        a *= axis(h * h, j)
    for u in range(-31, 0):
        a = scale(step(a, u % 2 == 1))
    y = step(a, False)
    d = float(np.sum(y * y))
    check(math.isfinite(d) and d > 0)
    j = W // 2

    def marked(i):
        # Shift each signed mark by 1. Only nonnegative transfer products.
        real = step(a * axis(1 + z.real, i), False) - y
        imag = step(a * axis(1 + z.imag, i), False) - y
        return real + 1j * imag

    g = marked(j - 1)
    f = marked(j)
    adj = float(np.sum(y * (g * axis(z.conjugate(), j)).real)) / d
    two = float(np.sum((g.conjugate() * f).real)) / d
    bent = float(np.sum((g * f * axis(z.conjugate() ** 2, j)).real)) / d
    values = {
        canonical(bond(1)): adj,
        canonical(bond(2)): two,
        canonical(combine(bond(1), bond(-1))): bent,
    }
    print("diagonal moments", list(values.values()), flush=True)
    return values


def rotate(a, d):
    return np.roll(a, [d] * a.ndim, axis=tuple(range(a.ndim)))


def exchange(a):
    """Change angular origin between first and second active sites."""
    b = np.empty_like(a)
    for j in range(a.shape[0]):
        b[-j] = rotate(a[j], -j)
    return b


def regular(pin):
    """Horizontal transfer. Retain a central 2 by 3 window and four-site line."""
    m, L = (8, 16) if pin else (11, 14)
    h, H, _ = clock(m)
    offset = int(not pin)
    n = W - offset
    shape = (m,) * n
    # The first three axes are physical rows 2,3,4. Drop the first for free ends.
    order = [2, 3, 4, 0, 1, 5, 6, 7]
    rows = [order.index(j) - offset for j in range(W)]
    ix = [
        np.arange(m).reshape((1,) * j + (m,) + (1,) * (n - 1 - j)) if j >= 0 else 0
        for j in rows
    ]
    v = np.ones(shape)
    for j in range(W - 1):
        v *= h[(ix[j + 1] - ix[j]) % m]
    if pin:
        v *= h[ix[0]] * h[ix[-1]]
    a = v.copy()
    if pin:
        for x in ix:
            a *= h[x]
    q = m ** (3 - offset)

    def step(a, outer=False):
        keep = q if outer else 1
        for _ in range(5 if outer else n):
            a = a.reshape(keep, m, -1).transpose(0, 2, 1).reshape(-1, m) @ H
        a = a.reshape(shape)
        if outer:
            return a
        if not pin:
            r = exchange(a).reshape(m, -1)
            a = exchange((H @ r).reshape(shape))
        a *= v
        return scale(a)

    for _ in range(L - 1):
        a = step(a)
    diag = step(a)
    diag *= a
    diag /= v
    lines = {}
    for k in (2, 3, 4):
        start = (W - k) // 2
        active = rows[start : start + k]
        keep = [j for j in range(n) if j in active]
        w = diag.sum(axis=tuple(j for j in range(n) if j not in keep))
        lines[k] = (w.transpose([keep.index(j) for j in active if j >= 0]), active)
    del diag
    b = step(a, True)
    left = a.reshape(q, -1)
    if pin:
        joint = left @ b.reshape(q, -1).T
    else:
        joint = np.stack(
            [left @ rotate(b, d).reshape(q, -1).T for d in range(m)], axis=1
        )
    joint = joint.reshape((m,) * (6 - offset))
    ids = [
        np.arange(m).reshape((1,) * j + (m,) + (1,) * (joint.ndim - j - 1))
        for j in range(joint.ndim)
    ]
    if not pin:
        ids.insert(0, 0)
    for j in range(3):
        joint *= h[(ids[j] - ids[j + 3]) % m]
    print("wired" if pin else "free", "window", joint.shape, flush=True)
    return lines, joint


def moment(window, m, key):
    lines, joint = window
    w = 1 + max(x for x, y, t in key)
    l = 1 + max(y for x, y, t in key)
    if w == 1:
        p, axes = lines[l]
        powers = [sum(t for x, y, t in key if y == j) for j in range(l) if axes[j] >= 0]
    else:
        check(w == 2 and l <= 3)
        p = joint
        powers = [
            sum(t for x, y, t in key if (x, y) == divmod(j, 3))
            for j in range(6 - p.ndim, 6)
        ]
    check(len(powers) == p.ndim)
    phase = 0
    for j, k in enumerate(powers):
        phase = phase + k * np.arange(m).reshape(
            (1,) * j + (m,) + (1,) * (p.ndim - j - 1)
        )
    vals = np.array([constant(mp.iv.cos(2 * j * mp.iv.pi / m)) for j in range(m)])
    return float(np.sum(p * vals[phase % m])) / float(np.sum(p))


# Finite character algebra. A charge is a triple (x,y,integer power).
D = (1, -1, 1j, -1j)


def combine(*terms):
    powers = {}
    for term in terms:
        for x, y, k in term:
            powers[x, y] = powers.get((x, y), 0) + k
    return tuple(sorted((x, y, j) for (x, y), j in powers.items() if j))


def move(a, d=1, h=0, sign=1, flip=False):
    out = []
    for x, y, j in a:
        v = d * complex(x, -y if flip else y) + h
        out.append((int(v.real), int(v.imag), sign * j))
    return tuple(sorted(out))


def canonical(a):
    if not a:
        return ()
    cand = []
    for d in D:
        for flip in (True, False):
            u = move(a, d, flip=flip)
            h = complex(-u[0][0], -min(y for x, y, j in u))
            cand.append(move(u, h=h, sign=1 if u[0][2] < 0 else -1))
    return min(cand, key=lambda a: (max(x for x, y, k in a), a))


def bond(r, s=0, n=1):
    return combine(((int(r.real), int(r.imag), n), (int(s.real), int(s.imag), -n)))


def put(mapping, k, v):
    mapping[k] = mapping.get(k, 0) + v


def trig(r, sg=1):
    return {bond(r): Q(1, 2), bond(0, r): Q(sg, 2)}


def lin(*terms):
    out = {}
    for q, t in terms:
        for k, u in t.items():
            put(out, k, q * u)
    return out


def mul(f, g):
    h = {}
    for k, x in f.items():
        for m, y in g.items():
            put(h, combine(k, m), x * y)
    return h


def sq(f):
    return mul(f, f)


def cost_polynomial():
    m = lin((1, trig(1)), (-1, trig(-1)))
    # These Fourier polynomials are i times real sines.
    f = lin((1, trig(1, -1)), (-1, trig(-1, -1)))
    raw = lin(
        (B, trig(1)),
        (-2 * B * C, sq(m)),
        (-C * C, sq(f)),
        (-2 * C * C, sq(trig(1, -1))),
    )
    for h in (1, 1j):
        nxt = {move(a, h=h): v for a, v in m.items()}
        raw = lin((1, raw), (B * C * C, mul(trig(h), sq(lin((1, m), (-1, nxt))))))
    # Two zero-mean polynomials by angular integration by parts.
    for a in (bond(0, 1, 2), combine(bond(0, 1), bond(0, -1))):
        q = -C * C / (2 * B)
        put(raw, a, 4 * q)
        for d in D:
            for sg in (-1, 1):
                put(raw, combine(a, bond(d, 0, sg)), -sg * q * B)
    out = {}
    for a, v in raw.items():
        put(out, canonical(a), v)
    return {a: v for a, v in out.items() if v}


# Positive error estimates for simultaneous aliasing at two sites of a free box.
def round_up(x):
    return Q(math.ceil(10**18 * x), 10**18)


@cache
def alias(a, k):
    # Discrete Fourier sum with the zero winding deleted, omitting orders >= 48.
    t = k * B
    tail = 4 * (t / 2) ** 48 / math.factorial(48)
    return round_up(
        tail
        + sum(ratio(n, t)[1] for n in range(-47, 48) if n != a and (n - a) % 11 == 0)
    )


@cache
def adjacent(a, b):
    # Expand the mutual bond, then condition on the remaining fields.
    tail = 4 * Q(3) * (B / 2) ** 25 / math.factorial(25) * 27**2
    return round_up(
        3
        * (
            tail
            + sum(
                round_up(bessel(abs(j), B)[1]) * alias(a + j, 3) * alias(b - j, 3)
                for j in range(-24, 25)
            )
        )
    )


def mesh(key):
    v = W * 28
    charges = [j for x, y, j in key]
    check(sum(charges) == 0 and max(map(abs, charges)) <= 3)
    all_pairs = (v * alias(0, 4) + sum(alias(a, 4) for a in charges)) ** 2 / 2
    edges = 2 * v * adjacent(0, 0) + 4 * sum(adjacent(a, 0) for a in charges)
    edges += sum(adjacent(a, b) for i, a in enumerate(charges) for b in charges[:i])
    return all_pairs + edges


def upper():
    coeffs = cost_polynomial()
    print("terms", len(coeffs), flush=True)
    by_diag = diagonal()
    gc.collect()
    wired = regular(True)
    gc.collect()
    free = regular(False)
    cost = Q(0)
    err = Q(0)
    for key, v in sorted(coeffs.items()):
        if not key:
            cost += v
            continue
        if v < 0:
            y = moment(free, 11, key)
            err += abs(v) * mesh(key)
        elif key in by_diag:
            y = by_diag[key]
        else:
            y = moment(wired, 8, key)
        check(0 < y <= 1)
        cost += v * Q(y)
        err += abs(v) * ROUND
        print(key, v, y)
    print("contour", float(cost), "error", float(err), "upper", float(cost + err))
    # pi < 355/113
    check(cost + err < Q(226, 355))


if __name__ == "__main__":
    cut()
    upper()
    print(json.dumps({"interval": [str(1 / (X + Y)), str(1 / B)]}))
