"""A continuous interval cover for periodic sinks of the classical Henon map."""

import json
from collections import defaultdict

import numpy as np

WINDOW = 97
LIMIT = 102

BOUND = 1.33
minimum, maximum = np.minimum, np.maximum
ARCPAD = 8.0e-15

RADPAD = 5.0e-16
SMALL = 1.0e-190
BATCH = 6000


def pick(lower, upper, t):
    ids = np.flatnonzero(t)
    return lower.take(ids, axis=1, mode="clip"), upper.take(ids, axis=1, mode="clip")


def relax(lower, upper, alive, count, forward):
    # Propagate the delay equation and its signed square roots. Coordinates
    # are in reverse order if forward is false.
    for i in range(1, min(len(lower) - 1, count + 1)):
        lo = lower[i]
        hi = upper[i]
        lp = lower[i - 1]
        hp = upper[i - 1]
        ln = lower[i + 1]
        hn = upper[i + 1]
        if forward:
            z = 1 + 0.3 * hp
            t = 1 + 0.3 * lp
            xlo = t - hn
            xhi = z - ln
        else:
            z = 1 - lp
            t = 1 - hp
            xlo = t + 0.3 * ln
            xhi = z + 0.3 * hn
        rlo = np.sqrt(maximum(0, (xlo - 1e-14) / 1.4))
        rhi = np.sqrt(maximum(0, (xhi + 1e-14) / 1.4))
        lo[:] = maximum(lo, np.where(lo >= 0, rlo, -rhi))
        hi[:] = minimum(hi, np.where(hi <= 0, -rlo, rhi))
        alive &= (lo <= hi) & (xhi >= -1e-14)
        # Clipping protects even the discarded columns against overflow.
        minimum(lo, BOUND, out=lo)
        maximum(hi, -BOUND, out=hi)
        min_square = 1.4 * maximum(maximum(lo, -hi), 0) ** 2
        max_square = 1.4 * maximum(hi, -lo) ** 2
        if forward:
            ln[:] = maximum(ln, t - max_square - 1e-14)
            hn[:] = minimum(hn, z - min_square + 1e-14)
        else:
            ln[:] = maximum(ln, (min_square - z - 1e-14) / 0.3)
            hn[:] = minimum(hn, (max_square - t + 1e-14) / 0.3)
        alive &= ln <= hn
        minimum(ln, BOUND, out=ln)
        maximum(hn, -BOUND, out=hn)


def arc(lower, upper, alive, forward):
    # Enclose the previous variable by me + slope * (x-m) +- rad
    b = 0.3 if forward else -1.0
    s = 1.0 if forward else -0.3
    slope = 0.0
    offset = (lower[0] + upper[0]) * 0.5
    rad = maximum((upper[0] - lower[0]) * 0.5, 0.0) + RADPAD
    m = (lower[1] + upper[1]) * 0.5
    r = maximum((upper[1] - lower[1]) * 0.5, 0.0) + RADPAD
    for i in range(1, len(lower) - 1):
        B = b * slope - 2.8 * m
        A = 1 - 1.4 * m * m + b * offset - 0.7 * r * r
        E = abs(b) * rad + 0.7 * r * r + ARCPAD + 6.0e-15 * r
        lo = lower[i + 1]
        hi = upper[i + 1]
        span = (abs(B) * r + E) * (1.0 + 1.2e-15) + 2e-15
        if forward:
            lo[:] = maximum(lo, A - span)
            hi[:] = minimum(hi, A + span)
        else:
            lo[:] = maximum(lo, (-span - A) / 0.3)
            hi[:] = minimum(hi, (span - A) / 0.3)
        alive &= lo <= hi
        # In the following pass only columns with ok=True matter.
        minimum(lo, BOUND, out=lo)
        maximum(hi, -BOUND, out=hi)
        next_mid = (lo + hi) * 0.5
        next_rad = maximum((hi - lo) * 0.5, 0.0) + RADPAD
        # Pivot only when useful. The other choice is a constant enclosure.
        take = (abs(B) >= (0.125 if forward else 0.0375)) & (E < abs(B) * r)
        recip = 1.0 / np.where(take, B, 1.0)
        mid = m + (s * next_mid - A) * recip
        take &= abs(mid) < 2.75
        slope = np.where(take, s * recip, 0.0)
        offset = np.where(take, mid, m)
        rad = np.where(take, (E + 2e-15) * abs(recip) + 6e-15, r)
        delta = abs(slope) * next_rad + rad + 5e-15
        lower[i] = maximum(lower[i], offset - delta)
        upper[i] = minimum(upper[i], offset + delta)
        alive &= lower[i] <= upper[i]
        minimum(lower[i], BOUND, out=lower[i])
        maximum(upper[i], -BOUND, out=upper[i])
        m = next_mid
        r = next_rad


def strip(lower, upper, b, c):
    # A t_{i-1} = J t_i +- E. Keep it homogeneous even at a vanishing pivot.
    A, J, E = 1.0, 0.0, 1.0
    for i in range(1, len(lower) - 1):
        V = c * A
        T = b * J + V * (lower[i] + upper[i])
        W = (
            b * E
            + abs(V) * (upper[i] - lower[i])
            + 1.5e-14 * (abs(J) + abs(A) + E)
            + SMALL
        )
        drop = W > abs(T) + abs(A)
        J = np.where(drop, 0.0, A)
        A = np.where(drop, 1.0, T)
        E = np.where(drop, 1.0, W)
    lose = abs(A) < 1.0e-80
    den = np.where(lose, 1.0, A)
    q = J / den
    r = E / abs(den)
    pad = 2e-15 * (1.0 + abs(q) + r)
    return np.where(lose, -1.0, maximum(-1.0, q - r - pad)), np.where(
        lose, 1.0, minimum(1.0, q + r + pad)
    )


def mark(lower, upper, mark_index, alive):
    l0, h0 = strip(
        lower[: mark_index + 1],
        upper[: mark_index + 1],
        0.3 * (11.0 / 6) ** 2,
        -1.4 * 11 / 6,
    )
    l1, h1 = strip(
        lower[mark_index:][::-1], upper[mark_index:][::-1], 1 / 0.3, 1.4 / 0.3
    )
    lower[mark_index] = maximum(lower[mark_index], (0.55 * l0 - h1) / 2.8 - 1e-14)
    upper[mark_index] = minimum(upper[mark_index], (0.55 * h0 - l1) / 2.8 + 1e-14)
    alive &= (l0 <= h0) & (l1 <= h1) & (lower[mark_index] <= upper[mark_index])


def contract(lower, upper, mark_index, rounds, count=7):
    for _ in range(rounds):
        if not lower.shape[1]:
            break
        alive = np.ones(lower.shape[1], bool)
        relax(lower, upper, alive, count, True)
        relax(lower[::-1], upper[::-1], alive, count, False)
        arc(lower, upper, alive, True)
        arc(lower[::-1], upper[::-1], alive, False)
        if alive.sum() * 1.35 < len(alive):
            lower, upper = pick(lower, upper, alive)
            alive = np.ones(lower.shape[1], bool)
        mark(lower, upper, mark_index, alive)
        if not alive.all():
            lower, upper = pick(lower, upper, alive)
    assert ((lower <= upper) & (lower >= -BOUND) & (upper <= BOUND)).all()
    return lower, upper


def bisect(lower, upper, peak, origin=False):
    x = np.arange(lower.shape[1])
    lo = lower[peak, x]
    hi = upper[peak, x]
    m = (lo + hi) * 0.5
    if origin:
        m = np.where((lo < 0) & (hi > 0), 0.0, m)
    assert ((lo <= m) & (m <= hi)).all()
    left = lower.copy()
    right = upper.copy()
    left[peak, x] = m
    upper[peak, x] = m
    return np.hstack([lower, left]), np.hstack([upper, right])


def gather(parts, n):
    if not parts:
        return np.empty((n, 0)), np.empty((n, 0))
    if len(parts) == 1:
        return parts[0]
    x, y = zip(*parts)
    return np.hstack(x), np.hstack(y)


def selective(lower, upper, mark_index, rounds, depth, width):
    finished = []
    n = len(lower)
    for _ in range(depth):
        if not lower.shape[1]:
            break
        scaled = (upper - lower) / width[:, None]
        peak = scaled.argmax(axis=0)
        use = scaled[peak, np.arange(len(peak))] > 1
        if not use.any():
            break
        if not use.all():
            finished.append(pick(lower, upper, ~use))
            lower, upper = pick(lower, upper, use)
        lower, upper = bisect(lower, upper, peak[use])
        lower, upper = contract(lower, upper, mark_index, rounds)
    finished.append((lower, upper))
    return gather(finished, n)


def widths(n, mark_index):
    a = np.arange(n)
    w = 10 * np.exp(0.63 * maximum(-1.4 * a, -0.38 * (n - 1 - a)))
    w[mark_index] = 1.2 * max(
        np.exp(-0.54 * mark_index), np.exp(-0.19 * (n - 1 - mark_index))
    )
    return w


def fit(lower, upper, mark_index, cyclic):
    """Choose test multipliers. Correctness holds for any finite choice with the right support."""
    n = len(lower)
    c = (lower + upper) * 0.5
    # Multiplier alpha[marked]=1, cancel the other linear terms approximately
    # by solving the tridiagonal equations, with arbitrary fallback pivots.
    v = np.zeros_like(c)
    w = np.zeros_like(c)
    w[mark_index] = 1
    order = (
        range(mark_index - 1, mark_index - n, -1)
        if cyclic
        else [*range(mark_index - 1, 0, -1), *range(n - 2, mark_index, -1)]
    )
    for i in order:
        den = 3 * v[i + 1] - 28 * c[i]
        den = np.where(abs(den) < 1.0e-10, 1.0e-10, den)
        v[i] = 10 / den
        w[i] = -3 * w[i + 1] / den
    a = np.zeros_like(c)
    a[mark_index] = 1
    for i in reversed(order):
        a[i] = v[i] * a[i - 1] + w[i]
    assert np.max(abs(a)) < 1.0e50
    assert cyclic or ((a[0] == 0) & (a[-1] == 0)).all()
    return a


def projection(lower, upper, mark_index, cyclic=True):
    if not lower.shape[1]:
        return np.zeros(0, bool)
    a = fit(lower, upper, mark_index, cyclic)
    m = ((lower + upper) * 0.5).astype(np.longdouble)
    R = (upper - lower) * 0.5 + 5e-16
    # hat(Y), a rounded linear coefficient, and a conservative upper bound
    # on the linear term at every site.
    p = np.roll(a, -1, axis=0)
    q = np.roll(a, 1, axis=0)
    Y = 3 * p - 10 * q - 28 * a * ((lower + upper) * 0.5)
    aa = abs(a)
    pad = 1e-13 * (aa + abs(p) + abs(q))
    Rsum = ((abs(Y) + pad + 14 * aa * R) * R + 4.0e-17 * aa).sum(axis=0)
    T = a * (10 + 3 * np.roll(m, 1, axis=0) - 10 * np.roll(m, -1, axis=0) - 14 * m * m)
    value = abs(T.sum(axis=0))
    return value <= (Rsum + 4.0e-17 * abs(T).sum(axis=0) + 1e-100) * (1 + 1e-12)


def exact(lower, upper, mark_index):
    if not lower.shape[1]:
        return np.zeros(0, bool)
    a = fit(lower, upper, mark_index, True)
    assert ((lower <= upper) & (lower >= -1.34) & (upper <= 1.34)).all()
    scale = 1 << 61
    left = (lower * scale).astype(np.int64) - 1
    right = (upper * scale).astype(np.int64) + 1
    c = (left + right).astype(object)
    r = (right - left).astype(object)
    a = (a * (scale / np.max(abs(a), axis=0))).astype(np.int64).astype(object)
    scale *= 2
    assert isinstance(c[0, 0], int) and isinstance(a[0, 0], int)
    Y = (3 * np.roll(a, -1, axis=0) - 10 * np.roll(a, 1, axis=0)) * scale - 28 * a * c
    # Exact integer constant and radius of the weighted equation.
    score = abs((10 * a * (scale * scale) + c * (Y + 14 * a * c)).sum(axis=0))
    spread = (abs(Y) * r + 14 * abs(a) * r * r).sum(axis=0)
    return score <= spread


def grow(kmax=WINDOW):
    """Cover the marked phase. All extension choices and cuts are heuristic."""
    ratio, nrounds, depth, bias = 4.65, 2, 3, 0.68
    lower = np.array([[-BOUND], [-0.555], [-BOUND]])
    upper = -lower
    mark_index = 1
    for i in range(3):
        lower, upper = bisect(lower, upper, i, True)
    lower, upper = contract(lower, upper, mark_index, 4)
    groups = {mark_index: (lower, upper)}
    for k in range(len(lower) + 1, kmax + 1):
        parts = defaultdict(list)
        for mark in list(groups):
            x, y = groups.pop(mark)
            for a in range(0, x.shape[1], BATCH):
                left = x[:, a : a + BATCH].copy()
                right = y[:, a : a + BATCH].copy()
                if x.shape[1] < 800 or k < 55:
                    prev = np.full(left.shape[1], (mark * ratio < k))
                elif mark <= k / 6:
                    prev = np.ones(left.shape[1], bool)
                elif mark > k / 3.4:
                    prev = np.zeros(left.shape[1], bool)
                else:
                    coef = fit(left, right, mark, False)
                    prev = abs(coef[1]) > bias * abs(coef[-2])
                for before in (False, True):
                    t = prev == before
                    if not t.any():
                        continue
                    pos = 0 if before else k - 1
                    at = mark + int(before)
                    X, Y = pick(left, right, t)
                    X = np.insert(X, pos, -BOUND, axis=0)
                    Y = np.insert(Y, pos, BOUND, axis=0)
                    X, Y = bisect(X, Y, pos, True)
                    X, Y = contract(X, Y, at, nrounds)
                    if k >= 15:
                        X, Y = selective(X, Y, at, nrounds, depth, widths(k, at))
                    if k >= 78 and X.shape[1]:
                        X, Y = pick(X, Y, projection(X, Y, at, False))
                    if X.shape[1]:
                        parts[at].append((X, Y))
        groups = {at: gather(P, k) for at, P in parts.items()}
        if k in (54, 80, kmax):
            print(
                "Window",
                k,
                "columns",
                sum(a.shape[1] for a, _ in groups.values()),
                flush=True,
            )
    return groups


def folded(lower, upper, mark_index, p, idx):
    n = len(lower)
    # Intersect every group of repeated variables. New sites can have either sign.
    a = np.full((p, len(idx)), -BOUND)
    b = np.full((p, len(idx)), BOUND)
    for i in range(n):
        t = i % p
        maximum(a[t], lower[i, idx], out=a[t])
        minimum(b[t], upper[i, idx], out=b[t])
    a, b = pick(a, b, (a <= b).all(axis=0))
    return a, b, mark_index % p


def around(lower, upper, mark_index, t):
    # Copy both ends to allow changes to propagate across the seam.
    p = len(lower)
    w = min(t, p)
    idx = np.arange(-w, p + w) % p
    left, right = contract(lower[idx], upper[idx], mark_index + w, 1, 2 * w + 2)
    lower = left[w:-w]
    upper = right[w:-w]
    maximum(lower[:w], left[-w:], out=lower[:w])
    minimum(upper[:w], right[-w:], out=upper[:w])
    maximum(lower[-w:], left[:w], out=lower[-w:])
    minimum(upper[-w:], right[:w], out=upper[-w:])
    return pick(lower, upper, (lower <= upper).all(axis=0))


def remove_periodic(lower, upper, mark_index):
    # Each box bounds one full cycle. Work on the two ends together.
    small = []
    for i in range(24):
        if not lower.shape[1]:
            break
        if i % 2 and i < 18:
            lower, upper = bisect(lower, upper, (upper - lower).argmax(axis=0), True)
        lower, upper = around(lower, upper, mark_index, 14 if i < 6 else 24)
        if i % 2 and lower.shape[1]:
            lower, upper = pick(lower, upper, projection(lower, upper, mark_index))
            if lower.shape[1] and i >= 3:
                narrow = (upper - lower).max(axis=0) < 1e-7
                if narrow.any():
                    small.append(pick(lower, upper, narrow))
                    lower, upper = pick(lower, upper, ~narrow)
    if lower.shape[1]:
        small.append((lower, upper))
    a, b = gather(small, len(lower))
    return a, b


def last(lower, upper, mark_index):
    for i in range(12):
        if not lower.shape[1]:
            break
        if i > 0:
            lower, upper = bisect(lower, upper, (upper - lower).argmax(axis=0), True)
        for _ in range(4):
            lower, upper = around(lower, upper, mark_index, 32)
            if not lower.shape[1]:
                break
        if not lower.shape[1]:
            break
        lower, upper = pick(lower, upper, exact(lower, upper, mark_index))
    return lower, upper


def matches(lower, upper, p):
    n = len(lower)
    gap = n - p
    if gap <= 0:
        return np.arange(lower.shape[1])
    q = (gap - 1) // 3
    i = np.flatnonzero((upper[q] >= lower[q + p]) & (upper[q + p] >= lower[q]))
    # Enough to test a few overlaps here as folding tests all of them.
    for a in range(min(gap, 6)):
        if not len(i):
            break
        k = (q + a + 1) % gap
        i = i[(lower[k, i] <= upper[k + p, i]) & (lower[k + p, i] <= upper[k, i])]
    return i


def batches(g, p, anchor, chunk=6200):
    parts = []
    count = 0
    for mark_index, (x, y) in sorted(g.items()):
        idx = matches(x, y, p)
        start = 0
        while start < len(idx):
            take = min(chunk - count, len(idx) - start)
            a, b, k = folded(x, y, mark_index, p, idx[start : start + take])
            parts.append(
                (np.roll(a, anchor - k, axis=0), np.roll(b, anchor - k, axis=0))
            )
            start += take
            count += a.shape[1]
            if count == chunk:
                yield gather(parts, p)
                count = 0
                parts = []
    if count:
        yield gather(parts, p)


def exclude(g, p):
    anchor = min(21, p // 3)
    n = 0
    finals = []
    for lower, upper in batches(g, p, anchor):
        n += lower.shape[1]
        lower, upper = remove_periodic(lower, upper, anchor)
        if lower.shape[1]:
            finals.append((lower, upper))
    lower, upper = gather(finals, p)
    f = lower.shape[1]
    lower, upper = last(lower, upper, anchor)
    if lower.shape[1]:
        raise ArithmeticError(f"{lower.shape[1]} candidates unresolved at period {p}.")
    return n, f


def main():
    if (
        not __debug__
        or np.finfo(float).nmant != 52
        or np.finfo(np.longdouble).nmant < 63
    ):
        raise ArithmeticError("Assertions, binary64 and extended precision required.")
    np.seterr(all="raise", under="ignore")
    assert 100 * BOUND.as_integer_ratio()[0] >= 133 * BOUND.as_integer_ratio()[1]
    assert np.sum(np.ones(10, dtype=np.longdouble)).dtype == np.dtype(np.longdouble)
    g = grow()
    assert sum(a.shape[1] for a, b in g.values()) > 0
    count = fine = 0
    for p in range(1, LIMIT + 1):
        n, f = exclude(g, p)
        count += n
        fine += f
        if p % 10 == 0 or p >= WINDOW - 2:
            print(
                "Through period",
                p,
                "folded",
                count,
                "sent to last stage",
                fine,
                flush=True,
            )
    print(json.dumps({"interval": ["0", "1/" + str(LIMIT + 1)]}))


if __name__ == "__main__":
    main()
