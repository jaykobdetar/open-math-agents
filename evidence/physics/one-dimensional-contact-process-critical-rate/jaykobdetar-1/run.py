"""A supermartingale certificate for the basic contact process on Z. See README.md."""

import json
from fractions import Fraction as Q
from math import isqrt, lcm

import numpy as np

SIGMA = Q(25, 100)
RANK, BLOCK, LAST_D, LAST_V, HISTORY, SPLIT = 5, 6, 4, 5, 6, 4
RATE, FIRST, SECOND = list(map(Q, ["1.7289612", "0.3709322071", "0.554170965"]))
DIAGONAL = list(
    map(Q, ["-0.0835074553", "0.0093936779", "0.0021628794", "-0.0014252634"])
)
GAMMA, TAU, THETA = list(map(Q, ["0.5587651098", "3.484426757", "0.0383974312"]))
PROFILE = list(map(Q, ["-3.8557634581", "-2.4583392534", "8.7327969578"]))
SKEW = list(
    map(
        Q,
        [
            "0.0865372258",
            "-0.0115041761",
            "-0.0007268207",
            "0.0010497808",
            "-0.0652115987",
            "0.0098302516",
            "0.0015310561",
            "-0.0049076582",
            "-0.0033411179",
            "-0.0126871175",
        ],
    )
)
SMOOTH = list(
    map(
        Q,
        [
            "0.2330791145",
            "0.2370972533",
            "0.2456489255",
            "0.2513330366",
            "0.2496406754",
        ],
    )
)
RATIOS = list(
    map(
        Q,
        ["0.1130394763", "0.1060929086", "0.1274495393", "0.168671996", "0.1786595023"],
    )
)
ETA, CAP = list(map(Q, ["0.114531349", "0.3721123677"]))
MEMORY = list(map(Q, ["0.6317491519", "12.3573258554", "-2.9684562109"]))

# Sequence indices start at zero. A full state begins with s and p.
# In centered coordinates only p precedes the sequence.
EDGE = max(RANK + 1, LAST_D, LAST_V)
FAR = EDGE + 5
ORDER = FAR + 2 * SPLIT
START = max(5, EDGE + 2)
BOUNDARY = START + BLOCK - 1
SIZE = max(ORDER + HISTORY, BOUNDARY + BLOCK) + 4


def eye(n):
    return np.eye(n, dtype=object)


def zeros(*shape):
    return np.zeros(shape, dtype=object)


def integer_rows(a):
    """Independently multiply each rational row by a positive denominator."""
    result = zeros(*a.shape)
    for i, row in enumerate(a):
        den = lcm(*(x.denominator for x in row))
        result[i] = [x.numerator * (den // x.denominator) for x in row]
    return result


def integer_matrix(a):
    den = lcm(*(x.denominator for x in a.flat))
    return np.array(
        [x.numerator * (den // x.denominator) for x in a.flat], dtype=object
    ).reshape(a.shape)


def operators():
    n = SIZE
    d = [1 - RATE * FIRST, *DIAGONAL] + [Q(0)] * (n - LAST_D - 1)
    h = FIRST * (1 / RATE - FIRST)
    p0 = h * (RATE * SECOND - d[0] - d[1]) / FIRST
    a = [FIRST, SECOND]
    b = [h, (p0 + SECOND * d[1]) / RATE]
    for i in range(2, n):
        a.append(a[-1] + (d[i - 1] + d[i]) / RATE)
        b.append(b[-1] + a[-1] * d[i] / RATE)
    assert min(a) > 0 and min(b) > 0
    assert len(set(a[LAST_D + 1 :])) == len(set(b[LAST_D:])) == 1
    w = [Q(1)]
    for v in b[:-1]:
        w.append(16 * w[-1] * v)
    w = np.array(w, dtype=object)
    alpha = w[1]

    def adj(X):
        return (X.T * w) / w[:, None]

    I = eye(n)
    e = I[0]
    lower = np.eye(n, k=-1, dtype=object) * Q(1, 4)
    T = np.diag(a) + lower + np.diag([4 * v for v in b[:-1]], 1)
    P = (
        np.diag(d)
        - RATE * lower
        + np.diag([4 * p0] + [4 * RATE * v for v in b[1:-1]], 1)
    )
    assert (T == adj(T)).all()
    assert (P @ e == e - RATE * T @ e).all()

    # The bottom diagonal of TP touches the truncation and is never used.
    def skew_tp():
        TP = T @ P
        assert not (TP + adj(TP))[:-1, :-1].any()

    skew_tp()
    R = I[1 : RANK + 1].copy()
    R[0, 0] = -1 / (4 * FIRST)
    skew = zeros(RANK, RANK)
    skew[np.triu_indices(RANK, 1)] = SKEW
    skew = skew - skew.T
    assert not (R @ T @ e).any()
    P += (R.T @ skew @ R @ T) / w[:, None]
    skew_tp()
    assert (P @ e == e - RATE * T @ e).all()
    K = P + adj(P)
    assert not K[EDGE + 1 :].any() and not K[:, EDGE + 1 :].any()
    c = e - K @ e
    m = c[0]
    assert m > 0 and THETA > 0 and GAMMA > 0
    v = zeros(n)
    for i, value in enumerate([Q(1), TAU, *PROFILE], 1):
        v[i] = value / 4 ** (i - 1)
    assert v[0] == 0
    E = T + (I - T) @ K
    A = zeros(n + 2, n + 2)
    A[2:, 2:] = T
    B = zeros(n + 2, n + 2)
    B[0, 2:] = c * w / m
    B[1, 1] = GAMMA
    B[1, 2:] = v * w / alpha
    B[2:, 0] = (I - T) @ c
    B[2:, 1] = -THETA * (I - T) @ v
    B[2:, 2:] = E
    one = np.r_[1, 0, e]
    assert (B @ one == one).all()
    assert (A[START + 2 :] == B[START + 2 :]).all()
    J = B[1:, 1:].copy()
    J[1] -= B[0, 1:]
    U = A[1:, 2:]
    pi = eye(n + 2)[1:].copy()
    pi[1, 0] = -1
    assert (pi @ B == J @ pi).all()
    S = -np.outer(c, c * w) / m - adj(E) @ P + RATE * K @ T
    F = zeros(n, n + 1)
    F[:, 0] = -THETA * (v * w) @ (RATE * T - (I - T) @ P - GAMMA * I)
    F[:, 1:] = (S + THETA * np.outer(v, v * w) / alpha).T * w
    Z = zeros(n + 1, n + 1)
    Z[1:, 1:] = w[:, None] * (P - adj(P)) * Q(1, 2)
    assert not (Z + Z.T).any()
    D = F - U.T @ Z
    M = Z @ J - J.T @ Z
    # D,M vanish outside the leading corner by the constant-stencil
    # argument. Discard all values involving the artificial far boundary.
    assert not D[FAR + 1 : -2, :-2].any() and not D[:-2, FAR + 2 : -2].any()
    assert not M[FAR + 2 : -2, :-2].any() and not M[:-2, FAR + 2 : -2].any()
    D[FAR + 1 :] = 0
    D[:, FAR + 2 :] = 0
    M[FAR + 2 :] = 0
    M[:, FAR + 2 :] = 0
    return a, b, m, T, A, B, J, U, D, M, F, alpha


def green(a, b, m):
    # Choose a rational near the minimizing positive root for the tail.
    y = [Q(0)] * (LAST_D + 2)

    y[-1] = Q(isqrt(10**16 * b[-1].denominator // b[-1].numerator), 10**8)
    assert 1 + a[-1] * y[-1] + b[-1] * y[-1] ** 2 <= y[-1]
    for i in range(LAST_D, -1, -1):
        y[i] = 1 / (1 - a[i] - b[i] * y[i + 1])
    assert min(y) > 0
    assert all(
        4 * shift(i) * b[i] * y[min(i + 1, len(y) - 1)] <= 1 for i in range(1, len(b))
    )
    assert (1 + m) / (m + y[0]) >= Q(1, 3)
    print("Green majorant and survival probability at least 1/3 checked.")


def shift(i):
    return SMOOTH[i - 1] if i <= len(SMOOTH) else SIGMA


def ratios(i):
    return 4 * RATIOS[i] if i < 5 else 8 * ETA * i / (i + 1)


def generate(through):
    assert START > len(SMOOTH) + 1 and min(SMOOTH) > 0
    assert all(v > 0 for v in RATIOS) and 0 < 8 * ETA * SIGMA < 1 and CAP >= RATIOS[0]
    assert all(sum(MEMORY[:i]) >= 0 for i in (1, 2, 3))
    e = eye(SIZE + 2)
    rays = [e[0] + e[2]]
    f = zeros(SIZE + 2)
    f[3] = Q(1)
    for j in range(1, through + 1):
        if j > 1:
            f[j + 2] = f[j + 1] / ratios(j - 1)
        for delta in (0, ratios(0), 4 * CAP):
            g = f.copy()
            for i in range(1, SIZE - 1):
                g[i + 3] -= shift(i) * f[i + 2]
            g[2] = max(delta, ratios(0))
            g[0] = g[2] - delta
            rays.append(g)
            with_memory = g.copy()
            with_memory[1] = sum(MEMORY[: min(3, j)])
            rays.append(with_memory)
    return integer_rows(np.array(rays, dtype=object))


def check_cone(a, b, T, A, B):
    # Beyond the final irregular row every letter uses the same stencil.
    assert a[-1] >= 2 * ETA and b[-1] >= 4 * ETA**2
    h = BOUNDARY
    n = h + BLOCK + 3
    rays = generate(h + BLOCK)[:, :n]
    e = eye(n)
    smooth = e[2:].copy()
    for i in range(2, n - 2):
        smooth[i] += shift(i - 1) * smooth[i - 1]
    s, p = e[:2]
    diff = smooth[0] - s
    m0, m1, m2 = MEMORY
    mem = (
        m0 * smooth[1]
        + m1 * ratios(1) * smooth[2]
        + m2 * ratios(1) * ratios(2) * smooth[3]
    )
    rows = [s, p, mem - p, diff, 4 * CAP * smooth[1] - diff]
    rows.extend(smooth[i] - ratios(i) * smooth[i + 1] for i in range(h))
    tests = integer_rows(np.array(rows, dtype=object))
    # Compare the geometric correction at h against the constant tail.
    # The left and right sides need the same scale.
    mix = eye(SIZE)[h]
    for _ in range(BLOCK):
        mix = mix @ T
    assert not mix[n - 2 :].any()
    delta, base = integer_matrix(np.vstack([smooth[h], mix[: n - 2] @ smooth]))
    seed = rays @ base
    letters = []
    for letter in (A, B):
        u = letter[:n, :n]
        den = lcm(*(v.denominator for v in u.flat))
        letters.append((integer_matrix(u).T, den))

    def walk(y, den, depth):
        if depth:
            for op, scale in letters:
                walk(y @ op, den * scale, depth - 1)
        else:
            assert (y @ tests.T >= 0).all()
            assert (y @ delta >= den * seed).all()

    walk(rays, 1, BLOCK)
    print("Cone:", len(rays) * (2**BLOCK), "images checked.", flush=True)


# First quantize each input row and the matrix at HIGH precision.
# Quantize their product and the right-hand rows at SCALE. The final
# signs use checked integer error bounds, with an exact fallback.
HIGH = 1 << 80
SCALE = 1 << 29


def quantize(rows, scale, dtype):
    out = np.empty(rows.shape, dtype=dtype)
    for i, row in enumerate(rows):
        den = max(1, max(abs(v) for v in row))
        out[i] = [int(v) * scale // den for v in row]
    return out


def certify(left, matrix, right):
    m = integer_matrix(matrix)
    rows = m.any(axis=1).astype(bool)
    cols = m.any(axis=0).astype(bool)
    assert rows.any() and cols.any()
    a = left[:, rows]
    b = right[:, cols]
    mat = m[rows][:, cols]
    k, r = mat.shape
    assert r * SCALE**2 < 2**63
    approx = quantize(mat.reshape(1, -1), HIGH, object).reshape(k, r)
    prod = quantize(a, HIGH, object) @ approx
    # The numerator of each exact entry, in the same units as prod,
    # is within 2*k*HIGH of the integer used here.
    assert all(max(abs(v) for v in row) >= 2 * k * HIGH * SCALE for row in prod)
    x = quantize(prod, SCALE, np.int64)
    y = quantize(b, SCALE, np.int64).T.copy()
    count = 0
    for i in range(0, len(x), 256):
        small = x[i : i + 256] @ y
        # The errors on individual factors are at most 2 and 1.
        # Bound a product by expanding around the integer left factor
        # and exact right factor, both of magnitude at most SCALE.
        ii, jj = np.where(small < 3 * r * SCALE)
        count += len(ii)
        exact = {}
        for u, v in zip(ii.tolist(), jj.tolist()):
            if u not in exact:
                exact[u] = a[i + u] @ mat
            assert exact[u] @ b[v] >= 0
    return len(x) * len(b), count


def check_gaps(A, B, J, U, D, M, F, alpha):
    # Only leading sequence indices 0,...,ORDER are needed. Powers
    # acting on the finite corner have enough room before SIZE.
    g = generate(ORDER + HISTORY)
    for _ in range(HISTORY):
        g = np.vstack([g @ integer_matrix(letter).T for letter in (A, B)])
    g = g[:, 1 : ORDER + 3]
    # In the long-gap inequalities use all rays. Drop the zero
    # projection of the vacuum on the centered side.
    base = generate(ORDER)
    seq = base[:, 2 : ORDER + 3]
    centered = base[1:, 1 : ORDER + 3].copy()
    centered[:, 1] -= base[1:, 0]
    powers = [U]
    for i in range(2 * SPLIT):
        powers.append(J @ powers[-1])
    checked = fallback = 0
    for n in range(2 * SPLIT):
        R = D @ powers[n]
        R += R.T.copy()
        for i in range(n):
            R += powers[i].T @ M @ powers[n - 1 - i]
        assert not R[ORDER + 1 :].any() and not R[:, ORDER + 1 :].any()
        # Independently check the unsplit formula on the leading block.
        direct = F @ powers[n]
        assert (
            R[: ORDER + 1, : ORDER + 1] == (direct + direct.T)[: ORDER + 1, : ORDER + 1]
        ).all()
        row = powers[n + 1][0] * THETA * alpha * GAMMA * Q(1, 2)
        assert not row[ORDER + 1 :].any()
        H = zeros(ORDER + 2, ORDER + 2)
        H[0, 1:] = row[: ORDER + 1]
        H[1:, 0] = H[0, 1:]
        H[1:, 1:] = R[: ORDER + 1, : ORDER + 1]
        c, f = certify(g, H, g)
        checked += c
        fallback += f
    E = D.copy()
    power = eye(SIZE + 1)
    for i in range(SPLIT):
        E = E @ J + powers[i].T @ M
        power = power @ J
    border = E @ power
    middle = power.T @ M @ power
    assert not border[ORDER + 1 :].any() and not border[:, ORDER + 2 :].any()
    assert not middle[ORDER + 2 :].any() and not middle[:, ORDER + 2 :].any()
    for l, m, r in [
        (seq, border[: ORDER + 1, : ORDER + 2], centered),
        (centered, middle[: ORDER + 2, : ORDER + 2], centered),
    ]:
        c, f = certify(l, m, r)
        checked += c
        fallback += f
    print("Gap tests:", checked, "including", fallback, "direct integer fallbacks.")


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for verification")
    assert RATE > 0
    a, b, m, T, A, B, J, U, D, M, F, alpha = operators()
    green(a, b, m)
    check_cone(a, b, T, A, B)
    check_gaps(A, B, J, U, D, M, F, alpha)
    print(json.dumps({"interval": ["15517/10000", str(RATE)]}))


if __name__ == "__main__":
    main()
