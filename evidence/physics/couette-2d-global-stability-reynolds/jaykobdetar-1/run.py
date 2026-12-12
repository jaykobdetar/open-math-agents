"""A chain of absorbing ellipsoids for two-dimensional plane Couette flow."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import itertools
import json
from fractions import Fraction as F
from math import isqrt

import numpy as np


def check(ok):
    if not ok:
        raise ArithmeticError("certificate mismatch")


def mag(x):
    return np.abs(x.real) + np.abs(x.imag) if np.iscomplexobj(x) else np.abs(x)


eps = 2.0**-47
pad = 1.0e-220


class B:
    """Complex disks in the l1 norm on real and imaginary parts."""

    __array_priority__ = 10000

    def __init__(self, c, r=0.0):
        self.c = np.asarray(c, dtype=complex if np.iscomplexobj(c) else float)
        self.r = np.broadcast_to(np.asarray(r, dtype=float), self.c.shape)

    def __getitem__(self, key):
        return B(self.c[key], self.r[key])

    def __neg__(self):
        return B(-self.c, self.r)

    @property
    def H(self):
        return B(self.c.conj().T, self.r.T)

    @property
    def conj(self):
        return B(self.c.conj(), self.r)

    @property
    def re(self):
        return B(self.c.real, self.r)

    @property
    def im(self):
        return B(self.c.imag, self.r)

    def __add__(self, Y):
        y = ball(Y)
        c = self.c + y.c
        r = (self.r + y.r + eps * mag(c)) * (1 + eps) + pad
        return B(c, r)

    __radd__ = __add__

    def __sub__(self, y):
        return self + -ball(y)

    def __rsub__(self, y):
        return ball(y) + (-self)

    def __mul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        r = (a * (y.r + eps * b) + self.r * (b + y.r)) * (1 + 4 * eps) + pad
        return B(self.c * y.c, r)

    __rmul__ = __mul__

    def __matmul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        q = eps * (self.c.shape[-1] + 1)
        r = (a @ (y.r + q * b) + self.r @ (b + y.r)) * (1 + 4 * q) + pad
        return B(self.c @ y.c, r)

    def reciprocal(self):
        x = self.c
        check(x.ndim == 0 and not np.iscomplexobj(x) and x > self.r)
        d = 1.0 / x
        return B(d, (d * self.r / (x - self.r) + eps * d) * (1 + 4 * eps) + pad)

    def upper(self):
        return float(np.nextafter(self.c + self.r, np.inf))

    def lower(self):
        return float(np.nextafter(self.c - self.r, -np.inf))

    def sym(self):
        return (self + self.H) * 0.5


def ball(x):
    return x if isinstance(x, B) else B(x)


def vec(x):
    a = np.asarray(x)
    check(np.max(abs(a), initial=0) < 2**53 and a.dtype.kind in "iu")
    return B(a.astype(float) * 2.0**-35)


def scalar(x):
    return vec([x])[0]


def rational(x):
    u = float(x)
    return B(u, abs(u) * eps + pad)


def sqroot(x):
    check(x.lower() > 0)
    a = np.sqrt(x.c)
    return B(a, (x.r / a + eps * a) * (1 + 4 * eps) + pad)


def exactroot(x):
    q = 1 << 52
    a = isqrt(x.numerator * q * q // x.denominator)
    check(0 <= a < 2**53)
    return B(a / q, 2.0**-52)


def atan(q):
    return sum(F((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(19))


def wave():
    # Alternating Machin series with the truncation and conversion covered.
    w = (16 * atan(5) - 4 * atan(239)) * F(2000, 1659)
    return B(float(w), 2**-48)


def outer(a, b):
    a = ball(a)
    b = ball(b)
    return a[:, None] * b[None, :]


def zero(n):
    return B(np.zeros((n, n)))


def hcat(a, b):
    return B(np.hstack((a.c, b.c)), np.hstack((a.r, b.r)))


def patch(A, rows, cols, T):
    key = np.ix_(rows, cols)
    v = A[key] + T
    A.c[key] = v.c
    A.r[key] = v.r


def blank(n):
    t = zero(n)
    t.r = t.r.copy()
    return t


def tangent_arc(t):
    # Rational outer polygon: adjacent tangent intersections plus axis points.
    v = []
    for h, k in t:
        d = h * h + k * k
        v.append((F(h * h - k * k, d), F(2 * h * k, d)))
    out = [v[0]]
    for (a, b), (c, d) in itertools.pairwise(v):
        e = a * d - b * c
        check(e > 0)
        out.append(((d - b) / e, (a - c) / e))
    return out + [v[-1]]


def cover():
    check(
        POLAR[0] == AZIMUTH[0] == [1, 0]
        and POLAR[-1] == [1, 1]
        and AZIMUTH[-1] == [0, 1]
    )
    check(all(h >= 0 and k >= 0 for h, k in POLAR + AZIMUTH))
    a = tangent_arc(POLAR)
    b = tangent_arc(AZIMUTH)
    return [(F(0), F(0), F(0)), (F(1), F(0), F(0))] + [
        (x, y * f, y * g) for x, y in a[1:] for f, g in b
    ]


def asrat(matrix):  # entries already known to be rational
    c = np.array(matrix, dtype=float)
    return B(c, eps * np.abs(c) + pad)


def gaunt(d, n):
    # Triple products of ordinary P_i on [-1/2,1/2] evaluated at 2y
    out = np.zeros((n * n, d))
    for i in range(n):
        v = [F(int(i == j), 2 * i + 1) for j in range(n + d)]
        last = [F(0)] * len(v)
        for k in range(d):
            out[i * n : i * n + n, k] = list(map(float, v[:n]))
            if k == d - 1:
                break
            t = []
            for j in range(len(v) - 1):
                z = ((j + 1) * v[j + 1] + j * v[j - 1]) / (2 * j + 1)
                t.append(((2 * k + 1) * z - k * last[j]) / (k + 1))
            last, v = v, t
    return B(out, eps * np.abs(out) + pad)


def bernstein(d):
    M = []

    def raise1(row, a=F(1), b=F(1)):
        n = len(row)
        return [
            ((n - k) * a * x + k * b * y) / n
            for k, (x, y) in enumerate(zip(row + [F(0)], [F(0)] + row))
        ]

    for i in range(32):
        a = F(i - 16, 16)
        b = a + F(1, 16)
        # P_0 and P_1 on this subinterval in Bernstein form
        p = [[F(1)], [a, b]]
        for k in range(1, d - 1):
            t = raise1(p[-1], a, b)
            u = raise1(raise1(p[-2]))
            p.append([((2 * k + 1) * x - k * y) / (k + 1) for x, y in zip(t, u)])
        for r in range(d):
            while len(p[r]) < d:
                p[r] = raise1(p[r])
        M.extend(zip(*p))
    return asrat(M)


class Forms:
    """Fixed trial space and exact-polynomial formulas with interval bounds.
    Fields use ordinary Legendre coefficients. Positive k blocks contain
    real coordinates followed by imaginary coordinates. Indices k and -k
    share the same real degrees of freedom.
    """

    def __init__(self, N, K, d):
        self.N = N
        self.K = K
        self.d = d
        self.alpha = wave()
        self.n = N + 3
        self.dim = N + 2 * K * (N - 1)
        n = self.n
        J = np.arange(n)
        u = np.sqrt(2 * J + 1.0)
        self.root = B(u, u * eps)
        P = np.zeros((n, n))
        for i in range(1, n - 1):
            x = F(1, 2 * (2 * i + 1))
            P[i + 1, i] = float(x)
            P[i - 1, i] = -float(x)
        # Ordinary P coefficients per unit orthonormal input
        self.P = B(P, np.abs(P) * eps + pad)
        self.inj = B(np.eye(n)) * self.root[None, :]
        self.I = self.P @ self.inj
        self.II = self.P @ self.I
        self.gaunt = gaunt(d, n)
        self.bern = bernstein(d)
        self.measure = B(1 / (2 * J + 1.0), eps / (2 * J + 1.0))

        self.mass = B(np.diag(self.measure.c), np.diag(self.measure.r))
        self.coord = self.mult(B(np.eye(d)[:, 1] * 0.5))
        self.ids = {0: np.arange(N)}
        self.fields = {0: (self.I[:, 1 : N + 1], B(np.zeros((n, N))))}

        self.l = [B(np.zeros((N, N)))]
        self.g = [self.gram(self.fields[0][0])]
        self.diff = [B(np.eye(N))]
        self.proj = [B(np.eye(N))]
        self.zeta = B(np.array([1j**i for i in range(N - 1)])) * exactroot(F(1, 2))
        for k in range(1, K + 1):
            a = self.alpha * k
            ids = N + np.arange((2 * k - 2) * (N - 1), 2 * k * (N - 1))
            self.ids[k] = self.ids[-k] = ids
            X = self.extend(self.I)
            Y = self.extend(self.II) * (-1j) * a
            self.fields[k] = (X, Y)
            self.fields[-k] = (X.conj, Y.conj)
            xg = self.gram(X) * 2
            yg = self.gram(Y) * 2
            self.g.append(xg + yg)
            L = (X.H @ (self.coord @ X) + Y.H @ (self.coord @ Y)) * (1j) * a + X.H @ (
                self.mass @ Y
            )
            self.l.append(2 * L.re)
            # The identity pays for all the highest y derivatives.
            E = B(np.eye(len(ids)))
            self.diff.append(E + a * a * (2 * xg + yg))
            self.proj.append(
                E + a * a * (4 * self.gram(X, N) + 2 * self.gram(Y, N - 1))
            )

    def extend(self, H):
        u = H[:, 2 : self.N + 1] * self.zeta[None, :]
        return hcat(u, 1j * u)

    def mult(self, c):
        a = self.gaunt @ c[: self.d]
        return B(a.c.reshape(self.n, self.n), a.r.reshape(self.n, self.n))

    def gram(self, X, j=None):
        Y = X[:j, :]
        return (Y.H @ (Y * self.measure[:j, None])).re

    def coeffs(self, k, c):
        t = c * self.zeta[: len(c.c)]
        a = self.alpha * k
        ids = np.arange(2, 2 + len(c.c))
        H = self.inj[:, ids] @ t
        X = self.I[:, ids] @ t
        Y = self.II[:, ids] @ t
        return 1j * a * X, 0.5 * (H + a * a * Y)

    def mono(self, x):
        check(np.max(mag(x.c[self.d :]), initial=0.0) == 0.0)
        return self.bern @ x[: self.d]

    def sup(self, x):
        y = self.mono(x)
        return B(
            float(np.max(np.sqrt(y.c.real**2 + y.c.imag**2) + y.r)) * (1 + 1.0e-10)
            + 1.0e-12
        )

    def stress(self, k, c):
        """Two real Reynolds-stress forms and a Bernstein supremum."""
        f, g = self.coeffs(k, c)
        bound = max(self.sup(f + 1j * g).c, self.sup(f - 1j * g).c)
        u = self.mult(f)
        v = self.mult(g)
        Re = blank(self.dim + 1)
        Im = blank(self.dim + 1)
        for i in range(-self.K, self.K - k + 1):
            j = i + k
            x, y = self.fields[i]
            X, Y = self.fields[j]
            h = X.H @ (u @ x + v @ y) + Y.H @ (v @ x - u @ y)
            patch(Re, self.ids[j], self.ids[i], 2 * h.re)
            patch(Im, self.ids[j], self.ids[i], -2 * h.im)
        return Re.sym(), Im.sym(), B(bound)


def sparse(dim, indices, value):
    ve = np.zeros(dim)
    ve[indices] = value.c
    check(np.all(value.r == 0))
    return B(ve)


def scatter(t, a, i):
    x = B(np.zeros(a))
    x.r = x.r.copy()
    x.c[i] = t.c
    x.r[i] = t.r
    return x


def component(H, p, im):
    n = H.N
    if p == 0:
        return H.ids[0]
    return H.ids[p][(n - 1) * im : (n - 1) * (im + 1)]


class Stage:
    """Build the form at r=0 (E) and the affine pencil at r=470 (A).
    A[5] is constant. A[1], A[3], A[4] multiply the three gauged moments.
    The last column and row of each matrix homogenize its affine part.
    """

    def __init__(self, H, prev, row, final):
        self.H = H
        d = H.dim
        N = H.N
        b, s, w, u, v, j, l, Fij, rho = row
        check(len(w) == 7 and len(u) == 7 and len(v) == 6 and N >= 20 and H.d >= 15)
        check(all(r >= 0 for r in rho) and PHASE == 15000)
        if final:
            check(b == s == 0 and not any(w) and not rho)
        else:
            check(b > 2**14 and s > 0)
        self.final = final
        self.rho = rho
        self.b = b = scalar(b)
        self.s = s = scalar(s)
        self.delta = delta = B(2.0**-16 if final else 0.0)
        self.w = w = sparse(N, np.arange(1, 14, 2), vec(w))
        self.m = {1: scalar(j), 2: scalar(l)}
        self.v = {}
        self.norm = {}
        self.Wp = H.inj[:, 1 : N + 1] @ w
        self.bound = {0: H.sup(B(np.eye(H.n)[:, 0]) - self.Wp), 1: B(0.0), 2: B(0.0)}
        T = H.mult(self.Wp)
        z = B(np.eye(d + 1)[d])
        ell = {5: z}
        self.A = {k: blank(d + 1) for k in (1, 3, 4, 5)}
        self.E = blank(d + 1)
        self.S = blank(d + 1)
        for k, ix in H.ids.items():
            if k < 0:
                continue
            G = H.g[k]
            D = H.proj[k]
            L = H.l[k]
            A = D - (s * 0.5 + delta) * G
            C = L.sym()
            if k:
                X, Y = H.fields[k]
                C = C - (2 * (X.H @ (T @ Y)).re).sym()
            P = G
            if k in (1, 2):
                i = 2 * k - 1
                co = vec(u if k == 1 else v)
                m = self.m[k]
                active = bool(np.any(co.c))
                check(
                    (active and prev is not None and m.c > 0)
                    or (not active and m.c == 0)
                )
                if active:
                    rt, it, self.bound[k] = H.stress(k, co)
                    self.A[i] = rt * (R * m)
                    if k == 2:
                        self.A[i + 1] = it * (R * m)
                for ii in (0, 1):
                    a = sparse(len(ix), ii * (N - 1) + np.arange(len(co.c)), co)
                    self.v[i + ii] = a
                    h = G @ a
                    self.norm[i + ii] = a @ h
                    check(self.norm[i + ii].upper() < 1.0)
                    if active:
                        ap = prev.v[i + ii]
                        cross = h @ ap
                        e = a @ h + cross * cross * (1 - prev.norm[i + ii]).reciprocal()
                        check((m * m - prev.b * prev.b * e).lower() > 0.0)
                        if i + ii != 2:
                            ell[i + ii] = scatter(h * m.reciprocal(), d + 1, ix)
                    A = A - outer(h, H.diff[k] @ a - s * 0.5 * h).sym()
                    C = C - outer(h, L.H @ a).sym()
                    if i + ii == 2:
                        A = A + PHASE * outer(h, h)
                    P = P - outer(h, h)
            patch(self.E, ix, ix, A)
            patch(self.A[5], ix, ix, A + R * C)
            patch(self.S, ix, ix, P * 0.5)
        gw = H.g[0] @ w
        ww = w @ gw
        hz = scatter(w - s * gw, d + 1, H.ids[0])
        # positive gap to guarantee finite-time entry
        goal = b - 2.0**-23
        shift = outer(z, hz).sym() + outer(z, z) * (s * 0.5 * (goal * goal - ww))
        self.E = self.E + shift
        self.A[5] = self.A[5] + shift
        self.S = (
            self.S
            + outer(z, scatter(gw, d + 1, H.ids[0])).sym()
            + outer(z, z) * (0.5 * (ww - b * b))
        )
        # S is Q minus b^2/2. The next stage may use this constraint.
        self.prev = prev.S if prev is not None else None
        # (t_i h_j - t_j h_i) times the supplied linear form.
        for ij, terms in Fij.items():
            i, j = map(int, ij)
            check(i in ell and j in ell and (not final or j != 5))
            arr = np.zeros(d + 1)
            for k, t in terms:
                if k == 99:
                    check(not final and len(t) == 1)
                    arr[d] = scalar(t[0]).c
                else:
                    ix = component(H, abs(k), int(k < 0))
                    check(len(t) <= len(ix))
                    arr[ix[: len(t)]] = vec(t).c
            f = B(arr)
            self.A[i] = self.A[i] + outer(f, ell[j]).sym()
            self.A[j] = self.A[j] - outer(f, ell[i]).sym()

    def vertices(self, T):
        check(len(self.rho) == len(T) or not self.rho)
        yield self.E, B(0.0), B(0.0), B(0.0), B(0.0)
        for n, (x, y, z) in enumerate(T):
            A = (
                self.A[5]
                + self.A[1] * rational(x)
                + self.A[3] * rational(y)
                + self.A[4] * rational(z)
            )
            rho = scalar(self.rho[n]) if self.rho else B(0.0)
            if self.rho:
                A = A + self.prev * rho
            c1 = R * self.m[1] * self.bound[1] * rational(x)
            c2 = R * self.m[2] * self.bound[2] * exactroot(y * y + z * z)
            yield A, B(R), rho, c1, c2


def loss(H, j):
    return (
        1 + (H.alpha * H.alpha) * (H.K**2) * rational(F(1, (2 * j - 3) * (2 * j + 1)))
    ) * rational(F(1, (2 * j - 1) * (2 * j + 3)))


def reduce_form(Q, M, r, rho, c1, c2):
    """Pay for pairs meeting the Fourier tail, then the vertical tail."""
    H = Q.H
    n = H.N
    k = H.K
    c0 = (Q.s + rho + r * Q.bound[0]) * 0.5 + Q.delta
    c = c1 + c2
    check((H.alpha * H.alpha * (k + 1) ** 2 - c0 - 2 * c).lower() > 0)
    a = M.sym()
    a.r = a.r.copy()
    for i, t in [(k, c), (k - 1, c2)]:
        patch(a, H.ids[i], H.ids[i], -t * H.g[i])
    C = c0 + 3 * c
    j = n + 1 - 17
    tail = loss(H, n + 1)
    p = C * C * tail * loss(H, j) * (1 - C * tail).reciprocal()
    shell = np.where(
        np.r_[np.arange(1, n + 1), np.tile(np.arange(2, n + 1), 2 * k)] >= j
    )[0]
    minus = a[shell, shell] - p
    a.c[shell, shell] = minus.c
    a.r[shell, shell] = minus.r
    if Q.final:
        return a[:-1, :-1]
    g = np.ones(H.dim + 1)
    g[-1] = 5
    return a * B(g[:, None] * g[None, :])


def pd(A):
    X = A.c
    n = len(X)
    check(n <= 1024 and np.all(np.isfinite(X)))
    margin = 2.0**-15
    # L is a proposal. Its full residual and rounding error decide.
    L = np.linalg.cholesky(X - margin * np.eye(n))
    res = X - L @ L.T
    res.flat[:: n + 1] -= margin
    bounds = A.r + np.abs(res)
    err = np.max(np.sum(np.maximum(bounds, bounds.T), axis=1))
    err += (4 * eps * n) * np.sum(L**2) + eps * np.max(np.sum(np.abs(X), axis=1))
    check(err * 1.000001 + 1.0e-100 < margin)


def run(N=39, K=8, d=15):
    check(N == 39 and K == 8 and d == 15 and R == 470)
    H = Forms(N, K, d)
    prev = None
    T = cover()
    check(STAGES[0][5] == STAGES[0][6] == STAGES[1][6] == 0 and not STAGES[0][-1])
    for j, row in enumerate(STAGES):
        Q = Stage(H, prev, row, j == len(STAGES) - 1)
        V = T[:1] if j == 0 else T[:2] if j == 1 else T
        for item in Q.vertices(V):
            pd(reduce_form(Q, *item))
        prev = Q
    print(json.dumps({"interval": ["0", "1/" + str(R)]}))


# Each stage is [b, s, w, v1, v2, m1, m2, multipliers, rho].
R = 470
PHASE = 15000
STAGES = [
    [
        5974887224,
        676886845850,
        [
            -32117146116,
            1159719331,
            6328736783,
            -839701000,
            -1330013113,
            268287993,
            171742625,
        ],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        0,
        0,
        {},
        [],
    ],
    [
        4349182770,
        676877581934,
        [
            -23274700762,
            669849624,
            4101468875,
            -202591010,
            -857688075,
            -77027996,
            41972398,
        ],
        [
            74357621350,
            9872722972,
            -57898847614,
            -9763905048,
            14104380503,
            -18097582700,
            -13961495465,
        ],
        [0, 0, 0, 0, 0, 0],
        2738998257,
        0,
        {
            "15": [
                [
                    0,
                    [
                        0,
                        4595567129,
                        0,
                        181229116,
                        0,
                        -518235379,
                        0,
                        -54087028,
                        0,
                        12394900,
                    ],
                ],
                [1, [687350352, 5945524145, 2420634469, 2762632432, -90094397]],
                [2, [11437664, 90966012, 534478626, 828502429, 583344566]],
                [3, [179786291, -133279696, -270462218, 51584854, 277797744]],
                [99, [620549830]],
            ]
        },
        [0, 187821009428],
    ],
    [
        3301508312,
        588009746738,
        [
            -15094001512,
            2465450037,
            2576163905,
            -1095154256,
            -239654458,
            162442144,
            28016859,
        ],
        [
            99094170338,
            15044619896,
            -49211142494,
            808050658,
            36338865557,
            23664933991,
            11384566726,
        ],
        [29069757236, 30347606105, -9193376010, -13656815637, 3873310928, -3787183046],
        3040216254,
        1439661391,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        -55713386,
                        0,
                        947272341,
                        0,
                        -219825999,
                        0,
                        21805748,
                        0,
                        -67817760,
                    ],
                ],
                [1, [-2483023912, 1696936289, 2832107126, 2542738293, -109360553]],
                [2, [-1331171218, -5490104920, -2827123550, 1154573077, 2500967274]],
                [3, [347732470, -187086496, -9240843, -137936203, 87688564]],
                [99, [-846135456]],
            ],
            "14": [
                [
                    0,
                    [
                        -485372124,
                        0,
                        -324491359,
                        0,
                        -204723990,
                        0,
                        119867407,
                        0,
                        15497906,
                    ],
                ],
                [-1, [-156173158, 565036381, 1569561982, 471061657, -31651445]],
                [-2, [-1445291066, -5374643163, -2837004421, 1158263452, 2473104719]],
                [-3, [144564623, -393308332, -267564801, -227678309, -46740646]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        9666980222,
                        0,
                        -1236942110,
                        0,
                        639865949,
                        0,
                        -993683334,
                        0,
                        271434172,
                    ],
                ],
                [1, [-4195106181, 7813574386, -744800177, 6085380946, 709837956]],
                [2, [1477704370, 729895306, -492671354, 428106339, -531000931]],
                [3, [265582536, -197677140, -332399429, 88440881, -180826580]],
                [99, [2159997901]],
            ],
            "34": [
                [
                    0,
                    [
                        72917109690,
                        0,
                        -8227922824,
                        0,
                        972437235,
                        0,
                        -36656678,
                        0,
                        -193442925,
                    ],
                ],
                [-1, [-59135928, 233815777, 880494876, 389735285, 146849464]],
                [-2, [93142737, 263947478, 126975587, -125044151, -49193637]],
                [-3, [-20543618, -2915287, 12737746, 57518485, 28513887]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        -60855751,
                        0,
                        421731835,
                        0,
                        161957058,
                        0,
                        -207653947,
                        0,
                        -27359230,
                    ],
                ],
                [1, [-1424494835, 2089664121, 856624620, 1141154605, 146003118]],
                [2, [-1234481506, 3897684012, 1121702569, 2965255202, 1538898197]],
                [3, [-955623018, 1761214750, 1014257629, 1049962436, 680435517]],
            ],
            "45": [
                [0, [-51541013, 0, 67636178, 0, -21332657, 0, -26059159, 0, 7607231]],
                [-1, [-175191932, 1853088797, 509294882, 842616753, 292169276]],
                [-2, [-686263038, 3598885389, 1300457337, 2857173933, 1731354300]],
                [-3, [-661784894, 1501222687, 960954923, 808349666, 685668631]],
            ],
        },
        [
            2192161590,
            653307526346,
            682690837129,
            690588153204,
            690213905943,
            678821411900,
            654557043261,
            632914052115,
            497046135157,
            506958428317,
            504385068375,
            496571794055,
            427819112148,
            456610279684,
            159228050815,
            160458438320,
            167484393281,
            176159282234,
            152191944057,
            111475442900,
            36760256,
            73730440,
            0,
            0,
            113549780,
            356572306,
        ],
    ],
    [
        2891378061,
        561348548357,
        [
            -12753162885,
            1317017489,
            2629063406,
            -1017901008,
            -335545052,
            198136452,
            741120,
        ],
        [
            105784535924,
            13186272662,
            -34596826684,
            -3630369977,
            37103060082,
            10258531050,
            -3947290301,
        ],
        [34274802733, 31223037906, -10644168122, -11102574010, 11783919212, 6420627441],
        2853520771,
        1342844606,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1514081635,
                        0,
                        968791477,
                        0,
                        -461960316,
                        0,
                        77129964,
                        0,
                        -89433608,
                    ],
                ],
                [1, [-3048706942, 1001462564, 1510097378, 1431482579, -652556340]],
                [2, [-1395925080, -5640667177, -2500819590, 1325881297, 2474173065]],
                [3, [643693086, -354940741, -116819757, -280583836, 209738915]],
                [99, [-776624974]],
            ],
            "14": [
                [
                    0,
                    [
                        -334967915,
                        0,
                        -284781904,
                        0,
                        -200574539,
                        0,
                        102451870,
                        0,
                        23654700,
                    ],
                ],
                [-1, [-68316715, 278898989, 1030756399, 85528312, -188642171]],
                [-2, [-1107792645, -5358410540, -2790569068, 972160493, 2318048366]],
                [-3, [170524673, -582933650, -367913751, -373392208, -39280983]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        5131686948,
                        0,
                        -232616163,
                        0,
                        413562240,
                        0,
                        -888719745,
                        0,
                        357057150,
                    ],
                ],
                [1, [-2908868239, 8002916901, -76899580, 4967346869, 637178674]],
                [2, [1605494629, 247701965, -431676082, 490695820, -501461536]],
                [3, [-66184743, -50629429, -111672989, 393775717, -115807422]],
                [99, [2178939194]],
            ],
            "34": [
                [
                    0,
                    [
                        65644128991,
                        0,
                        -6431257003,
                        0,
                        592293245,
                        0,
                        -2338102,
                        0,
                        -226962481,
                    ],
                ],
                [-1, [-97814727, 400427880, 1039291575, 520685688, 247292951]],
                [-2, [-237469978, -229593495, 114242394, 245889607, 262680914]],
                [-3, [-29686321, 26910139, 54441056, 89099214, 43596491]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        181030114,
                        0,
                        208169769,
                        0,
                        68542439,
                        0,
                        -24495336,
                        0,
                        -99282834,
                    ],
                ],
                [1, [-1289827853, 1603162693, 830937172, 1370942710, 161829430]],
                [2, [-2020515451, 3348856020, 621515129, 2284662075, 1427447196]],
                [3, [-1525805782, 2119154195, 815229883, 1147486683, 491278926]],
            ],
            "45": [
                [
                    0,
                    [
                        -80002730,
                        0,
                        -203346723,
                        0,
                        -110087602,
                        0,
                        120891171,
                        0,
                        -13229857,
                    ],
                ],
                [-1, [-195853528, 1568673084, 758896411, 790214464, 412522211]],
                [-2, [-1725702650, 3435245210, 400114470, 2327237736, 1495511246]],
                [-3, [-717524679, 1873619383, 802119077, 1015119022, 632760409]],
            ],
        },
        [
            709078781,
            771666789672,
            768557385118,
            777929030341,
            753601558693,
            760614301796,
            770944677874,
            768591062206,
            563689296485,
            573529907184,
            561215380804,
            545713800722,
            521288478566,
            435488544808,
            199352993785,
            207978484457,
            198734320915,
            207171984698,
            190860692338,
            136149937011,
            71072734,
            2821395546,
            1558024575,
            631926691,
            0,
            135412624,
        ],
    ],
    [
        2642687904,
        549556006134,
        [
            -11573814150,
            1308283638,
            2299219975,
            -877513984,
            -208605942,
            107723190,
            17021581,
        ],
        [
            107128573393,
            12521951828,
            -34127140127,
            -4525212769,
            35984614066,
            12140561417,
            -3361687542,
        ],
        [34921146831, 35149598258, -10286364121, -19943867856, 4551372746, 4962795330],
        2689055649,
        1235673942,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        719399091,
                        0,
                        1581887778,
                        0,
                        -801578866,
                        0,
                        248067696,
                        0,
                        -172330750,
                    ],
                ],
                [1, [-3751089983, 1444363350, 1230966145, 945847716, -1100893691]],
                [2, [-1706300688, -5751114200, -2483470957, 958419106, 2130707917]],
                [3, [1013891765, -773279171, -664275244, -617886516, 207908763]],
                [99, [-345196721]],
            ],
            "14": [
                [
                    0,
                    [
                        -190018560,
                        0,
                        -449195923,
                        0,
                        -266188334,
                        0,
                        212652926,
                        0,
                        -826381,
                    ],
                ],
                [-1, [-39745624, 140896015, 916075346, -266543246, -273200593]],
                [-2, [-1281252737, -5561671261, -2511640621, 1193724336, 2327245389]],
                [-3, [361792317, -772495710, -618471699, -593666216, 8071372]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        5787109110,
                        0,
                        -196564547,
                        0,
                        -124440473,
                        0,
                        -406149070,
                        0,
                        179765494,
                    ],
                ],
                [1, [-2745753072, 6231133587, -644085611, 4373645112, 412651308]],
                [2, [2018461435, -586026955, -168984374, 546540751, -305116283]],
                [3, [-449441939, -58773683, -192439487, 70409427, -75000427]],
                [99, [1667145654]],
            ],
            "34": [
                [
                    0,
                    [
                        54292341325,
                        0,
                        -3437274070,
                        0,
                        -19223666,
                        0,
                        6417228,
                        0,
                        -242466900,
                    ],
                ],
                [-1, [-87705254, 429293056, 871033257, 440110983, 265526243]],
                [-2, [-59904688, -57928205, 86234956, 30879515, 129833827]],
                [-3, [-25175851, 83588672, 128959327, 129043627, 60960146]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        44378272,
                        0,
                        527307592,
                        0,
                        -264406792,
                        0,
                        73016978,
                        0,
                        -39552177,
                    ],
                ],
                [1, [-937960931, 1481307496, 777144108, 973847598, -42651170]],
                [2, [-1555927991, 2824203981, 532147548, 2079421667, 1320693035]],
                [3, [-2376267303, 2067575731, 380248613, 796257223, 576894329]],
            ],
            "45": [
                [0, [-22187032, 0, -136623711, 0, -34915672, 0, 22062365, 0, 4711289]],
                [-1, [-122329734, 1379644284, 429125676, 720733483, 208063752]],
                [-2, [-2020783685, 3337289123, 270738855, 2215198691, 1363801219]],
                [-3, [-1322382764, 1742712029, 417199348, 923972347, 340788274]],
            ],
        },
        [
            832745307,
            788986472999,
            796005032024,
            797853850117,
            798297707780,
            797290566917,
            797810332579,
            792695747815,
            585251417604,
            585824325180,
            577639841917,
            581533745712,
            542843282406,
            555441008505,
            209738073122,
            209382474745,
            209907884300,
            200009597610,
            206271996053,
            191069247641,
            141955479,
            200316547,
            104804000,
            0,
            0,
            111719895,
        ],
    ],
    [
        2453807466,
        536934167478,
        [
            -10503289985,
            1033464902,
            2262444591,
            -896732009,
            -160415296,
            101080057,
            12065132,
        ],
        [
            108846275892,
            12610069279,
            -27125736968,
            -8045310352,
            35578633041,
            10053763463,
            -6177135888,
        ],
        [37204191104, 33848888945, -7099184567, -15756289331, 4832864234, 6098691233],
        2546790776,
        1206357808,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        442829308,
                        0,
                        1594987091,
                        0,
                        -809876485,
                        0,
                        241227793,
                        0,
                        -145783536,
                    ],
                ],
                [1, [-4009756445, 818642386, 278161654, 31346186, -1315177263]],
                [2, [-1199362289, -4720279280, -1689416640, 586090290, 1521204918]],
                [3, [1054714210, -1056821179, -1048820450, -880254746, 176479845]],
                [99, [-115168201]],
            ],
            "14": [
                [
                    0,
                    [
                        -119437821,
                        0,
                        -506303033,
                        0,
                        -297726499,
                        0,
                        252393088,
                        0,
                        -7595035,
                    ],
                ],
                [-1, [-15740721, 97792133, 840608464, -453453027, -323854231]],
                [-2, [-769019743, -4647351022, -2041159116, 868846915, 1922969078]],
                [-3, [378708806, -979557610, -893456270, -747277442, -49852388]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        4351410043,
                        0,
                        335878561,
                        0,
                        -371670001,
                        0,
                        -281229252,
                        0,
                        162345887,
                    ],
                ],
                [1, [-2675517690, 6310924296, -380531189, 3960771752, 317683560]],
                [2, [2071213239, -723155740, 3828818, 534701978, -205597079]],
                [3, [-486514412, -162996217, -262889486, 103313633, -17576851]],
                [99, [1549211951]],
            ],
            "34": [
                [
                    0,
                    [
                        52106778291,
                        0,
                        -3052695011,
                        0,
                        -95746007,
                        0,
                        16818094,
                        0,
                        -245709608,
                    ],
                ],
                [-1, [-72841851, 440680730, 748739859, 383958795, 262699905]],
                [-2, [-196083058, -260810940, 3784109, 87603281, 167862375]],
                [-3, [-8692055, 191560785, 276756624, 229132956, 104192389]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        141448923,
                        0,
                        432295901,
                        0,
                        -254052387,
                        0,
                        145456914,
                        0,
                        -113838563,
                    ],
                ],
                [1, [-816301672, 1343707900, 390924922, 851994425, -132043699]],
                [2, [-1738818058, 2954179617, 426775084, 1902251633, 1145285373]],
                [3, [-2360423716, 2014744613, 225234387, 715210256, 521064861]],
            ],
            "45": [
                [
                    0,
                    [
                        -35409478,
                        0,
                        -216636037,
                        0,
                        -104266348,
                        0,
                        137784513,
                        0,
                        -29875923,
                    ],
                ],
                [-1, [-125382336, 1307109256, 554925145, 637181422, 112771296]],
                [-2, [-2026145291, 3279594087, 142954042, 2055061850, 1229404954]],
                [-3, [-1347996842, 1864675549, 458072900, 839658560, 460279383]],
            ],
        },
        [
            676171092,
            756611632137,
            805614508951,
            806648864760,
            791237635502,
            763410071415,
            746930295168,
            745873600776,
            573633658656,
            598358742802,
            590112650388,
            520694136402,
            448652634799,
            445835032484,
            159816177330,
            214015439196,
            208701176858,
            163665068922,
            153149359849,
            113398185035,
            529649789,
            945733140,
            438613409,
            29441102,
            0,
            169994629,
        ],
    ],
    [
        2317938288,
        528927365991,
        [-9772092863, 860126330, 2102684797, -889304932, -145245103, 88615273, 8393531],
        [
            110066579087,
            12607724632,
            -23889119220,
            -11918212755,
            35978125492,
            9990273672,
            -6116704212,
        ],
        [38382636343, 33458022376, -5299110255, -15402092489, 5784731135, 3904682827],
        2456304293,
        1169987213,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        423193043,
                        0,
                        1728119382,
                        0,
                        -911738254,
                        0,
                        274550182,
                        0,
                        -159064188,
                    ],
                ],
                [1, [-3843754987, 1097035549, 63038296, -415939079, -1468513217]],
                [2, [-1155804390, -4626138625, -1671521008, 359645638, 1315880064]],
                [3, [1051634710, -1337472539, -1411635772, -1129987836, 107331366]],
                [99, [-71636867]],
            ],
            "14": [
                [
                    0,
                    [
                        -143025537,
                        0,
                        -622884614,
                        0,
                        -343397734,
                        0,
                        332538056,
                        0,
                        -32434005,
                    ],
                ],
                [-1, [24246944, -190922690, 636384020, -768936834, -385224812]],
                [-2, [-666385287, -4419802510, -2046366831, 484703958, 1547556959]],
                [-3, [382495317, -1168598521, -1175178191, -934624204, -92597620]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        3753486463,
                        0,
                        486185789,
                        0,
                        -557175437,
                        0,
                        -148199903,
                        0,
                        135537545,
                    ],
                ],
                [1, [-2211210675, 6079477965, -513979206, 3453578692, 242728878]],
                [2, [2095691956, -918040782, 194989023, 496826567, -125303831]],
                [3, [-495440338, -287335094, -379395079, -1275723, -76506827]],
                [99, [1407366978]],
            ],
            "34": [
                [
                    0,
                    [
                        48961595103,
                        0,
                        -2438895815,
                        0,
                        -236817547,
                        0,
                        31841276,
                        0,
                        -246243738,
                    ],
                ],
                [-1, [-88223040, 637008472, 798489458, 391307692, 246872752]],
                [-2, [-150498231, -154148530, 74212149, 62940120, 117327619]],
                [-3, [19889302, 300638021, 415627759, 314000023, 144351337]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        165189647,
                        0,
                        472798156,
                        0,
                        -320801347,
                        0,
                        190528598,
                        0,
                        -124998452,
                    ],
                ],
                [1, [-760766886, 1474592650, 250295582, 815657764, -192560617]],
                [2, [-1736958335, 2650355228, 349574724, 1634808919, 1028898820]],
                [3, [-2197354994, 1962258788, 143394062, 619171710, 486353877]],
            ],
            "45": [
                [
                    0,
                    [
                        -30708615,
                        0,
                        -135435000,
                        0,
                        -138547381,
                        0,
                        154038557,
                        0,
                        -37427400,
                    ],
                ],
                [-1, [-71714265, 1279271093, 487126907, 499604783, 26291809]],
                [-2, [-1978637904, 3090767557, -48412604, 1840105451, 1063404847]],
                [-3, [-1318220292, 1856598826, 421393659, 796372658, 499473580]],
            ],
        },
        [
            986639860,
            741818725685,
            837148338474,
            818988184870,
            806552430702,
            768940523786,
            749014273409,
            743236525462,
            612961616464,
            622037543497,
            612055273293,
            546481470720,
            491370956934,
            449819844745,
            204494337348,
            204117847158,
            213196261226,
            194873451082,
            167434827416,
            123154340642,
            0,
            1344892604,
            826707524,
            0,
            48556838,
            0,
        ],
    ],
    [
        2209211891,
        523864856801,
        [-9216533354, 813303181, 2085786030, -848352212, -135150583, 79308662, 7427779],
        [
            111200232518,
            11840045529,
            -21184234978,
            -13306193220,
            37256224130,
            10547157766,
            -5183198442,
        ],
        [39287253136, 33059088029, -4359114940, -14500023149, 6371901879, 4214383716],
        2389252351,
        1138283892,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        466778531,
                        0,
                        1684993419,
                        0,
                        -892637542,
                        0,
                        290441995,
                        0,
                        -182419869,
                    ],
                ],
                [1, [-3941728918, 1165191876, -167300230, -651659452, -1516536444]],
                [2, [-1067686438, -4400162343, -1634725759, 27914367, 1020352092]],
                [3, [1022015935, -1668255480, -1837364210, -1402142228, 12162470]],
                [99, [-35930966]],
            ],
            "14": [
                [
                    0,
                    [
                        -191781698,
                        0,
                        -720774460,
                        0,
                        -387799111,
                        0,
                        403327063,
                        0,
                        -49941324,
                    ],
                ],
                [-1, [49061648, -429073274, 522330068, -1017808134, -436537888]],
                [-2, [-689170941, -4220391028, -1887551405, 335653955, 1284539996]],
                [-3, [394469075, -1295228842, -1350984440, -1055447165, -117962444]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        3511157384,
                        0,
                        547981960,
                        0,
                        -706002141,
                        0,
                        -42415712,
                        0,
                        124309907,
                    ],
                ],
                [1, [-2105677563, 5609150268, -498668692, 3259938891, 253384716]],
                [2, [2112487714, -1087421823, 289211529, 435036394, -78255913]],
                [3, [-501846037, -440560366, -499063903, -102172664, -141733831]],
                [99, [1318809661]],
            ],
            "34": [
                [
                    0,
                    [
                        46241903809,
                        0,
                        -2032855869,
                        0,
                        -333863066,
                        0,
                        43809153,
                        0,
                        -241406624,
                    ],
                ],
                [-1, [-98071430, 839784740, 834656409, 412253275, 247468938]],
                [-2, [-145095461, -142565970, 25382869, -20718254, 34919869]],
                [-3, [44193300, 409375287, 544609207, 390817786, 179348710]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        168928093,
                        0,
                        427334020,
                        0,
                        -309530439,
                        0,
                        200524281,
                        0,
                        -126823551,
                    ],
                ],
                [1, [-731249034, 1425797586, 179554533, 740000461, -214913301]],
                [2, [-1617067045, 2489925338, 268183538, 1419377146, 864021067]],
                [3, [-2013061309, 1840222941, 81468061, 538200972, 465615418]],
            ],
            "45": [
                [
                    0,
                    [
                        -33421404,
                        0,
                        -123043890,
                        0,
                        -167407121,
                        0,
                        182915506,
                        0,
                        -44356115,
                    ],
                ],
                [-1, [-29643474, 1182847465, 489375819, 415864332, -3622485]],
                [-2, [-1847014184, 2892235786, -80557322, 1670083102, 940981707]],
                [-3, [-1276653041, 1755454410, 249591475, 678573896, 499764079]],
            ],
        },
        [
            1573140915,
            739460317147,
            842774818372,
            819604930123,
            804480915303,
            781419717006,
            739646757928,
            744481891405,
            637154076132,
            637277293378,
            633098398731,
            624221734841,
            498498933046,
            447417657725,
            198152351467,
            227703971622,
            208290787351,
            205111469636,
            186861231916,
            113500543586,
            3786507,
            631938909,
            344501218,
            62657795,
            0,
            229813688,
        ],
    ],
    [
        2117459834,
        517482260163,
        [-8708301270, 786440519, 1985121977, -804648254, -104362411, 67416677, 6684969],
        [
            112288178124,
            10276980691,
            -18947359427,
            -11689937834,
            38416724342,
            8585449349,
            -3389055021,
        ],
        [39966507519, 32865155567, -2825552808, -15148668988, 6709597412, 4379931963],
        2340655523,
        1110878425,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        548328232,
                        0,
                        1679621523,
                        0,
                        -922526625,
                        0,
                        328893302,
                        0,
                        -207158789,
                    ],
                ],
                [1, [-3870803466, 1218388048, -384032887, -906702757, -1524931462]],
                [2, [-984473858, -4207157909, -1569805920, -186925581, 820067419]],
                [3, [993732530, -1940931188, -2162981181, -1622649455, -92297392]],
                [99, [-6364601]],
            ],
            "14": [
                [
                    0,
                    [
                        -286399272,
                        0,
                        -820538665,
                        0,
                        -436849412,
                        0,
                        491685109,
                        0,
                        -83572918,
                    ],
                ],
                [-1, [66494743, -699143484, 482308964, -1235161475, -434317262]],
                [-2, [-678689269, -4019869025, -1773157941, 102274322, 966941599]],
                [-3, [396503804, -1482260056, -1609893081, -1222309227, -160608116]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        3215283560,
                        0,
                        626102512,
                        0,
                        -779808927,
                        0,
                        33583623,
                        0,
                        98845240,
                    ],
                ],
                [1, [-2013383497, 5350939545, -452539755, 3111215634, 197557487]],
                [2, [2118035044, -1235144240, 356953012, 308160585, -50924471]],
                [3, [-497022788, -570344954, -540995162, -143079285, -183829891]],
                [99, [1257733389]],
            ],
            "34": [
                [
                    0,
                    [
                        43919252765,
                        0,
                        -1708208119,
                        0,
                        -388734368,
                        0,
                        35575992,
                        0,
                        -234999225,
                    ],
                ],
                [-1, [-94176303, 978879527, 781425665, 394940047, 240251918]],
                [-2, [-229703896, -227779444, 11822807, -395970, 16430612]],
                [-3, [58502572, 473543465, 606830903, 419629428, 192649126]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        210396031,
                        0,
                        491377178,
                        0,
                        -322768834,
                        0,
                        173787343,
                        0,
                        -114132394,
                    ],
                ],
                [1, [-693203065, 1424877848, 85729520, 616067906, -306958815]],
                [2, [-1540726988, 2316416519, 224839026, 1274320281, 749363212]],
                [3, [-1853614906, 1675388286, -4548063, 470635841, 461005929]],
            ],
            "45": [
                [
                    0,
                    [
                        -40959969,
                        0,
                        -150509096,
                        0,
                        -214186700,
                        0,
                        250793510,
                        0,
                        -74650908,
                    ],
                ],
                [-1, [18124184, 1069153364, 472240969, 290878518, -70556187]],
                [-2, [-1760734623, 2709220500, -116312439, 1519376602, 823323257]],
                [-3, [-1225816312, 1704878249, 238716481, 674444163, 508640344]],
            ],
        },
        [
            386628283,
            760920764052,
            813763541892,
            861384926691,
            826280455027,
            777265015895,
            748464829926,
            747086031375,
            658012778481,
            657402961693,
            651417938775,
            561408770691,
            491395310926,
            455929773164,
            243689230881,
            241825262857,
            228972092980,
            229115181708,
            181768390731,
            118962404323,
            0,
            812804062,
            0,
            0,
            43251640,
            0,
        ],
    ],
    [
        2039937786,
        514149466372,
        [-8325773968, 665354894, 2035230438, -774126253, -100311096, 74341164, 5311663],
        [
            112880008081,
            10929900389,
            -15431877341,
            -15660805464,
            38362132886,
            10375825963,
            -2350074748,
        ],
        [40574907133, 32732677040, -2528826734, -14762865449, 6685330946, 4198590268],
        2298745463,
        1084988878,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        685613780,
                        0,
                        1639244954,
                        0,
                        -963781442,
                        0,
                        366908238,
                        0,
                        -229381239,
                    ],
                ],
                [1, [-3832080813, 1329910046, -498405412, -1010949762, -1526252220]],
                [2, [-944120378, -3975128024, -1323108367, -211779333, 698945218]],
                [3, [990310870, -2110634185, -2323870439, -1718549633, -152598586]],
                [99, [-13932872]],
            ],
            "14": [
                [
                    0,
                    [
                        -307527332,
                        0,
                        -867355140,
                        0,
                        -492756053,
                        0,
                        571303932,
                        0,
                        -112598859,
                    ],
                ],
                [-1, [71152384, -935157672, 516235910, -1407787205, -421387502]],
                [-2, [-603100774, -3698819785, -1522324876, -31897859, 714926300]],
                [-3, [399234019, -1678257544, -1852582422, -1376723435, -211368976]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2790349775,
                        0,
                        656735184,
                        0,
                        -743612359,
                        0,
                        16187855,
                        0,
                        114808506,
                    ],
                ],
                [1, [-1929061832, 5150801600, -320420210, 2952608019, 197545869]],
                [2, [2114147092, -1322354285, 421693557, 216621280, -57442497]],
                [3, [-479270331, -604552557, -476090091, -122709213, -196971484]],
                [99, [1205037730]],
            ],
            "34": [
                [
                    0,
                    [
                        41925407967,
                        0,
                        -1533803149,
                        0,
                        -403558289,
                        0,
                        14421402,
                        0,
                        -220540887,
                    ],
                ],
                [-1, [-76328556, 1052850955, 639220890, 365356494, 228361831]],
                [-2, [-221477889, -175500203, -22244471, -89686033, -93726534]],
                [-3, [69883070, 542715619, 653635960, 427938679, 197924055]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        253343299,
                        0,
                        468880295,
                        0,
                        -272964409,
                        0,
                        151332699,
                        0,
                        -126504375,
                    ],
                ],
                [1, [-688741695, 1402271372, 37975729, 531306931, -306724377]],
                [2, [-1497414725, 2219446763, 212399579, 1221468127, 668580126]],
                [3, [-1723915494, 1538118800, -53176312, 397943246, 426151848]],
            ],
            "45": [
                [
                    0,
                    [
                        -45879240,
                        0,
                        -181698919,
                        0,
                        -232864718,
                        0,
                        279401207,
                        0,
                        -85071984,
                    ],
                ],
                [-1, [56544740, 972006177, 483559804, 233325189, -68594646]],
                [-2, [-1688711402, 2596305376, -92774583, 1386274233, 715310878]],
                [-3, [-1175692776, 1612093411, 126997106, 580200946, 468352135]],
            ],
        },
        [
            2348261388,
            718358152694,
            788788501218,
            800668875148,
            775937180415,
            741095965482,
            718407923191,
            715282269648,
            658193772064,
            661273303568,
            652788888485,
            595457544000,
            510960764352,
            439288125637,
            223786850543,
            245234013231,
            241246589803,
            231704993754,
            215588577882,
            116642344992,
            2899104596,
            2925858536,
            1684172019,
            220719983,
            0,
            132810900,
        ],
    ],
    [
        1971033180,
        512781262822,
        [-8014198757, 579246110, 1938644593, -824029979, -58068768, 53296604, 6919260],
        [
            113419439158,
            11547541042,
            -13713024558,
            -18225939843,
            41304237285,
            10927956528,
            -300974758,
        ],
        [41043344830, 32261328152, -1362313517, -14500583502, 7246765906, 3175425603],
        2258786968,
        1061933896,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        640811509,
                        0,
                        1585463099,
                        0,
                        -978879378,
                        0,
                        371564438,
                        0,
                        -232564418,
                    ],
                ],
                [1, [-3602538696, 1406059567, -672863526, -1178069784, -1508337341]],
                [2, [-932821613, -3859969784, -1230626978, -269458931, 609274860]],
                [3, [959651763, -2318005951, -2486936054, -1807641715, -228718188]],
                [99, [-4379440]],
            ],
            "14": [
                [
                    0,
                    [
                        -348002047,
                        0,
                        -895425573,
                        0,
                        -546973250,
                        0,
                        647315931,
                        0,
                        -144799734,
                    ],
                ],
                [-1, [73153671, -1170902222, 559053193, -1564339571, -416671212]],
                [-2, [-623548241, -3604880262, -1498653791, -230157150, 491642764]],
                [-3, [410539260, -1821134361, -2011601002, -1476885670, -253798089]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2592180869,
                        0,
                        684362406,
                        0,
                        -714222650,
                        0,
                        20786805,
                        0,
                        104390403,
                    ],
                ],
                [1, [-1793826072, 4888892210, -365530341, 2841729690, 182637475]],
                [2, [2124300235, -1400678156, 527516969, 119395411, -72593819]],
                [3, [-453243746, -650916532, -451832598, -139378925, -205600373]],
                [99, [1133285968]],
            ],
            "34": [
                [
                    0,
                    [
                        40113685013,
                        0,
                        -1438333314,
                        0,
                        -408783297,
                        0,
                        2562461,
                        0,
                        -206873921,
                    ],
                ],
                [-1, [-70744928, 1152937057, 582993569, 390978878, 249080829]],
                [-2, [-261170325, -194056785, -50991947, -100688898, -135389551]],
                [-3, [69587321, 566242586, 632434754, 399768231, 190499049]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        269953336,
                        0,
                        431360334,
                        0,
                        -258651789,
                        0,
                        141279840,
                        0,
                        -109525443,
                    ],
                ],
                [1, [-655803189, 1418670935, -35660232, 426887140, -266944794]],
                [2, [-1424513173, 2082003461, 203339506, 1122656777, 618666257]],
                [3, [-1546147213, 1393542934, -161232499, 280385514, 383365054]],
            ],
            "45": [
                [
                    0,
                    [
                        -49977269,
                        0,
                        -173439565,
                        0,
                        -250130294,
                        0,
                        296540549,
                        0,
                        -96149084,
                    ],
                ],
                [-1, [100908021, 878296531, 480555166, 182276273, -80746760]],
                [-2, [-1633938573, 2439202403, -134861750, 1268516686, 585794424]],
                [-3, [-1119922402, 1534359510, 76003271, 509269798, 432088204]],
            ],
        },
        [
            2010898418,
            718549154080,
            807860637071,
            827202313554,
            803257402080,
            735363691057,
            730324318125,
            725895831513,
            663104534274,
            663025225079,
            649785634211,
            592877613824,
            501981731608,
            448515696166,
            229394787895,
            248616891370,
            241012286506,
            218822945933,
            194116440581,
            115954811119,
            402441973,
            5260409677,
            2098459214,
            279928449,
            0,
            381113060,
        ],
    ],
    [
        1908570869,
        507911199220,
        [-7681931586, 539367277, 1920091266, -784397406, -46717993, 55762359, 4584450],
        [
            114153102184,
            10938854019,
            -11388992915,
            -18963077001,
            41961434325,
            13925673648,
            1103885352,
        ],
        [41534227374, 32179777630, -1452946621, -14415266813, 7938952597, 3776626890],
        2225253302,
        1040371714,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        748084607,
                        0,
                        1459901017,
                        0,
                        -957556325,
                        0,
                        388865432,
                        0,
                        -245916636,
                    ],
                ],
                [1, [-3596972742, 1416680392, -769300845, -1222035644, -1466746994]],
                [2, [-744153558, -3512225508, -1026208236, -384373314, 491466562]],
                [3, [948493145, -2457572605, -2549075127, -1832985588, -279725421]],
                [99, [-17324427]],
            ],
            "14": [
                [
                    0,
                    [
                        -371056603,
                        0,
                        -882169838,
                        0,
                        -613762962,
                        0,
                        723498145,
                        0,
                        -178142165,
                    ],
                ],
                [-1, [60251934, -1344626046, 705941185, -1660578082, -409873588]],
                [-2, [-534924745, -3262021688, -1221959678, -306736636, 312462053]],
                [-3, [409151658, -1989502082, -2168786122, -1567948630, -297993413]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2348306528,
                        0,
                        729456719,
                        0,
                        -706895158,
                        0,
                        5654026,
                        0,
                        117651090,
                    ],
                ],
                [1, [-1717329977, 4721793756, -308192007, 2709668053, 178118898]],
                [2, [2111138855, -1446376259, 563463670, 44327129, -72907616]],
                [3, [-436755922, -718012182, -481909440, -184242229, -226255500]],
                [99, [1079511129]],
            ],
            "34": [
                [
                    0,
                    [
                        38587401156,
                        0,
                        -1399434881,
                        0,
                        -387449068,
                        0,
                        -26283871,
                        0,
                        -183997486,
                    ],
                ],
                [-1, [-42311650, 1176320236, 414924187, 352973928, 250223754]],
                [-2, [-341073297, -235524983, -24236114, -44017299, -148443016]],
                [-3, [67519076, 582741896, 598325301, 355630766, 172713719]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        313655254,
                        0,
                        403861504,
                        0,
                        -271236012,
                        0,
                        141707403,
                        0,
                        -106334636,
                    ],
                ],
                [1, [-649604224, 1321603765, -76497534, 395913696, -282316310]],
                [2, [-1350190672, 2067625943, 189873586, 1063643763, 530520397]],
                [3, [-1404488227, 1290735692, -181406323, 257568931, 361045719]],
            ],
            "45": [
                [
                    0,
                    [
                        -48882975,
                        0,
                        -192416594,
                        0,
                        -261516667,
                        0,
                        318944750,
                        0,
                        -108552963,
                    ],
                ],
                [-1, [122706542, 735506131, 510589497, 176849938, -38557596]],
                [-2, [-1550876017, 2360191171, -67351553, 1176157464, 511641976]],
                [-3, [-1049342005, 1435181092, -21495333, 422654354, 391229344]],
            ],
        },
        [
            1776436003,
            688027610214,
            751612095256,
            830285426481,
            746891458274,
            719154775180,
            692580124603,
            690906010113,
            672833220083,
            672029001891,
            652219855301,
            606994664645,
            511121239856,
            422206853516,
            222363554877,
            256571120001,
            243826768346,
            230511707378,
            181058325778,
            107361876112,
            883336291,
            10858072653,
            6603036305,
            1695643494,
            0,
            174712837,
        ],
    ],
    [
        1852095019,
        505596662698,
        [-7385568823, 459617107, 1894223866, -773111974, -46469656, 54760004, 4990451],
        [
            114783125401,
            11383953639,
            -11011733935,
            -20077078404,
            44220477375,
            13624255722,
            1526513349,
        ],
        [41949501029, 31878856644, -531187934, -14450224486, 8719138556, 2080695246],
        2196184998,
        1021226259,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        752300406,
                        0,
                        1424297851,
                        0,
                        -982197885,
                        0,
                        412424510,
                        0,
                        -253795166,
                    ],
                ],
                [1, [-3556918941, 1391085455, -843869049, -1254133408, -1413891132]],
                [2, [-693325471, -3373632335, -935867739, -462643475, 429590131]],
                [3, [941239080, -2572739124, -2553424683, -1813854527, -325879613]],
                [99, [-7163655]],
            ],
            "14": [
                [
                    0,
                    [
                        -420264007,
                        0,
                        -850251829,
                        0,
                        -662552296,
                        0,
                        779634342,
                        0,
                        -203624925,
                    ],
                ],
                [-1, [62024266, -1536428322, 766612871, -1827076790, -437227092]],
                [-2, [-500470962, -3072904277, -1095486493, -419971986, 154483736]],
                [-3, [414370952, -2156411290, -2292958140, -1630532426, -347552285]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2106875868,
                        0,
                        723242793,
                        0,
                        -684700113,
                        0,
                        7318131,
                        0,
                        118023862,
                    ],
                ],
                [1, [-1696154375, 4570640386, -258027575, 2628628535, 176220908]],
                [2, [2101293829, -1480971634, 655678828, 2357752, -46162761]],
                [3, [-417405312, -806828839, -537568505, -264150743, -262723430]],
                [99, [1041641064]],
            ],
            "34": [
                [
                    0,
                    [
                        37090615689,
                        0,
                        -1434325208,
                        0,
                        -366157382,
                        0,
                        -35330695,
                        0,
                        -169390734,
                    ],
                ],
                [-1, [-37224833, 1220467969, 356273153, 385611950, 263392440]],
                [-2, [-378158150, -231075083, -49197491, -62914960, -202745073]],
                [-3, [66523646, 612824023, 571833136, 322125531, 161292334]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        369594118,
                        0,
                        351473005,
                        0,
                        -276880673,
                        0,
                        130785994,
                        0,
                        -99532819,
                    ],
                ],
                [1, [-649624027, 1313549603, -164890979, 340809203, -245023617]],
                [2, [-1294132860, 1970388038, 179934726, 998041043, 499544744]],
                [3, [-1252192011, 1174862457, -223465353, 193945528, 328420764]],
            ],
            "45": [
                [
                    0,
                    [
                        -121949727,
                        0,
                        -198412477,
                        0,
                        -271280695,
                        0,
                        337164219,
                        0,
                        -118164156,
                    ],
                ],
                [-1, [146450259, 671739136, 547247136, 143622000, -28350531]],
                [-2, [-1466880145, 2264178914, -66460014, 1062440483, 436401628]],
                [-3, [-995003403, 1303728749, -134688395, 336507250, 350560814]],
            ],
        },
        [
            1817562928,
            697182219183,
            753468776466,
            776808878277,
            762001841842,
            711870881579,
            695493946960,
            704362085900,
            680938812686,
            680212901606,
            651903385824,
            611255438198,
            524112371634,
            426420963022,
            265178840297,
            265667193656,
            252057793312,
            228154829658,
            226454293984,
            97861177121,
            4533631090,
            17291126590,
            12070040763,
            3371599146,
            0,
            51640912,
        ],
    ],
    [
        1799708390,
        503596695545,
        [-7099814822, 422381775, 1841393898, -796590819, -6908476, 44190647, 3302426],
        [
            115214201739,
            11530930966,
            -8791277824,
            -22303252940,
            45556024994,
            15217832346,
            4193980163,
        ],
        [42379855357, 31688497671, -4941575, -13815611654, 8687114208, 3882022390],
        2165775010,
        1004305143,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        779077268,
                        0,
                        1346790373,
                        0,
                        -950563806,
                        0,
                        401400425,
                        0,
                        -253828233,
                    ],
                ],
                [1, [-3396832595, 1416598323, -935653910, -1341542048, -1388991580]],
                [2, [-622614078, -3240644111, -850738254, -506941913, 371533981]],
                [3, [934398714, -2683351911, -2551955198, -1796487151, -370258197]],
                [99, [-30880867]],
            ],
            "14": [
                [
                    0,
                    [
                        -486039514,
                        0,
                        -778596682,
                        0,
                        -718252588,
                        0,
                        829278537,
                        0,
                        -228210759,
                    ],
                ],
                [-1, [56671742, -1709464069, 859000513, -1967154394, -454910593]],
                [-2, [-445312855, -2858494445, -995680985, -544260743, 24562811]],
                [-3, [431245788, -2284616216, -2343531492, -1652551110, -395632561]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1800036535,
                        0,
                        756171745,
                        0,
                        -662649969,
                        0,
                        3260505,
                        0,
                        120102048,
                    ],
                ],
                [1, [-1557804370, 4447964884, -206850163, 2483836548, 207507343]],
                [2, [2093786720, -1505028906, 715644073, -49140586, -29378683]],
                [3, [-399024242, -859855215, -523588139, -284964243, -272510867]],
                [99, [999506101]],
            ],
            "34": [
                [
                    0,
                    [
                        35722755205,
                        0,
                        -1527392589,
                        0,
                        -317720041,
                        0,
                        -62762027,
                        0,
                        -145503438,
                    ],
                ],
                [-1, [-34676720, 1302735387, 307770429, 449733637, 274245766]],
                [-2, [-393422782, -206427701, -88973081, -106104899, -268595207]],
                [-3, [54471695, 608052055, 494187559, 261435639, 141781602]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        412563852,
                        0,
                        392085601,
                        0,
                        -309633372,
                        0,
                        138582030,
                        0,
                        -95435560,
                    ],
                ],
                [1, [-650211481, 1248700229, -172763858, 320302010, -272958241]],
                [2, [-1247833388, 1873724415, 127099057, 941801786, 439266881]],
                [3, [-1112535258, 1099559389, -179361721, 215137777, 325406650]],
            ],
            "45": [
                [
                    0,
                    [
                        -137053468,
                        0,
                        -178509022,
                        0,
                        -303154122,
                        0,
                        373563973,
                        0,
                        -136821357,
                    ],
                ],
                [-1, [162154549, 601014316, 607808080, 115902131, -29294208]],
                [-2, [-1379031938, 2137562420, -74505283, 962728789, 369269678]],
                [-3, [-926644321, 1250431699, -119364707, 322182487, 330175130]],
            ],
        },
        [
            766790092,
            703133593751,
            767106808103,
            807116680566,
            753555238561,
            728480345246,
            704181547217,
            709203380393,
            689114579405,
            688148419807,
            667156640199,
            641311367641,
            513650195630,
            430657524002,
            258729101649,
            273437694239,
            259243281877,
            231936606021,
            193544024535,
            103574502275,
            15255869600,
            25662138310,
            17314790429,
            6587512076,
            0,
            133539352,
        ],
    ],
    [
        1750251922,
        504547754724,
        [-6908060583, 384573483, 1768008474, -796818177, -46862695, 60976875, 2371622],
        [
            115424047290,
            11426414113,
            -7628630053,
            -22345489397,
            46981515353,
            15669848504,
            3619039018,
        ],
        [42775194921, 31101053798, -90886672, -12209984769, 10302301217, 2562028982],
        2133630856,
        986562251,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        855044290,
                        0,
                        1260080582,
                        0,
                        -937970483,
                        0,
                        411506153,
                        0,
                        -265754403,
                    ],
                ],
                [1, [-3422500089, 1366520997, -965365972, -1304107420, -1327312466]],
                [2, [-524092444, -3079296742, -807472962, -619932626, 305978161]],
                [3, [926138607, -2769447338, -2503531844, -1744179814, -404795508]],
                [99, [-42584032]],
            ],
            "14": [
                [
                    0,
                    [
                        -409753891,
                        0,
                        -770509381,
                        0,
                        -760386405,
                        0,
                        889722390,
                        0,
                        -264314400,
                    ],
                ],
                [-1, [37983276, -1825098993, 1018198962, -2057116308, -457248756]],
                [-2, [-431786677, -2737404127, -934842461, -614213499, -37326543]],
                [-3, [442032009, -2425055491, -2381661549, -1668551439, -437953158]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1777488478,
                        0,
                        743188463,
                        0,
                        -673780166,
                        0,
                        11316557,
                        0,
                        134873655,
                    ],
                ],
                [1, [-1521758272, 4286201769, -220029342, 2411504487, 224641286]],
                [2, [2082641616, -1537715115, 765509775, -84223179, -17229515]],
                [3, [-383776342, -937611444, -554338200, -326044919, -298451972]],
                [99, [932515252]],
            ],
            "34": [
                [
                    0,
                    [
                        34484020039,
                        0,
                        -1641904546,
                        0,
                        -276748005,
                        0,
                        -76268493,
                        0,
                        -124028978,
                    ],
                ],
                [-1, [-22205490, 1292061558, 187113265, 437543931, 259901845]],
                [-2, [-460939331, -205712227, -68853462, -63500888, -297597479]],
                [-3, [48419470, 636702173, 454508153, 229391570, 132275213]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        421156479,
                        0,
                        333419186,
                        0,
                        -261158832,
                        0,
                        130589502,
                        0,
                        -85786456,
                    ],
                ],
                [1, [-668066253, 1174877844, -225462036, 316813609, -240134332]],
                [2, [-1179556517, 1813622569, 114846816, 870447230, 385081666]],
                [3, [-967452852, 983382635, -225051715, 163804072, 287977264]],
            ],
            "45": [
                [
                    0,
                    [
                        -137486642,
                        0,
                        -196950951,
                        0,
                        -277650799,
                        0,
                        351422864,
                        0,
                        -129939117,
                    ],
                ],
                [-1, [185506949, 523201178, 614398480, 103498120, -3387105]],
                [-2, [-1303126355, 2023384943, -58525921, 900278670, 297312843]],
                [-3, [-869614403, 1140476165, -225420496, 236514331, 282496183]],
            ],
        },
        [
            8285872107,
            684609563013,
            764283169544,
            740350961702,
            738315117611,
            699681288938,
            687922551749,
            684898044205,
            680215192544,
            679316325098,
            649784411429,
            605880123762,
            482274851509,
            415877688262,
            272558242455,
            270512474862,
            257069723978,
            217729538466,
            181573029126,
            96715291143,
            2325560415,
            25517923206,
            17440877847,
            6608712771,
            0,
            298851285,
        ],
    ],
    [
        1700227151,
        501661726486,
        [-6668327965, 370607050, 1729152537, -823423764, -9888654, 48911464, 3866149],
        [
            115937747945,
            11259132313,
            -6988665665,
            -22890177228,
            48140232471,
            16251585939,
            4085427386,
        ],
        [43084597245, 30818908057, 464832918, -11959107871, 9848031537, 2888653825],
        2097384207,
        968683645,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        734828166,
                        0,
                        1257811460,
                        0,
                        -938124818,
                        0,
                        411304364,
                        0,
                        -262078661,
                    ],
                ],
                [1, [-3204989537, 1437641987, -1033240160, -1402185439, -1341351253]],
                [2, [-447476282, -2936724967, -662789671, -578030310, 334087330]],
                [3, [929314420, -2816363066, -2426661684, -1684269563, -416817321]],
                [99, [-39010696]],
            ],
            "14": [
                [
                    0,
                    [
                        -399814200,
                        0,
                        -713182090,
                        0,
                        -796167108,
                        0,
                        923400814,
                        0,
                        -284243296,
                    ],
                ],
                [-1, [42490719, -1941078442, 1074807335, -2200509077, -504075511]],
                [-2, [-292539000, -2465036932, -819253049, -709136200, -104351998]],
                [-3, [466847203, -2531107063, -2352676740, -1638836503, -472414120]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1537839609,
                        0,
                        737890611,
                        0,
                        -635186645,
                        0,
                        -2598012,
                        0,
                        128858366,
                    ],
                ],
                [1, [-1550086875, 4073664834, -234335172, 2319747697, 215369403]],
                [2, [2093514999, -1487013437, 827047138, -131712765, -16535745]],
                [3, [-351580839, -938722705, -485064470, -307807031, -298690147]],
                [99, [902699135]],
            ],
            "34": [
                [
                    0,
                    [
                        33221303979,
                        0,
                        -1710141997,
                        0,
                        -251620899,
                        0,
                        -88498056,
                        0,
                        -102559458,
                    ],
                ],
                [-1, [-19463244, 1284777268, 125260054, 479380249, 264738302]],
                [-2, [-481455348, -146217444, -65180601, -89621025, -355670021]],
                [-3, [37242312, 652340812, 397549918, 194733048, 121932767]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        443725501,
                        0,
                        334812868,
                        0,
                        -240105116,
                        0,
                        95961910,
                        0,
                        -88657788,
                    ],
                ],
                [1, [-635287007, 1159350913, -241146434, 219071166, -235538728]],
                [2, [-1133554078, 1749852891, 117278825, 874781658, 381514571]],
                [3, [-843769525, 875816103, -213402330, 166886039, 262525577]],
            ],
            "45": [
                [
                    0,
                    [
                        -164373004,
                        0,
                        -220165932,
                        0,
                        -264565057,
                        0,
                        349664527,
                        0,
                        -132016125,
                    ],
                ],
                [-1, [196933776, 472650997, 623567313, 53333684, -19290541]],
                [-2, [-1235472341, 1972138007, -17599533, 818903545, 242829381]],
                [-3, [-810038497, 1075953297, -233948961, 211616801, 254445261]],
            ],
        },
        [
            8783022495,
            664734599519,
            723089243153,
            734027012899,
            723415679855,
            687722378827,
            662340295577,
            666530442878,
            681273539076,
            680443840840,
            657891610321,
            634014082959,
            450387108840,
            405942506322,
            278006010448,
            275899704863,
            261249785102,
            225255367865,
            212019105857,
            95552188494,
            1047625042,
            30850693256,
            21216375521,
            8027626230,
            0,
            99315862,
        ],
    ],
    [
        1649251601,
        498428189054,
        [-6375264361, 345424361, 1747825887, -841125847, -39224597, 47307174, 7427658],
        [
            116354426420,
            10964712477,
            -5225135788,
            -23151547912,
            49376975121,
            17031937158,
            4867310046,
        ],
        [43503039711, 30693767438, 718175588, -11527537401, 10777277046, 2398796798],
        2066938519,
        952193431,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        785851442,
                        0,
                        1187846001,
                        0,
                        -900322823,
                        0,
                        405462578,
                        0,
                        -270644225,
                    ],
                ],
                [1, [-3077361144, 1428268617, -1094580413, -1432863095, -1294591189]],
                [2, [-348975659, -2838605152, -642966054, -644747102, 321225390]],
                [3, [929802450, -2875294914, -2344326425, -1617882070, -434591115]],
                [99, [-66869268]],
            ],
            "14": [
                [
                    0,
                    [
                        -323595422,
                        0,
                        -671774582,
                        0,
                        -826294882,
                        0,
                        953477449,
                        0,
                        -303897675,
                    ],
                ],
                [-1, [35772583, -2037722786, 1183240793, -2278589255, -511665853]],
                [-2, [-226467969, -2348742263, -864731624, -828191053, -137098687]],
                [-3, [482986010, -2623158953, -2292462923, -1586215655, -501808186]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1545791248,
                        0,
                        756083541,
                        0,
                        -671199856,
                        0,
                        28396613,
                        0,
                        117912446,
                    ],
                ],
                [1, [-1461163762, 3908173336, -288594578, 2215184246, 200542763]],
                [2, [2089103012, -1495486410, 878031504, -137771535, 31205825]],
                [3, [-327347509, -1008424837, -544027677, -384318356, -312661365]],
                [99, [838933207]],
            ],
            "34": [
                [
                    0,
                    [
                        32007197632,
                        0,
                        -1805633636,
                        0,
                        -241808971,
                        0,
                        -77198359,
                        0,
                        -88872379,
                    ],
                ],
                [-1, [2961899, 1206543795, -5632607, 458792762, 229119840]],
                [-2, [-552419811, -125645923, -38041440, -38305605, -369786563]],
                [-3, [21598166, 690107349, 369147166, 186316380, 119136426]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        466993674,
                        0,
                        308470503,
                        0,
                        -225956019,
                        0,
                        115146286,
                        0,
                        -99144846,
                    ],
                ],
                [1, [-632014787, 1066317783, -297712126, 226986521, -215452568]],
                [2, [-1084426230, 1688494331, 85827774, 801159015, 334777423]],
                [3, [-720401775, 820264975, -183225351, 165362213, 258227459]],
            ],
            "45": [
                [
                    0,
                    [
                        -136024097,
                        0,
                        -196684978,
                        0,
                        -246007469,
                        0,
                        332745706,
                        0,
                        -132330058,
                    ],
                ],
                [-1, [216882423, 448624375, 615257991, 4722758, -30545293]],
                [-2, [-1120493458, 1834795379, -18248112, 737153497, 189863869]],
                [-3, [-703655649, 1007751622, -225683049, 182252295, 236867362]],
            ],
        },
        [
            4893735009,
            667359541348,
            746031755051,
            759894655097,
            757112846134,
            682589251237,
            675858044809,
            683399721878,
            680353599712,
            681756571656,
            661664427787,
            613384013441,
            462362925079,
            411649126702,
            259657955667,
            279687832033,
            264055220499,
            234908196369,
            185923455092,
            93344232957,
            4607532604,
            34901816521,
            24542323256,
            9362071113,
            0,
            31500309,
        ],
    ],
    [
        1590200957,
        496646457436,
        [-6164613168, 356037664, 1674894359, -779897048, -6466053, 52803489, 4266194],
        [
            116466928660,
            12362141951,
            -7222390449,
            -24431743485,
            51071882998,
            19230372166,
            4944192399,
        ],
        [43640682565, 31896356328, -64667685, -15207245041, 13212452804, 7242191834],
        2021611793,
        929317994,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1255316540,
                        0,
                        1058516203,
                        0,
                        -909669683,
                        0,
                        437796507,
                        0,
                        -292240666,
                    ],
                ],
                [1, [-3320817095, 1316576790, -1142523144, -1369770643, -1330987258]],
                [2, [-683439338, -3129469544, -619443197, -364677027, 479523907]],
                [3, [953797431, -2656712020, -2055856873, -1440037886, -349496779]],
                [99, [-85052224]],
            ],
            "14": [
                [
                    0,
                    [
                        -507086292,
                        0,
                        -902170148,
                        0,
                        -840755474,
                        0,
                        1073571332,
                        0,
                        -366051481,
                    ],
                ],
                [-1, [9872935, -1727390163, 1385086853, -2492946868, -739071582]],
                [-2, [-620503120, -2725131818, -847119792, -460967384, 160096951]],
                [-3, [590894640, -2316296103, -1773491162, -1291993989, -346299566]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2176905666,
                        0,
                        591813423,
                        0,
                        -653120007,
                        0,
                        48202912,
                        0,
                        72790739,
                    ],
                ],
                [1, [-1392915011, 3475020207, -448323265, 2071257196, 208064583]],
                [2, [2090766572, -1719652688, 804985128, -222420201, 61099648]],
                [3, [-300604215, -1005014695, -331158332, -286009548, -322503885]],
                [99, [733755827]],
            ],
            "34": [
                [
                    0,
                    [
                        30808478772,
                        0,
                        -2021021396,
                        0,
                        -393446374,
                        0,
                        176465088,
                        0,
                        -196279323,
                    ],
                ],
                [-1, [18450134, 760676609, -45747464, 282903777, 210593910]],
                [-2, [-609152085, -122395673, 56282321, 126027531, -220889627]],
                [-3, [-35440459, 535219824, 75451929, 41638732, 89563348]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        474370536,
                        0,
                        325758489,
                        0,
                        -263733225,
                        0,
                        126292534,
                        0,
                        -93845971,
                    ],
                ],
                [1, [-752108160, 1026656540, -180388741, 178104126, -308967445]],
                [2, [-985557452, 1454704384, 147495448, 840861896, 406507166]],
                [3, [-603727362, 695595148, -84865248, 221534594, 222903836]],
            ],
            "45": [
                [
                    0,
                    [
                        -124358659,
                        0,
                        -379629508,
                        0,
                        -245596228,
                        0,
                        369021704,
                        0,
                        -143408132,
                    ],
                ],
                [-1, [232686584, 454552676, 540117664, 1367644, -53677264]],
                [-2, [-922300979, 1483559104, 85967114, 856200485, 323398390]],
                [-3, [-604953918, 915869409, -166597716, 259187078, 169460080]],
            ],
        },
        [
            1226615870,
            747994117718,
            755143685548,
            760032233943,
            761016289931,
            758075190202,
            747886227640,
            746331250847,
            645097989327,
            666000931067,
            640047787887,
            613384013441,
            513141607309,
            493397831172,
            259657955667,
            270791964394,
            257775157878,
            228855912673,
            186530429934,
            147842396815,
            26887012606,
            36686773317,
            24047553887,
            9117060738,
            0,
            121862269,
        ],
    ],
    [
        1519885237,
        494666582975,
        [-5833186359, 344665832, 1578978709, -737550971, 24126621, 34575001, 4889119],
        [
            117126997419,
            12542990761,
            -6004968666,
            -25654952286,
            52835752649,
            21834042690,
            8023534723,
        ],
        [44091717285, 31115109459, 1675879566, -14414020923, 12616464165, 8037744957],
        1961923004,
        907625531,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1546985115,
                        0,
                        999198524,
                        0,
                        -937923808,
                        0,
                        454704697,
                        0,
                        -291679152,
                    ],
                ],
                [1, [-3163100633, 1315523627, -1229058656, -1541353340, -1337716216]],
                [2, [-721047369, -3147959585, -554678754, -283439360, 539895742]],
                [3, [956479581, -2538538882, -1853771740, -1324461807, -311578805]],
                [99, [-115286139]],
            ],
            "14": [
                [
                    0,
                    [
                        -793290711,
                        0,
                        -974770997,
                        0,
                        -872294456,
                        0,
                        1142314106,
                        0,
                        -397389320,
                    ],
                ],
                [-1, [49925955, -1708054259, 1203325107, -2784620942, -955632999]],
                [-2, [-586242024, -2604190267, -641339430, -300296730, 292563607]],
                [-3, [657202709, -2197393868, -1542123779, -1157860235, -287552776]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2232531755,
                        0,
                        516104899,
                        0,
                        -551357298,
                        0,
                        -5711402,
                        0,
                        80280027,
                    ],
                ],
                [1, [-1441676934, 3190969797, -573294071, 1895839569, 170775646]],
                [2, [2111107648, -1817066257, 758452897, -335105999, 26761984]],
                [3, [-245433717, -945692004, -183599403, -239833588, -291594784]],
                [99, [673304020]],
            ],
            "34": [
                [
                    0,
                    [
                        29572689774,
                        0,
                        -1902005788,
                        0,
                        -527415150,
                        0,
                        295285730,
                        0,
                        -236657899,
                    ],
                ],
                [-1, [10798939, 633266152, 25297350, 257979126, 206474503]],
                [-2, [-642091539, -187539887, 39995415, 159883020, -162531001]],
                [-3, [-59919122, 465137329, -51526437, -10148092, 75478150]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        519378948,
                        0,
                        346476558,
                        0,
                        -287756979,
                        0,
                        119697109,
                        0,
                        -82591532,
                    ],
                ],
                [1, [-767221301, 1010834033, -212039903, 132261697, -348302046]],
                [2, [-978538522, 1360872201, 147366430, 820922329, 391276254]],
                [3, [-480935798, 649873511, -128695613, 178802798, 227390267]],
            ],
            "45": [
                [
                    0,
                    [
                        -146114948,
                        0,
                        -365479321,
                        0,
                        -204160125,
                        0,
                        336532806,
                        0,
                        -134906178,
                    ],
                ],
                [-1, [238878453, 456083459, 497678900, -170070588, -132989772]],
                [-2, [-832331711, 1396827735, 135302254, 848126370, 371430241]],
                [-3, [-545702729, 846378441, -137658635, 215307991, 149413157]],
            ],
        },
        [
            190654622,
            782885515885,
            789279572130,
            793962640274,
            797537071049,
            793688597631,
            784150210257,
            781318852761,
            645097989327,
            665012625330,
            649429430367,
            612196614159,
            543186345050,
            534639100929,
            259657955667,
            276819454246,
            262237075752,
            226857264619,
            186638428050,
            147842396815,
            45190466863,
            44251171938,
            32693258150,
            12726268639,
            0,
            128861667,
        ],
    ],
    [
        1445807364,
        493387831701,
        [-5500397548, 307898848, 1534637795, -738681607, 37154098, 29664980, 4955668],
        [
            117713070539,
            12841111738,
            -5188223393,
            -27897137312,
            56009568814,
            24002205059,
            10439938450,
        ],
        [44577469402, 30917169644, 2024180846, -14712401840, 14305449810, 9039815125],
        1912631370,
        880333636,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1667064768,
                        0,
                        961887949,
                        0,
                        -927901161,
                        0,
                        444205252,
                        0,
                        -283604652,
                    ],
                ],
                [1, [-3035106253, 1317344374, -1309913582, -1677272902, -1334839994]],
                [2, [-726742399, -3085984894, -440764709, -193220138, 593390751]],
                [3, [959049433, -2433298549, -1678941414, -1223601922, -271513878]],
                [99, [-123624464]],
            ],
            "14": [
                [
                    0,
                    [
                        -931108027,
                        0,
                        -1080112326,
                        0,
                        -865387438,
                        0,
                        1187023244,
                        0,
                        -424789113,
                    ],
                ],
                [-1, [60473578, -1664865415, 1177276118, -2922296262, -1036496834]],
                [-2, [-549741640, -2512416692, -491973000, -179718575, 406271643]],
                [-3, [679838312, -2138067150, -1446019770, -1110924641, -270722004]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2285217398,
                        0,
                        411106026,
                        0,
                        -459200702,
                        0,
                        -57528762,
                        0,
                        100970669,
                    ],
                ],
                [1, [-1327631657, 2935900651, -668903591, 1721216382, 195022227]],
                [2, [2145616764, -1869427770, 746719841, -421293270, -6639895]],
                [3, [-193122458, -865333556, -15931967, -177144933, -242649983]],
                [99, [601377699]],
            ],
            "34": [
                [
                    0,
                    [
                        28246302268,
                        0,
                        -1630852431,
                        0,
                        -646686583,
                        0,
                        348850622,
                        0,
                        -244906769,
                    ],
                ],
                [-1, [25231970, 496136587, -36920191, 160450377, 162630356]],
                [-2, [-651050042, -203794666, 79447497, 204694510, -105377489]],
                [-3, [-67305329, 467993417, -59333291, 2910163, 81443293]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        518522570,
                        0,
                        371693274,
                        0,
                        -334197902,
                        0,
                        144311973,
                        0,
                        -85054805,
                    ],
                ],
                [1, [-728971329, 943934194, -231207400, 90699628, -367916332]],
                [2, [-956098982, 1242420722, 157682725, 801879553, 395975717]],
                [3, [-382332824, 611049259, -168298771, 130969908, 205521949]],
            ],
            "45": [
                [
                    0,
                    [
                        -120927018,
                        0,
                        -383369020,
                        0,
                        -231288590,
                        0,
                        363394403,
                        0,
                        -144513943,
                    ],
                ],
                [-1, [246544485, 403022498, 436367190, -217487751, -190315272]],
                [-2, [-815659802, 1309309557, 156831976, 850528546, 368575655]],
                [-3, [-471754162, 735776022, -141863384, 176615643, 152137663]],
            ],
        },
        [
            321000405,
            799811528403,
            807920624999,
            809588724632,
            815301796291,
            811472662223,
            801969765262,
            798109060104,
            645097989327,
            665433725756,
            652615452933,
            611426987343,
            568271910063,
            550732657808,
            259657955667,
            281025040364,
            265043277765,
            227143331991,
            186638428050,
            148784615193,
            45190466863,
            51767821532,
            36894975517,
            15078573641,
            0,
            0,
        ],
    ],
    [
        1366209751,
        490996896887,
        [-5153428032, 273009470, 1451923956, -715418654, 55177029, 19483029, 5600374],
        [
            118263137281,
            12858578264,
            -4235237638,
            -30108816944,
            59309960045,
            26274451221,
            12400969051,
        ],
        [45057575388, 30391942807, 2712844802, -14292430454, 14754905103, 9695735540],
        1854207315,
        849453228,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1764966312,
                        0,
                        938635690,
                        0,
                        -928292077,
                        0,
                        435289002,
                        0,
                        -273092843,
                    ],
                ],
                [1, [-2840202542, 1305000089, -1412259885, -1843871134, -1332783289]],
                [2, [-717371452, -3004501737, -345216422, -132179796, 629251652]],
                [3, [960908235, -2319459674, -1510552934, -1130883509, -230358207]],
                [99, [-125264408]],
            ],
            "14": [
                [
                    0,
                    [
                        -1068341715,
                        0,
                        -1174879657,
                        0,
                        -866230251,
                        0,
                        1236670431,
                        0,
                        -456089485,
                    ],
                ],
                [-1, [69133344, -1637592283, 1161761681, -3006650072, -1075045095]],
                [-2, [-545327728, -2436839626, -305192555, 13049445, 552067828]],
                [-3, [675352552, -2142804120, -1458236218, -1133912105, -280158279]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2296364242,
                        0,
                        322104842,
                        0,
                        -389320173,
                        0,
                        -87825028,
                        0,
                        113663128,
                    ],
                ],
                [1, [-1213518582, 2705430322, -689742494, 1587271544, 229423195]],
                [2, [2184730367, -1908449115, 749842906, -489617266, -23476022]],
                [3, [-143275256, -810770670, 103624030, -154116741, -201778712]],
                [99, [526822647]],
            ],
            "34": [
                [
                    0,
                    [
                        26597059985,
                        0,
                        -1265694999,
                        0,
                        -768454949,
                        0,
                        376068129,
                        0,
                        -234219204,
                    ],
                ],
                [-1, [27617008, 441484200, -36762138, 121916468, 133640249]],
                [-2, [-609936404, -200017218, 54947495, 149088456, -96131205]],
                [-3, [-80079433, 453836276, -86750749, 1708099, 80192832]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        504171577,
                        0,
                        387279972,
                        0,
                        -352832999,
                        0,
                        153942511,
                        0,
                        -84657446,
                    ],
                ],
                [1, [-667413819, 894602667, -294533155, 11219149, -362058252]],
                [2, [-915659370, 1108358423, 148133778, 760911901, 394352415]],
                [3, [-279059239, 581724829, -145931612, 130741696, 189667288]],
            ],
            "45": [
                [
                    0,
                    [
                        -130392430,
                        0,
                        -409485352,
                        0,
                        -242573648,
                        0,
                        382607542,
                        0,
                        -152897260,
                    ],
                ],
                [-1, [243178052, 323985150, 421602508, -287136698, -237082675]],
                [-2, [-809662097, 1215715818, 177373798, 829432798, 367739682]],
                [-3, [-377889937, 637876595, -122032743, 155210197, 148238599]],
            ],
        },
        [
            554430642,
            810418845938,
            816478218465,
            818236844626,
            823573398573,
            820608647223,
            814535385478,
            807857858543,
            645097989327,
            662016234758,
            648301472786,
            611110590779,
            576367335102,
            562569605402,
            259657955667,
            283662055864,
            266148038593,
            224883035146,
            186553880264,
            150184803397,
            57375321364,
            55565719318,
            39295420422,
            16846971301,
            0,
            238055421,
        ],
    ],
    [
        1279365292,
        486068669808,
        [-4763433550, 273643110, 1332063935, -686913761, 68666587, 17241361, 3373006],
        [
            118822541891,
            12840917755,
            -3755674244,
            -31482585167,
            62361351224,
            28445994020,
            14683072964,
        ],
        [45514110338, 29997811344, 3574070588, -14993218698, 15923835703, 10624429397],
        1785059133,
        814252666,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1788243471,
                        0,
                        936909367,
                        0,
                        -930142426,
                        0,
                        424940846,
                        0,
                        -260978064,
                    ],
                ],
                [1, [-2624450961, 1309276389, -1502320150, -1998324653, -1312048400]],
                [2, [-683396589, -2880011905, -226034109, -75786950, 664477069]],
                [3, [960940417, -2210860131, -1358852887, -1047973763, -193947775]],
                [99, [-117839988]],
            ],
            "14": [
                [
                    0,
                    [
                        -1202710285,
                        0,
                        -1275802815,
                        0,
                        -867202548,
                        0,
                        1288197364,
                        0,
                        -488987162,
                    ],
                ],
                [-1, [70689599, -1601986591, 1188419221, -3047959443, -1086690147]],
                [-2, [-549091611, -2375633164, -160001169, 175455688, 681864157]],
                [-3, [656846671, -2177413114, -1513344132, -1184642565, -303664242]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2219659593,
                        0,
                        278838971,
                        0,
                        -358059750,
                        0,
                        -91338072,
                        0,
                        115519098,
                    ],
                ],
                [1, [-1112619383, 2446090763, -682364928, 1432751631, 229083749]],
                [2, [2220857097, -1934451726, 768207480, -538193391, -26795332]],
                [3, [-94380239, -770000767, 179242213, -166761865, -172315089]],
                [99, [454432949]],
            ],
            "34": [
                [
                    0,
                    [
                        24795778071,
                        0,
                        -924224899,
                        0,
                        -864720812,
                        0,
                        387320965,
                        0,
                        -213586259,
                    ],
                ],
                [-1, [31084474, 388651369, -41748533, 89351330, 104823314]],
                [-2, [-612718463, -225741773, 49249832, 133766934, -73613715]],
                [-3, [-99642058, 418106336, -137625485, -10287310, 73625931]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        505289128,
                        0,
                        389956150,
                        0,
                        -357351144,
                        0,
                        156413866,
                        0,
                        -83936766,
                    ],
                ],
                [1, [-606067914, 837088051, -340539791, -84571243, -360740588]],
                [2, [-859538296, 983533493, 136393936, 717926757, 386556201]],
                [3, [-178370558, 545335107, -113952168, 129779656, 175558433]],
            ],
            "45": [
                [
                    0,
                    [
                        -126326636,
                        0,
                        -420097081,
                        0,
                        -258889022,
                        0,
                        403698907,
                        0,
                        -163858671,
                    ],
                ],
                [-1, [235762035, 253491882, 412991197, -345287067, -262688213]],
                [-2, [-787013983, 1080668221, 177249270, 807319888, 377895557]],
                [-3, [-274863746, 531621355, -135960871, 113254979, 136433584]],
            ],
        },
        [
            213236795,
            810418845938,
            820966278439,
            822795494827,
            823573398573,
            823144631925,
            822440370394,
            820298612773,
            645097989327,
            653910162912,
            638872188899,
            610433254608,
            584339136810,
            572801115660,
            259657955667,
            284885380455,
            265670426620,
            224663552926,
            186553880264,
            151400424637,
            57375321364,
            62527320707,
            44262496938,
            18216528677,
            0,
            118589504,
        ],
    ],
    [
        1183040823,
        477344211556,
        [-4337549967, 271359110, 1195952547, -633369558, 76305481, 8392680, 5368982],
        [
            119456633281,
            13306452968,
            -3447832913,
            -33727338663,
            65499380811,
            30544930591,
            17667065276,
        ],
        [45988690289, 29875873256, 3820741775, -15564854454, 17049590565, 12245984134],
        1703081383,
        773186986,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1825868053,
                        0,
                        923963325,
                        0,
                        -923003387,
                        0,
                        410655205,
                        0,
                        -246725029,
                    ],
                ],
                [1, [-2412334794, 1310066446, -1582884083, -2141625748, -1289174843]],
                [2, [-600307918, -2690928641, -123821376, -68474625, 680937275]],
                [3, [961105002, -2118885262, -1244918513, -1001181919, -168341709]],
                [99, [-120028541]],
            ],
            "14": [
                [
                    0,
                    [
                        -1244621913,
                        0,
                        -1353879216,
                        0,
                        -862344641,
                        0,
                        1322650448,
                        0,
                        -514155494,
                    ],
                ],
                [-1, [78079167, -1537424789, 1195513777, -3086132917, -1107949778]],
                [-2, [-466906364, -2265499700, -146445476, 167784580, 731992359]],
                [-3, [634854430, -2262832544, -1637769586, -1294655597, -352870501]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        2023526418,
                        0,
                        260588206,
                        0,
                        -348983087,
                        0,
                        -65083129,
                        0,
                        100795955,
                    ],
                ],
                [1, [-996232718, 2075670679, -632208510, 1253601453, 197213901]],
                [2, [2235408319, -1944982412, 793314529, -577502461, -31720714]],
                [3, [-43356183, -688138459, 266231519, -163775275, -124999640]],
                [99, [394053289]],
            ],
            "34": [
                [
                    0,
                    [
                        22577284506,
                        0,
                        -633316348,
                        0,
                        -923786965,
                        0,
                        388338248,
                        0,
                        -184409394,
                    ],
                ],
                [-1, [33933882, 332167593, -43188291, 63833143, 77096784]],
                [-2, [-554249797, -181464320, 48673535, 81120713, -63657892]],
                [-3, [-109824044, 425654321, -123257720, 19303278, 81590800]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        473646589,
                        0,
                        384677953,
                        0,
                        -345665456,
                        0,
                        141978723,
                        0,
                        -75464172,
                    ],
                ],
                [1, [-593607886, 811523986, -384535745, -180824625, -358619572]],
                [2, [-770556965, 821662004, 128391487, 647686474, 371770538]],
                [3, [-94041684, 432540350, -123113142, 113207196, 128790166]],
            ],
            "45": [
                [
                    0,
                    [
                        -97512012,
                        0,
                        -398053402,
                        0,
                        -270380164,
                        0,
                        408347482,
                        0,
                        -167986934,
                    ],
                ],
                [-1, [219720341, 195890410, 413825977, -413995786, -272967005]],
                [-2, [-693201430, 917804923, 148496686, 705176103, 369268648]],
                [-3, [-186861809, 387139227, -186805536, 49105244, 93912582]],
            ],
        },
        [
            95783371,
            810418845938,
            820966278439,
            822795494827,
            819025011817,
            805111082622,
            808632068023,
            802542501072,
            606121811531,
            640329648647,
            625499997105,
            586971084532,
            583305942965,
            572801115660,
            259657955667,
            280229594919,
            261220034835,
            221738264088,
            185910070982,
            155667143248,
            56031747491,
            62905156717,
            43751022037,
            18266221168,
            0,
            201840677,
        ],
    ],
    [
        1073592992,
        445897377251,
        [-3786051095, 258919279, 1045729054, -576921636, 88526734, 2401503, 4571094],
        [
            120350693102,
            13399554026,
            -2526940269,
            -34727015822,
            66658604069,
            33824037522,
            20051349484,
        ],
        [46583569389, 29533372221, 4880184058, -16425414045, 18943641704, 14803270281],
        1610581444,
        727887561,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1857699589,
                        0,
                        898361535,
                        0,
                        -913580586,
                        0,
                        404470544,
                        0,
                        -240288102,
                    ],
                ],
                [1, [-2295160348, 1344225117, -1588647326, -2190475538, -1270721352]],
                [2, [-513393883, -2507474745, -32141524, -67771252, 696416079]],
                [3, [956854953, -2096196283, -1224170951, -1009826056, -176210288]],
                [99, [-119601242]],
            ],
            "14": [
                [
                    0,
                    [
                        -1118787293,
                        0,
                        -1338329853,
                        0,
                        -853665372,
                        0,
                        1312799193,
                        0,
                        -516280559,
                    ],
                ],
                [-1, [84665406, -1423401706, 1201423572, -3079347991, -1119124733]],
                [-2, [-365872156, -2134792928, -176040480, 83219136, 726172565]],
                [-3, [650574038, -2225715913, -1573290616, -1290179587, -364144212]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1821526585,
                        0,
                        241986336,
                        0,
                        -333427291,
                        0,
                        -45684994,
                        0,
                        84740714,
                    ],
                ],
                [1, [-848587877, 1720958998, -546191126, 1097950896, 183195715]],
                [2, [2227329860, -1918547442, 802260308, -590050728, -40539269]],
                [3, [-14842771, -619078120, 281204613, -167866030, -76434697]],
                [99, [326896481]],
            ],
            "34": [
                [
                    0,
                    [
                        20516710995,
                        0,
                        -638587845,
                        0,
                        -903668739,
                        0,
                        417394040,
                        0,
                        -177825188,
                    ],
                ],
                [-1, [42653610, 221344256, -76640721, -11993523, 27523803]],
                [-2, [-422660183, -89679759, 6486746, -37335887, -67463926]],
                [-3, [-118059439, 417667693, -133911861, 31337123, 86070528]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        439816329,
                        0,
                        362150827,
                        0,
                        -303374313,
                        0,
                        113221232,
                        0,
                        -61201294,
                    ],
                ],
                [1, [-636201989, 761426541, -422353418, -241853980, -341727111]],
                [2, [-668742140, 695885476, 110228211, 546333130, 339692527]],
                [3, [-47397462, 306757674, -166498193, 65574677, 85901648]],
            ],
            "45": [
                [
                    0,
                    [
                        -25003111,
                        0,
                        -403962930,
                        0,
                        -256451351,
                        0,
                        390719320,
                        0,
                        -159738841,
                    ],
                ],
                [-1, [205287706, 133085654, 405528424, -467060225, -276110141]],
                [-2, [-593820021, 748923283, 87451768, 577042340, 319275062]],
                [-3, [-142339025, 270913593, -240938530, -13509288, 41546350]],
            ],
        },
        [
            86761300,
            788799804074,
            797885018799,
            798201091637,
            792482824479,
            787246331848,
            782020105884,
            781645255366,
            606121811531,
            611000308889,
            598561226090,
            576027547214,
            568010302723,
            567387497211,
            258631747026,
            262545640920,
            246189162933,
            221246960505,
            185910070982,
            155667143248,
            29352395273,
            47114858218,
            35887816497,
            14653539562,
            0,
            0,
        ],
    ],
    [
        949508176,
        405733488205,
        [-3184152279, 257208121, 852343727, -504527321, 94026732, -6231313, 5448352],
        [
            121503956641,
            13646809791,
            -2355317404,
            -35494440320,
            68169059821,
            37331844566,
            22611260294,
        ],
        [47211625409, 29587102380, 4946718608, -17248412590, 21296119001, 18817610618],
        1503421663,
        673123433,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1885718713,
                        0,
                        863077285,
                        0,
                        -907146830,
                        0,
                        406607560,
                        0,
                        -236242454,
                    ],
                ],
                [1, [-2176391744, 1383507107, -1581458023, -2208920396, -1251001951]],
                [2, [-383229098, -2238472757, 98270704, -73575960, 703475612]],
                [3, [965463333, -2043030344, -1155924127, -996472029, -184670052]],
                [99, [-117741943]],
            ],
            "14": [
                [
                    0,
                    [
                        -885345278,
                        0,
                        -1227570076,
                        0,
                        -832201092,
                        0,
                        1250221199,
                        0,
                        -492267392,
                    ],
                ],
                [-1, [94367909, -1273103010, 1188803456, -3020527078, -1114323581]],
                [-2, [-266833387, -1952223998, -124881321, 53716039, 723189265]],
                [-3, [695587098, -2082826733, -1357604901, -1203086333, -352623156]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1553290082,
                        0,
                        206134121,
                        0,
                        -268401638,
                        0,
                        -54609531,
                        0,
                        76119599,
                    ],
                ],
                [1, [-668781268, 1326239421, -467164448, 874254099, 166474533]],
                [2, [2213067437, -1815298806, 824930757, -568336040, -42632260]],
                [3, [1973099, -527042800, 291143594, -140904775, -22815025]],
                [99, [266231682]],
            ],
            "34": [
                [
                    0,
                    [
                        17914562025,
                        0,
                        -823002709,
                        0,
                        -810371258,
                        0,
                        458501760,
                        0,
                        -180355433,
                    ],
                ],
                [-1, [46187303, 90835166, -79053336, -88315654, -24002687]],
                [-2, [-328876592, -30397055, 11315540, -51850916, -2855399]],
                [-3, [-128849307, 386690155, -166527739, 33861859, 82273825]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        362514423,
                        0,
                        343066769,
                        0,
                        -265502530,
                        0,
                        91507227,
                        0,
                        -52392451,
                    ],
                ],
                [1, [-694228614, 729623824, -431241246, -284004463, -314340914]],
                [2, [-553834564, 532017073, 101005621, 427761729, 309834533]],
                [3, [-12800995, 171412164, -205734647, 21890709, 40750345]],
            ],
            "45": [
                [
                    0,
                    [449340, 0, -436713229, 0, -229243725, 0, 371486356, 0, -151187457],
                ],
                [-1, [185063066, 78952697, 417851423, -500857764, -262890895]],
                [-2, [-514921050, 575995117, 50520724, 454070911, 276573910]],
                [-3, [-116113247, 177731550, -247910637, -35120488, 147844]],
            ],
        },
        [
            174778409,
            756730871578,
            762042890834,
            762028176607,
            759125408712,
            754668256916,
            751382638232,
            750045414859,
            564196698542,
            569648502609,
            566390312241,
            554616313050,
            545758870217,
            546690729442,
            206493933908,
            235633137166,
            225111822323,
            203558925444,
            185910070982,
            155667143248,
            18153185442,
            32688342115,
            21292213648,
            8417221906,
            0,
            16201130,
        ],
    ],
    [
        802279692,
        364107401544,
        [-2540263527, 243259165, 612826844, -394371802, 97816950, -13901972, 5242099],
        [
            122695278205,
            13418073854,
            -1762465380,
            -35806982047,
            69998195284,
            40790575412,
            27287615051,
        ],
        [47930446764, 29362228990, 5540660045, -17939006256, 23706227744, 23189316734],
        1373951371,
        608169937,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1684391270,
                        0,
                        856976912,
                        0,
                        -888303973,
                        0,
                        403639229,
                        0,
                        -227503693,
                    ],
                ],
                [1, [-1991919665, 1430223247, -1521166689, -2164214018, -1178111668]],
                [2, [-162152098, -1862942645, 189910846, -204281071, 648997080]],
                [3, [999342269, -1899083048, -955151250, -906488863, -181191423]],
                [99, [-117735818]],
            ],
            "14": [
                [
                    0,
                    [
                        -568384956,
                        0,
                        -1073423230,
                        0,
                        -795342910,
                        0,
                        1152034854,
                        0,
                        -451632610,
                    ],
                ],
                [-1, [100610636, -1082614558, 1201360833, -2867862694, -1065549131]],
                [-2, [-70408675, -1666739997, -121921845, -111655912, 649621716]],
                [-3, [754017847, -1890821192, -1077617802, -1086366663, -342470715]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        1223404632,
                        0,
                        128659434,
                        0,
                        -187197341,
                        0,
                        -49998834,
                        0,
                        63824119,
                    ],
                ],
                [1, [-506268841, 876427809, -280962890, 639901750, 122259789]],
                [2, [2198100115, -1573970181, 804272281, -526262553, -32288592]],
                [3, [18390503, -424296198, 245392391, -142746233, 6542260]],
                [99, [203327139]],
            ],
            "34": [
                [
                    0,
                    [
                        14798782617,
                        0,
                        -1004985926,
                        0,
                        -656990335,
                        0,
                        468516315,
                        0,
                        -175753583,
                    ],
                ],
                [-1, [36953563, -18523611, -21912909, -125881988, -54378886]],
                [-2, [-226737212, 13416692, -7262098, -52324144, 58735846]],
                [-3, [-146251719, 338238731, -202644523, 39917950, 70847964]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        236074554,
                        0,
                        275838498,
                        0,
                        -185640708,
                        0,
                        63704469,
                        0,
                        -46641852,
                    ],
                ],
                [1, [-763371872, 677044000, -437887975, -315003775, -260393543]],
                [2, [-356268543, 347468460, 100446864, 267176486, 252663609]],
                [3, [23705505, 66968761, -147259344, 2789411, 3428738]],
            ],
            "45": [
                [
                    0,
                    [
                        10985090,
                        0,
                        -498695008,
                        0,
                        -175554605,
                        0,
                        340397718,
                        0,
                        -140389817,
                    ],
                ],
                [-1, [161845102, 29626546, 416926759, -526938088, -246684681]],
                [-2, [-370041706, 407814316, 27846609, 282492594, 231105634]],
                [-3, [-86857081, 111200997, -203897610, -39458294, -30211603]],
            ],
        },
        [
            118560098,
            697617763567,
            702057444231,
            702017982389,
            700529999451,
            698117479883,
            693271946567,
            696207846730,
            516995573831,
            516142590481,
            518850942604,
            513324197525,
            502612736421,
            510275933860,
            201252058765,
            203392477042,
            198626635284,
            188582406158,
            185106935965,
            155667143248,
            5995464160,
            16838284745,
            11578510071,
            4626290815,
            0,
            25959556,
        ],
    ],
    [
        622673018,
        315138495112,
        [-1750543760, 284993459, 390374847, -291507723, 74444741, -8807500, 2812959],
        [
            124150609660,
            13367480307,
            -2462564616,
            -34291004512,
            70838111020,
            44838221281,
            31254516917,
        ],
        [48861239478, 29422491290, 4177460449, -17901209051, 25183006148, 29428850734],
        1204154918,
        525609079,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1552311002,
                        0,
                        752302730,
                        0,
                        -822584909,
                        0,
                        392890633,
                        0,
                        -218728964,
                    ],
                ],
                [1, [-1860354787, 1449832573, -1347748941, -1939101445, -1035747491]],
                [2, [-72975740, -1640147086, 238723926, -276282413, 578660130]],
                [3, [1041475459, -1685292852, -652558564, -744707731, -149522575]],
                [99, [-107960333]],
            ],
            "14": [
                [
                    0,
                    [
                        -413375210,
                        0,
                        -832838611,
                        0,
                        -763692363,
                        0,
                        1030695072,
                        0,
                        -397444154,
                    ],
                ],
                [-1, [107568322, -952804579, 1205064094, -2644473856, -973233078]],
                [-2, [-23589769, -1420221245, 4562318, -83019334, 631821717]],
                [-3, [825159060, -1579335358, -664223189, -867137554, -285127764]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        954998462,
                        0,
                        52542513,
                        0,
                        -149002546,
                        0,
                        -6607742,
                        0,
                        27128903,
                    ],
                ],
                [1, [-370118054, 408916755, -149051684, 408743202, 71149668]],
                [2, [2179423308, -1165988028, 708265339, -459876883, -4491170]],
                [3, [31659571, -322026014, 182861126, -111954971, 20613259]],
                [99, [136435201]],
            ],
            "34": [
                [
                    0,
                    [
                        11577339154,
                        0,
                        -900904147,
                        0,
                        -514546169,
                        0,
                        404161069,
                        0,
                        -143704933,
                    ],
                ],
                [-1, [29364100, -81233107, 23085600, -145419844, -73558744]],
                [-2, [-144000656, 53384476, -35539575, -58671453, 68630602]],
                [-3, [-164994758, 291523776, -213097981, 50114128, 48544027]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        174066361,
                        0,
                        284157951,
                        0,
                        -210702804,
                        0,
                        81739188,
                        0,
                        -49581519,
                    ],
                ],
                [1, [-842273453, 586172548, -400445385, -314555711, -216019287]],
                [2, [-244374274, 136426062, 78974502, 136637323, 214758909]],
                [3, [56741202, -23345775, -103610605, -8818033, -14952217]],
            ],
            "45": [
                [
                    0,
                    [
                        -12045884,
                        0,
                        -414302332,
                        0,
                        -130612223,
                        0,
                        266670724,
                        0,
                        -108794867,
                    ],
                ],
                [-1, [137554653, -28611913, 371522643, -486139465, -179972387]],
                [-2, [-235220010, 146468485, 81770988, 150715966, 185371332]],
                [-3, [-58279809, 17458662, -110900759, -20724537, -42147304]],
            ],
        },
        [
            909746183,
            625301202287,
            625653765756,
            626022341328,
            625430488874,
            626759296261,
            626322228159,
            623851706319,
            455393184081,
            457895213542,
            460552802428,
            453108097531,
            456260589622,
            457843727345,
            142172538570,
            171631981872,
            169659303542,
            163848922976,
            162193985391,
            156474451192,
            3245789429,
            2522592081,
            1645349595,
            32219628,
            0,
            72578597,
        ],
    ],
    [
        428670061,
        282642966210,
        [-1064038004, 255494032, 140310498, -142175533, 40634281, -9414028, 4376350],
        [
            126600521168,
            11171655704,
            -1886399204,
            -35227414447,
            78265255016,
            49136883308,
            40410624504,
        ],
        [50127366194, 28498834899, 2190098047, -16272855623, 26437591455, 36200875887],
        982884611,
        418967835,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1435222545,
                        0,
                        560019223,
                        0,
                        -701420960,
                        0,
                        364678821,
                        0,
                        -196271766,
                    ],
                ],
                [1, [-1423543251, 1464063256, -1039611180, -1612862213, -687153167]],
                [2, [-69387205, -1432675557, 362903354, -262018486, 488976360]],
                [3, [1097585100, -1343488664, -177774262, -463737176, -67539543]],
                [99, [-106066274]],
            ],
            "14": [
                [
                    0,
                    [
                        -348585985,
                        0,
                        -640599070,
                        0,
                        -690470272,
                        0,
                        890028272,
                        0,
                        -338657204,
                    ],
                ],
                [-1, [83092198, -742883772, 1357161338, -2261074940, -783663266]],
                [-2, [2995530, -1237536385, 91760326, -110366415, 557597963]],
                [-3, [895690909, -1193833803, -155368891, -561181724, -181398514]],
            ],
            "15": [
                [
                    0,
                    [0, 626415915, 0, -17802983, 0, -77489052, 0, 1632101, 0, 11522696],
                ],
                [1, [-213061752, 139213089, -59677233, 201875665, 77210113]],
                [2, [2163448262, -654060332, 565652131, -294452869, 37920218]],
                [3, [46554816, -224278701, 114356663, -80114999, 14083132]],
                [99, [74753265]],
            ],
            "34": [
                [
                    0,
                    [
                        8177596472,
                        0,
                        -633105095,
                        0,
                        -358820319,
                        0,
                        282795713,
                        0,
                        -95644594,
                    ],
                ],
                [-1, [18968666, -61633459, 77764097, -109348650, -51649123]],
                [-2, [-92642194, 102353991, -78031775, -20342060, 61066667]],
                [-3, [-180182361, 254235252, -186921660, 62357562, 17690395]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        129203402,
                        0,
                        199440188,
                        0,
                        -153697528,
                        0,
                        55189262,
                        0,
                        -34732622,
                    ],
                ],
                [1, [-908695621, 461357441, -339939875, -266090604, -112419188]],
                [2, [-152298729, -54652654, 124809947, 2172815, 159566555]],
                [3, [104060379, -72795704, -8361996, -11515730, -25137794]],
            ],
            "45": [
                [
                    0,
                    [
                        -54782077,
                        0,
                        -297786600,
                        0,
                        -110089370,
                        0,
                        211026957,
                        0,
                        -86082706,
                    ],
                ],
                [-1, [104395894, -76748000, 366411571, -390876479, -113701231]],
                [-2, [-99319360, -60177075, 98081391, 29570299, 163584916]],
                [-3, [2441141, -49153413, 2847144, -19953739, -38310492]],
            ],
        },
        [
            777945199,
            548169518658,
            545887251058,
            546548380701,
            547684634596,
            544835112054,
            548074443742,
            545977869503,
            399388136718,
            401116173853,
            400058375581,
            401275099629,
            400947783099,
            402020140950,
            145921543303,
            145421984725,
            144574163592,
            144942476978,
            144177078444,
            143448473125,
            203641603,
            79569977,
            205611973,
            30280045,
            0,
            36563781,
        ],
    ],
    [
        277390316,
        270661703405,
        [-527866143, 162360415, 10713522, -43809474, 34459628, -2177224, 905442],
        [
            128724111355,
            11978704693,
            -4015609577,
            -37494289525,
            86750494373,
            51699084035,
            48437597970,
        ],
        [52178170404, 23804224979, 8449452977, -18460275347, 31977452938, 37582208524],
        733523060,
        304794571,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        1126184621,
                        0,
                        534599796,
                        0,
                        -621682708,
                        0,
                        316368710,
                        0,
                        -169039389,
                    ],
                ],
                [1, [-1123093352, 1469759910, -914944320, -1475992574, -445754442]],
                [2, [-136753475, -1390744498, 436318124, -218713849, 460557841]],
                [3, [1143371035, -1063130588, 190415334, -248678679, 9243651]],
                [99, [-80588804]],
            ],
            "14": [
                [
                    0,
                    [
                        -341229675,
                        0,
                        -559007551,
                        0,
                        -646954714,
                        0,
                        818502558,
                        0,
                        -309255220,
                    ],
                ],
                [-1, [85644039, -748682408, 1357832798, -2095002411, -679532821]],
                [-2, [-160241056, -1188647811, 251817875, 66552033, 562007191]],
                [-3, [929945970, -932830782, 187412739, -353109525, -100397933]],
            ],
            "15": [
                [
                    0,
                    [
                        0,
                        272301290,
                        0,
                        -29628947,
                        0,
                        -8483739,
                        0,
                        -19858365,
                        0,
                        18367215,
                    ],
                ],
                [1, [-114797143, -6643467, -38710130, 17775955, 24287688]],
                [2, [2178827487, -303914145, 461089349, -143793006, 71384019]],
                [3, [61608660, -147117427, 83074748, -60679380, 15463323]],
                [99, [35040349]],
            ],
            "34": [
                [
                    0,
                    [
                        5464003828,
                        0,
                        -418357386,
                        0,
                        -261337359,
                        0,
                        209613707,
                        0,
                        -69397073,
                    ],
                ],
                [-1, [20469621, -72502365, 69444953, -105311875, -59659883]],
                [-2, [-13822099, 18440218, 479154, -46021951, 64327866]],
                [-3, [-187368928, 225774855, -173755082, 59507741, 577786]],
            ],
            "35": [
                [
                    0,
                    [
                        0,
                        115126185,
                        0,
                        142927059,
                        0,
                        -120646721,
                        0,
                        55647488,
                        0,
                        -25093917,
                    ],
                ],
                [1, [-898806318, 336062161, -283760771, -218778536, -95207125]],
                [2, [-103349644, -191995492, 82491552, 5713107, 113208370]],
                [3, [144832902, -107772686, 29361556, -3183150, -14844119]],
            ],
            "45": [
                [
                    0,
                    [
                        -50159782,
                        0,
                        -126132566,
                        0,
                        -109141791,
                        0,
                        151660762,
                        0,
                        -59992628,
                    ],
                ],
                [-1, [87591470, -66456142, 279827415, -328218377, -101279665]],
                [-2, [-89130122, -195105613, 97293214, 28680508, 118712683]],
                [-3, [89682370, -89196497, 37878957, -22545906, -48239786]],
            ],
        },
        [
            1303247576,
            508294257456,
            508653044470,
            508910467370,
            508968150407,
            509290399370,
            506921741826,
            506738213165,
            371837504893,
            373408670085,
            373687730260,
            372182077614,
            370305491049,
            372718750259,
            131588682032,
            131711713486,
            135895317690,
            132614876139,
            130725117234,
            137148816388,
            180085118,
            110599424,
            0,
            110286277,
            415742187,
            278200,
        ],
    ],
    [
        208127635,
        271647708296,
        [-308329159, 105839009, 12499635, -14722058, 7999545, 1940593, 86676],
        [
            129705717126,
            11270357641,
            -2090274704,
            -38830238682,
            84691485950,
            51147751621,
            48032247418,
        ],
        [55691893008, 14386964110, 17171400638, -13122554007, 36346009704, 41227887155],
        506356802,
        217752217,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        570153983,
                        0,
                        471295719,
                        0,
                        -438806895,
                        0,
                        202362503,
                        0,
                        -111092910,
                    ],
                ],
                [1, [-852011165, 1214549494, -724983594, -1082959396, -132345344]],
                [2, [-150888686, -1178627582, 557120412, -268520107, 329610585]],
                [3, [1166209786, -881665341, 403976365, -126114560, 54749516]],
                [99, [-57006917]],
            ],
            "14": [
                [
                    0,
                    [
                        -135439185,
                        0,
                        -368626985,
                        0,
                        -520045476,
                        0,
                        621849928,
                        0,
                        -229612029,
                    ],
                ],
                [-1, [73406091, -693652176, 1339082455, -1641500479, -390271929]],
                [-2, [-94502264, -1040102732, 323542756, -111818279, 404285677]],
                [-3, [955634558, -764648178, 399475785, -204457151, -27612307]],
            ],
            "15": [
                [
                    0,
                    [0, 43744182, 0, -21489606, 0, 15096817, 0, -10536720, 0, 10747213],
                ],
                [1, [-64274140, -31828079, -53206741, 3861040, 27931847]],
                [2, [2170380836, -178013746, 458546529, -64373539, 62213821]],
                [3, [66660906, -103956773, 65937030, -38068365, 13885335]],
                [99, [15669885]],
            ],
            "34": [
                [
                    0,
                    [
                        3690410391,
                        0,
                        -278614471,
                        0,
                        -196283032,
                        0,
                        160441739,
                        0,
                        -53247615,
                    ],
                ],
                [-1, [5297318, -61298415, 100600939, -106495591, -47521500]],
                [-2, [39886538, -235490961, 193145000, -170630521, 109377157]],
                [-3, [-188105591, 209338971, -157220144, 67866052, -10365135]],
            ],
            "35": [
                [
                    0,
                    [0, 75402968, 0, 76967932, 0, -81472882, 0, 33823669, 0, -15959357],
                ],
                [1, [-924507942, 250051939, -277685423, -150978867, 3890276]],
                [2, [-22416069, -187574220, 88800601, 2875699, 38517857]],
                [3, [179603034, -118414639, 56642090, -13430343, -3950202]],
            ],
            "45": [
                [0, [-22752812, 0, -73846298, 0, -75934381, 0, 98883538, 0, -37953117]],
                [-1, [89324520, -65990489, 216254176, -216396432, -48792771]],
                [-2, [-33068535, -234076056, 127532404, -60053979, 106647068]],
                [-3, [121360420, -80239152, 46759241, -30762957, -8594530]],
            ],
        },
        [
            694764060,
            496036914884,
            497582963167,
            494679285526,
            497651937315,
            496898266390,
            496974949600,
            497001949407,
            364436210850,
            360418153681,
            360120623679,
            356430265809,
            356637799254,
            357089725600,
            131588682032,
            131711713486,
            135133435628,
            131011802463,
            120390513397,
            124673449831,
            860087309,
            226830684,
            202427930,
            222378381,
            321591822,
            5388244,
        ],
    ],
    [
        182647050,
        277505070625,
        [-239175929, 98699312, -3642242, -3508212, 3430845, -868008, 1236483],
        [
            129226304104,
            11395418449,
            -2907304095,
            -40699548165,
            83519352480,
            50392832408,
            47811187499,
        ],
        [57302725445, 10123830419, 21432756266, -10368947860, 39017966913, 43064582811],
        389620228,
        177528024,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        442924718,
                        0,
                        413442414,
                        0,
                        -376273448,
                        0,
                        168325321,
                        0,
                        -89658865,
                    ],
                ],
                [1, [-756046810, 1138367296, -625615399, -929335366, -17410426]],
                [2, [-118588338, -1113000497, 572982663, -299642484, 278544756]],
                [3, [1165333280, -873274063, 390988830, -139829435, 51716255]],
                [99, [-45338881]],
            ],
            "14": [
                [
                    0,
                    [
                        -156844323,
                        0,
                        -281911326,
                        0,
                        -430317170,
                        0,
                        507114179,
                        0,
                        -186042926,
                    ],
                ],
                [-1, [79760417, -672489973, 1264015714, -1396944641, -243112612]],
                [-2, [-91338971, -969889511, 385565530, -151809371, 334613363]],
                [-3, [953850535, -755330546, 387797730, -202652058, -12671301]],
            ],
            "15": [
                [0, [0, 87795903, 0, -3305390, 0, -10001578, 0, -6830832, 0, 7675767]],
                [1, [-66900357, -2764385, -18038594, -4428694, 20882017]],
                [2, [2190388620, -133162762, 415595537, -43234236, 95490554]],
                [3, [71746434, -81740438, 55217462, -36208630, 10521339]],
                [99, [8811203]],
            ],
            "34": [
                [
                    0,
                    [
                        2813103153,
                        0,
                        -208885281,
                        0,
                        -155761866,
                        0,
                        127829795,
                        0,
                        -42321300,
                    ],
                ],
                [-1, [3998899, -66504903, 87056004, -75295022, -23997688]],
                [-2, [22426919, -146622217, 97527896, -86907912, 93793884]],
                [-3, [-190099008, 200714697, -151254916, 66358704, -17788776]],
            ],
            "35": [
                [
                    0,
                    [0, 45044326, 0, 81262925, 0, -66071915, 0, 28189522, 0, -13381464],
                ],
                [1, [-883301985, 180256874, -221763683, -112183116, -41022561]],
                [2, [-65756297, -123299126, 76199520, -46674321, 63414777]],
                [3, [179083951, -111140391, 53822633, -15212220, 3244635]],
            ],
            "45": [
                [0, [-21569236, 0, -56472849, 0, -60017488, 0, 77706072, 0, -29833490]],
                [-1, [88465699, -71835990, 193994510, -182282304, -30508724]],
                [-2, [-36922891, -116107633, 45278132, -5640894, 63511366]],
                [-3, [123059170, -88552235, 51206572, -19839861, -8921326]],
            ],
        },
        [
            360546806,
            491671946551,
            489683572510,
            491918230285,
            490336585423,
            491541374172,
            491111338998,
            491252488793,
            361046694104,
            360418153681,
            357484221860,
            352314621906,
            355868143131,
            357089725600,
            131588682032,
            129309873224,
            126141922877,
            124828142624,
            120525740766,
            124671292679,
            187485623,
            342971581,
            233469063,
            236805491,
            197402967,
            40708202,
        ],
    ],
    [
        173440615,
        296854266288,
        [-222078587, 81612336, -4586301, -11883337, 2818920, -1401941, 1007604],
        [
            129509157053,
            9932402092,
            -2596346380,
            -40054087710,
            83825641059,
            50836884773,
            47957193684,
        ],
        [56535634782, 12730862150, 19157990872, -11414896345, 38099883156, 42502009995],
        336938834,
        157210257,
        {
            "13": [
                [
                    0,
                    [
                        0,
                        342383256,
                        0,
                        378024586,
                        0,
                        -327197387,
                        0,
                        144812770,
                        0,
                        -77416075,
                    ],
                ],
                [1, [-678498940, 1105545566, -513079507, -786548696, 65262051]],
                [2, [-100771883, -1049138483, 583987098, -323992820, 249558137]],
                [3, [1172374420, -826944667, 436568157, -116495530, 61105304]],
                [99, [-41231509]],
            ],
            "14": [
                [
                    0,
                    [
                        -124848314,
                        0,
                        -217495943,
                        0,
                        -356972637,
                        0,
                        414278840,
                        0,
                        -151102306,
                    ],
                ],
                [-1, [79041189, -598135393, 1248472334, -1152926828, -115863788]],
                [-2, [-72822296, -897649803, 405174583, -183907263, 276619737]],
                [-3, [959453083, -711236582, 427631116, -170492337, 7883981]],
            ],
            "15": [
                [0, [0, 51203073, 0, -7516528, 0, 3091239, 0, -4034337, 0, 4237369]],
                [1, [-60756798, -373665, -9809334, 4008676, 14898058]],
                [2, [2177843283, -76153897, 394590130, -31563214, 77172595]],
                [3, [73610492, -65211446, 49610696, -25377869, 10221411]],
                [99, [6749411]],
            ],
            "34": [
                [
                    0,
                    [
                        2290537354,
                        0,
                        -163221632,
                        0,
                        -133398830,
                        0,
                        108035828,
                        0,
                        -35124871,
                    ],
                ],
                [-1, [1856657, -49396933, 97732132, -55277489, -11014456]],
                [-2, [18389029, -103765768, 80513704, -72758486, 74316538]],
                [-3, [-190999826, 197063757, -144996993, 63462413, -21563380]],
            ],
            "35": [
                [
                    0,
                    [0, 29653538, 0, 60608052, 0, -49433532, 0, 18448037, 0, -11650713],
                ],
                [1, [-911771720, 169810432, -216818197, -84883973, -32292614]],
                [2, [-28835022, -151078553, 88552105, -38428948, 45954339]],
                [3, [178832070, -106699904, 61439785, -13775695, 6075188]],
            ],
            "45": [
                [0, [-17058454, 0, -36113670, 0, -49965515, 0, 60079049, 0, -22190394]],
                [-1, [84301408, -76444475, 192960755, -151814502, -8472220]],
                [-2, [-49417694, -120396059, 70372561, -37243998, 51915614]],
                [-3, [128426093, -82413720, 56045217, -19927555, 1994688]],
            ],
        },
        [
            3056078539,
            487784540057,
            487942334120,
            487117956020,
            487279253951,
            487419488520,
            487178152372,
            487239450589,
            360203975798,
            351783907206,
            356059800696,
            352314621906,
            346703787635,
            356203221394,
            131297733687,
            128819872778,
            126234091647,
            121482482389,
            120728291732,
            124453877634,
            3753909940,
            9208775052,
            9220676801,
            9275503518,
            9120675127,
            173116902,
        ],
    ],
    [
        0,
        0,
        [0, 0, 0, 0, 0, 0, 0],
        [
            126068865015,
            13799092748,
            -736606219,
            -31696629680,
            73473767284,
            46246166576,
            37919025872,
        ],
        [55182252432, 20204625954, 17653719077, -10133833153, 67974409829, 46536281924],
        313229696,
        147004020,
        {
            "13": [
                [0, [0, 47112436, 0, 7594582, 0, -15174011, 0, 5511574, 0, -857034]],
                [1, [-38947586, 26445934, -78149656, -17068158, -23315890]],
                [2, [27951142, -82798342, 107640449, -101748541, 15670623]],
                [3, [-26196275, -87460154, -70292923, -23091021, -14721092]],
            ],
            "14": [
                [0, [33107343, 0, 154145983, 0, -25767053, 0, -25524491, 0, 13680024]],
                [-1, [-36848501, -9244021, -4736046, -80663656, -23866202]],
                [-2, [5365411, -231479808, 229547280, -213595850, -12512141]],
                [-3, [-36141858, -95478470, -73415442, -13898916, -4998839]],
            ],
            "34": [
                [
                    0,
                    [653587710, 0, -204930158, 0, -14174594, 0, 56529149, 0, -20622974],
                ],
                [-1, [-101066360, -23785548, -9008013, 8086502, 4196329]],
                [-2, [191851447, -550869119, 469918849, -156265116, 1453100]],
                [-3, [-26458600, 11082426, -5769197, -7525242, -12812273]],
            ],
        },
        [],
    ],
]
POLAR = [[1, 0], [10000000000, 2679491924], [10000000000, 5773502692], [1, 1]]
AZIMUTH = [
    [1, 0],
    [10000000000, 4142135624],
    [10000000000, 10000000000],
    [10000000000, 24142135624],
    [0, 1],
]

if __name__ == "__main__":
    run()
