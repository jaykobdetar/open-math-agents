"""Exact survival bound for oriented bond percolation.

Jacobi recurrence inspired by nikcron (#260597). Use a finite matrix
identity for each of the four transitions, then average the signed
one-vacancy terms over a random generation. All tests below are integer
or rational, including the error bounds for dyadic products.
"""

import json
from fractions import Fraction as F

import numpy as np


def require(x, msg):
    if not x:
        raise ArithmeticError(msg)


S = 1 << 180
N = 54
LIMIT = 20
G = 17


def submatrix(A, m, n=None):
    return A[:m, : (m if n is None else n)]


def rational_matrices():
    p = F(P, 10**6)
    q = 1 - p
    m = len(DELTA) + 1
    n = m + 7
    eye = np.eye(n, dtype=object)
    d = [1 - q * q] + [1 + F(i, 10**8) for i in DELTA] + [F(1)] * (n - m)
    K = np.diag([(1 - t) / (q * q) for t in d])
    a = [(q / p) ** 2]
    b = [a[0] ** 2 / d[1]]
    u, v, y = 1 / (p * p), (1 + q) / p, 2 * a[0]
    for i in range(1, m):
        h = (1 - 1 / d[i]) * u
        a.append(1 + (y - 1 - h) / d[i])
        b.append((b[-1] - (1 - 1 / d[i]) * v + (1 - a[i]) * h) / (d[i] * d[i + 1]))
        y = a[i] - h / d[i]
        u, v = u / d[i] ** 2, v / d[i]
    a.extend([y] * (n - m))
    b.extend([b[-1]] * (n - m - 1))
    T = np.diag(a) + np.diag(b, 1) + np.eye(n, k=-1, dtype=object)
    w = [F(1)]
    for t in b:
        w.append(w[-1] * t)
    B = T + (eye - T) @ K
    E = T + q * (eye - T) @ K
    C = T + q * q * (eye - T) @ K
    require(all(x > 0 for x in b) and np.all(T >= 0) and np.all(B >= 0), "letters")
    require(np.array_equal(B[:, 0], eye[:, 0]), "vacant padding")

    def adj(A):
        return (A.T * np.array(w)) * np.array([1 / t for t in w])[:, None]

    require(np.array_equal(T, adj(T)), "Jacobi symmetry")
    z = F(999999, 10**6)
    y = F(4)
    require(1 / y + a[-1] + b[-1] * y <= z, "tail norm")
    for i in reversed(range(m)):
        y = 1 / (z - a[i] - b[i] * y)
        require(y > 0, "Schur vector")
    require(1 / y >= F(39, 100), "survival probability")
    # Propose a shift coefficient from two columns of the single-run
    # intertwiner. Only the explicit identities below are required.
    A = E[:, 0]
    D = 0 * A
    for j in range(m):
        A, D = C @ A - a[j] * A - (b[j - 1] * D if j else 0), A
    alpha = -A[0] / D[0]
    Q = eye + alpha * np.eye(n, k=1, dtype=object)

    def conjugate(A):
        out = A @ Q
        for i in reversed(range(n - 1)):
            out[i] -= alpha * out[i + 1]
        out[:, -1] = T[:, -1]
        return out

    U, V = conjugate(T), conjugate(B)
    for A, X in ((T, U), (B, V)):
        require(not np.any((Q @ X - A @ Q)[:, :-2]), "conjugation")
    s = m + 1
    for A in (B, C, E, U, V):
        require(
            not np.any((A - T)[s:]) and not np.any((A - T)[:, s:]), "letter support"
        )
    require(np.array_equal(V[:, 0], eye[:, 0]), "right padding")

    # Solve the 11 transition successively in columns. U has unit
    # subdiagonal. The two bridges have the same scalar tail.
    c = p
    for x in d[1:m]:
        c *= x
    H = -c * eye
    H[0, 0] = -p
    rhs = q * q * K @ Q
    for j in range(m - 1):
        H[:, j + 1] = adj(C) @ H[:, j] + rhs[:, j] - H[:, : j + 1] @ U[: j + 1, j]
    J = -c * (eye - K)
    d00 = J @ V - adj(B) @ J
    d01 = -q * K @ Q + J @ U - adj(E) @ H
    d10 = p * K @ Q + H @ V - adj(E) @ J
    d11 = -rhs + H @ U - adj(C) @ H
    require(not np.any(d11), "11 identity")
    require(
        not np.any(d00[0])
        and not np.any(d00[:, 0])
        and not np.any(d01[0])
        and not np.any(d10[:, 0]),
        "end identities",
    )
    for A in (d00, d01, d10):
        require(not np.any(A[s:]) and not np.any(A[:, s:]), "residual support")

    # Rescale vectors by g_i -> g_i/4^i. All pairings below are ordinary
    # transposes, with W already absorbed into the residuals.
    def letter(A):
        out = np.zeros((N, N), dtype=object)
        for i in range(N):
            for j in range(N):
                if i < n and j < n:
                    out[i, j] = A[i, j] * F(4**j, 4**i)
                elif j == i:
                    out[i, j] = a[-1]
                elif j == i - 1:
                    out[i, j] = F(1, 4)
                elif j == i + 1:
                    out[i, j] = 4 * b[-1]
        return out

    def pair(A):
        out = np.zeros((N, N), dtype=object)
        for i in range(s):
            for j in range(s):
                out[i, j] = w[i] * A[i, j] * 4 ** (i + j)
        return out

    return (
        [letter(A) for A in (B, C, E, U, V)],
        [pair(A) for A in (d00, d01, d10)],
        a[-1],
        b[-1],
        q,
        s,
    )


def ratios(row):
    return [F(i, 10**8) for i in row] + [
        F(ETA * (j + 1), 10**8 * (j + 2)) for j in range(G, N)
    ]


def cones(letters, a, b):
    B, C, E, U, V = letters
    eta = F(ETA, 10**8)
    require(0 < eta <= 4 * a and eta**2 <= 16 * b, "uniform cone")
    projected = []
    for side, rows in enumerate((LEFT, RIGHT)):
        require(
            len(rows) == 16 and all(len(row) == G and min(row) > 0 for row in rows),
            "cone data",
        )
        rs = list(map(ratios, rows))
        for s, r in enumerate(rs):
            X = np.eye(G + 3, dtype=object)
            for i in range(G + 2):
                X[:, i + 1] += r[i] * X[:, i]
            for bit in (0, 1):
                A = (V, U)[bit] if side else (B, E, E, C)[2 * (s % 2) + bit]
                Y = A[: G + 2, : G + 3] @ X
                nxt = rs[(2 * s + bit) % 16]
                for j in range(G + 1):
                    require(np.all(Y[j] >= nxt[j] * Y[j + 1]), "cone transition")
        # For a projected argument use lower ratios common to all its
        # possible histories. They need not themselves be invariant.
        for group in [rs] if side else [rs[::2], rs[1::2]]:
            projected.append(
                [(min(v).numerator, min(v).denominator) for v in zip(*group)]
            )
    return projected


def approximate(A):
    return np.array([[int(x * S // 1) for x in row] for row in A], dtype=object)


class Band:
    def __init__(self, A):
        self.M = approximate(A)
        self.norm = max(abs(self.M).sum(axis=0))
        self.block = {}

    def get(self, d):
        if d not in self.block:
            require(d < N, "insufficient letter size")
            self.block[d] = self.M[:d, : d + 1].copy()
        return self.block[d]


class Pair:
    """Center/S with entrywise absolute error <= err/S on its rectangle.
    Identically zero off that rectangle."""

    def __init__(self, center, err=1):
        self.M = center
        self.err = err
        self.size = abs(center).max() + err

    def __add__(self, other):
        m, n = map(max, self.M.shape, other.M.shape)
        u = np.zeros((m, n), dtype=object)
        for v in (self.M, other.M):
            i, j = v.shape
            u[:i, :j] += v
        return Pair(u, self.err + other.err)

    def scale(self, x):
        a, b = x.numerator, x.denominator
        return Pair((a * self.M) // b, 1 + (abs(a) * self.err + b - 1) // b)

    def act(self, T, left=False):
        d = self.M.shape[0 if left else 1]
        X = T.get(d)
        Y = X.T @ self.M if left else self.M @ X
        return Pair(Y // S, 1 + (T.norm * self.err + d * self.size + S - 1) // S)

    def l(self, T, k=1):
        x = self
        for _ in range(k):
            x = x.act(T, True)
        return x

    def r(self, T, k=1):
        x = self
        for _ in range(k):
            x = x.act(T)
        return x

    def positive(self, ratios, x, zero):
        m, n = self.M.shape
        lo = self.M - self.err
        # Only for the three long-gap terms. The indicated row or
        # column is known identically zero from the end identities.
        if "r" in zero:
            lo[0] = 0
        if "c" in zero:
            lo[:, 0] = 0
        for j, (a, b) in enumerate(ratios[: m - 1]):
            lo[j + 1] += (a * lo[j]) // b
        for j, (a, b) in enumerate(x[: n - 1]):
            lo[:, j + 1] += (a * lo[:, j]) // b
        return np.min(lo) >= 0


def tests(bands, res, s, q):
    B, C, E, U, V = bands
    d00, d01, d10 = [Pair(approximate(submatrix(A, s))) for A in res]
    R = d10.r(U) + d01.l(E)
    rho = 1 / (q * q) - 1
    # The isolated one-vacancy gap.
    yield "isolated", R.l(E).l(B, LIMIT - 2).r(V, LIMIT - 1), 0, ""
    # F_j is the error across j vacant symbols followed by one wet
    # symbol, starting in the vacant state.
    F0 = d01
    left = R.l(C)
    right = R.r(U)
    last = d00.r(U)
    front = d10.r(V)
    for k in range(2, LIMIT + 1):
        F0 = last + F0.l(B)
        base = front.r(U) + F0.l(E)
        for i in range(3):
            for j in range(3):
                M = base
                if i:
                    M = M + right.scale(i * rho / 2)
                if j:
                    M = M + left.scale(j * rho / 2)
                if i == 2:
                    M = M.l(E).l(B, LIMIT - 2)
                if j == 2:
                    M = M.r(V, LIMIT - 1)
                yield (k, i, j), M, int(i != 2), ""
        last = d00.r(V, k - 1).r(U)
        front = front.r(V)
        right = R.r(V, k - 1).r(U)
        left = R.l(E).l(B, k - 2).l(E)

    # Split a long gap at the first two and last one vacant symbols.
    # The central propagation only requires these three pairings.
    yield "prefix", (d10.r(V) + d00.l(E)).r(V), 1, "c"
    yield "suffix", (d00.r(U) + d01.l(B)).l(B), 0, "r"
    yield "middle", d00.l(B).r(V), 0, "rc"


def negative_control(letters, q):
    # An explicit obstruction to the deterministic one-step comparison.
    B, C, E = [submatrix(A, 21) for A in letters[:3]]
    T = (C - q * q * B) / (1 - q * q)
    word = [1] * 7 + [0, 1, 0] + [1] * 7 + [0]
    x = np.eye(len(B), dtype=object)[:, 0]
    y = x.copy()
    for i in reversed(range(len(word))):
        x = (B, T)[word[i]] @ x
        y = (B, E, C)[word[i - 1] + word[i]] @ y
    diff = x - y
    r = np.zeros_like(diff)
    for i in range(len(diff) - 2, 0, -1):
        r[i - 1] = 4 * ((1 - T[i, i]) * r[i] - T[i, i + 1] * r[i + 1] - diff[i])
    require(np.array_equal(diff, r - T @ r) and r[0] < -F(1, 10**6), "signed control")


def main():
    letters, res, a, b, q, s = rational_matrices()
    negative_control(letters, q)
    g0, g1, h = cones(letters, a, b)
    bands = list(map(Band, letters))
    B, C, E, U, V = bands
    prev = (((B, 0), (E, 1)), ((E, 0), (C, 1)))
    count = 0
    largest = 0
    for label, M, state, zero in tests(bands, res, s, q):
        stack = [(M, state, 0, 0)]
        begin = count
        while stack:
            A, i, j, k = stack.pop()
            count += 1
            largest = max(largest, j, k)
            require(count < 150000, "context budget")
            if A.positive(g1 if i else g0, h, zero):
                continue
            require(not zero, "long gap")
            require(max(j, k) < 19, "unresolved context")
            if j <= k:
                stack.extend((A.l(T), bit, j + 1, k) for T, bit in prev[i])
            else:
                stack.extend((A.r(T), i, j, k + 1) for T in (U, V))
        if count - begin > 50:
            print("gap test", label, "nodes", count - begin, flush=True)
    print("context checks", count, "deepest side", largest)
    print(json.dumps({"interval": ["0", str(F(P, 10**6))]}))


P = 654898
DELTA = [1377500, 143325, -275988, 140564, -36571]
ETA = 95782484
LEFT = [
    [
        186851533,
        47768194,
        62884260,
        77058046,
        77934510,
        82189567,
        84126851,
        85706910,
        86891310,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        87912074,
        63628180,
        63659139,
        75621407,
        78708709,
        81949640,
        84161544,
        85706910,
        86891310,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        69103037,
        63276991,
        66242475,
        75327652,
        78740051,
        82001101,
        84128356,
        85714333,
        86891310,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        53592701,
        66628500,
        66455799,
        74839765,
        79008138,
        81918100,
        84140297,
        85714333,
        86891310,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        110595774,
        53839344,
        66757696,
        77117440,
        77939555,
        82264048,
        84090275,
        85710861,
        86892916,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        64013010,
        62490986,
        67362179,
        75685416,
        78713163,
        82023253,
        84124890,
        85710861,
        86892916,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        59547112,
        62477727,
        67892160,
        75571927,
        78724318,
        82040922,
        84113378,
        85713416,
        86892916,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        48360379,
        65080502,
        68090945,
        75083692,
        78992202,
        81957784,
        84125313,
        85713416,
        86892916,
        87795878,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        147222430,
        50906445,
        65796237,
        77842273,
        77969666,
        82216660,
        84125503,
        85702750,
        86892930,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        75821603,
        62273117,
        66505466,
        76393531,
        78744375,
        81976572,
        84160216,
        85702750,
        86892930,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        63292580,
        62311337,
        67876527,
        76060884,
        78776203,
        82027616,
        84126832,
        85710155,
        86892930,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        50279418,
        65196124,
        68090734,
        75569061,
        79044470,
        81944560,
        84138781,
        85710155,
        86892930,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        104576746,
        54045945,
        67485841,
        77549530,
        77990221,
        82276121,
        84090957,
        85708951,
        86893483,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        61775312,
        62092879,
        68095507,
        76109946,
        78764701,
        82035265,
        84125583,
        85708951,
        86893483,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        58116109,
        62141310,
        68498524,
        75992674,
        78775805,
        82052854,
        84114043,
        85711504,
        86893483,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
    [
        47494089,
        64631249,
        68701663,
        75501878,
        79043991,
        81969695,
        84125982,
        85711504,
        86893483,
        87796229,
        88499675,
        89055271,
        89498972,
        89856644,
        90147194,
        90384739,
        90580013,
    ],
]
RIGHT = [
    [
        302410320,
        39867018,
        55365720,
        76140120,
        75786494,
        81178251,
        83360643,
        85159577,
        86488383,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        41266629,
        72696820,
        58537391,
        72374467,
        77636702,
        80645019,
        83433402,
        85159577,
        86488383,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        125215614,
        48565082,
        60984952,
        75532339,
        75818739,
        81314828,
        83285846,
        85175043,
        86488383,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        31142650,
        64857780,
        63750768,
        71798270,
        77669071,
        80779220,
        83358314,
        85175043,
        86488383,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        189796875,
        43615392,
        59238620,
        76939325,
        75729164,
        81230007,
        83356511,
        85151318,
        86491722,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        34761055,
        65148216,
        62275422,
        73153567,
        77577487,
        80696213,
        83429309,
        85151318,
        86491722,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        110638346,
        48207780,
        62197237,
        76225308,
        75764617,
        81365981,
        83281184,
        85166724,
        86491722,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        29392270,
        62589884,
        65006860,
        72474155,
        77613160,
        80829816,
        83353691,
        85166724,
        86491722,
        87497751,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        245742831,
        41877852,
        57993453,
        77242636,
        75921090,
        81190671,
        83366970,
        85155401,
        86488220,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        38180145,
        68558310,
        61100954,
        73440607,
        77775265,
        80657352,
        83439757,
        85155401,
        86488220,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        116779370,
        48066248,
        61939161,
        76589454,
        75951912,
        81326918,
        83292090,
        85170874,
        86488220,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        30075629,
        63172355,
        64756808,
        72820376,
        77806174,
        80791227,
        83364586,
        85170874,
        86488220,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        181467134,
        43820628,
        59950931,
        77485583,
        75845653,
        81242603,
        83362426,
        85147001,
        86491546,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        34143024,
        64521733,
        62983910,
        73680254,
        77697406,
        80708718,
        83435251,
        85147001,
        86491546,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        108834777,
        48126492,
        62649385,
        76775531,
        75879909,
        81378262,
        83287018,
        85162414,
        86491546,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
    [
        29151474,
        62318143,
        65475253,
        73004717,
        77731850,
        80842009,
        83359552,
        85162414,
        86491546,
        87498480,
        88278391,
        88891910,
        89380251,
        89772953,
        90091396,
        90351422,
        90564995,
    ],
]

if __name__ == "__main__":
    main()
