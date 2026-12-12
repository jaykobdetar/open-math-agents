"""Time-changed martingale bounds for the pure zero-field SK model."""

import json
from fractions import Fraction as Q
from itertools import pairwise
from math import factorial, isqrt

import numpy as np

# The integer step heights appear below.
T = np.longdouble
LOG2 = T(3465735902799726547) / T(5000000000000000000)
G0 = T(398942280401432678) / T(10**18)
HEIGHT_DEN = 1 << 38
SUB = 8
TDEN = 512**3 * SUB
OUT = 1 << 40


def exp_small(z):
    # Exact power-of-two scaling after reduction to [-.36,.36].
    k = np.rint(z / LOG2).astype(np.int32)
    a = z - k * LOG2
    assert abs(k).max() <= 180 and abs(a).max() < T(36) / 100
    v = T(1)
    for j in range(18, 0, -1):
        v = 1 + a * v / j
    return np.ldexp(v, k)


def log_value(x):
    f, k = np.frexp(x)
    assert (f >= T(1) / 2).all() and (f < 1).all() and abs(k).max() <= 64
    a = (f - 1) / (f + 1)
    a2 = a * a
    v = T(1) / 45
    for j in range(43, 0, -2):
        v = T(1) / j + a2 * v
    return LOG2 * k + 2 * a * v


def normal_cdf(x):
    assert abs(x).max() <= 14
    y = x * x
    a = T(1)
    for j in range(420, 0, -1):
        a = 1 + a * y / (2 * j + 1)
    return T(1) / 2 + G0 * x * exp_small(-y / 2) * a


def positive_sqrt(q):
    a = np.sqrt(q)
    assert 0 < a and abs(a * a - q) * T(10**18) <= q
    return a


def last(grid, final_m):
    n, h, remaining = grid
    a = T(final_m) / HEIGHT_DEN
    x = np.arange(n + 1, dtype=T) * h
    sigma = positive_sqrt(T(remaining) / TDEN)
    y = x / sigma
    u = a * sigma
    e = exp_small(a * x)
    z1 = normal_cdf(u + y) * e
    z2 = normal_cdf(u - y) / e
    z = z1 + z2
    v = (z1 - z2) / z
    w = 2 * G0 * exp_small(-(y * y + u * u) / 2) / (sigma * z) + a * (1 - v * v)
    return z, v, w


def size_at_least(t):
    # least nonnegative integer with square >= t
    return 1 + isqrt((t.numerator - 1) // t.denominator)


def schedule(split=SUB):
    """Time and spatial grids. Only the dual calculation subdivides the steps."""
    assert split in (1, SUB)
    assert len(HEIGHTS) == 512 and 0 < HEIGHTS[0] and max(HEIGHTS) < 1 << 52
    assert all(a <= b for a, b in pairwise(HEIGHTS))
    heights = []
    time_left = []
    for j in range(512, 1, -1):
        for t in range(0, SUB, SUB // split):
            time_left.append((SUB - t) * j**3 + t * (j - 1) ** 3)
            heights.append(HEIGHTS[512 - j])
    heights.append(HEIGHTS[-1])
    time_left.append(SUB)
    grid = []
    scale = 1
    for i, (tau, a) in enumerate(zip(time_left, heights)):
        dt = tau - (time_left[i + 1] if i + 1 < len(time_left) else 0)
        assert dt > 0 and 16 * a * a * tau <= 25 * TDEN * HEIGHT_DEN**2
        while dt * scale**2 < 225 * TDEN:
            scale *= 2
        n = size_at_least(Q(144 * tau * scale * scale, TDEN)) if i else 0
        assert n <= 13000 and scale < 1 << 30
        grid.append((n, T(1) / scale, tau))
    return heights, grid


def step(grid, heights, i, values):
    # Lattice input to the Gaussian operator and its kernel at t_i.
    n, h, tau = grid[i]
    count, hy, tau2 = grid[i + 1]
    dt = T(tau - tau2) / TDEN
    sd = positive_sqrt(dt)
    a = T(heights[i]) / HEIGHT_DEN
    step = int(h / hy)
    k = size_at_least(Q(196 * (tau - tau2) * int(1 / hy) ** 2, TDEN))
    assert 1 <= step <= 2 and k <= 850 and a * sd < T(9) / 10
    if len(grid) > 512:
        assert k <= 520 and a * sd < T(31) / 100
    pad = n * step + k
    value = values[: pad + 1]
    if heights[i] != heights[i + 1]:
        value = exp_small(log_value(value) * (T(heights[i]) / T(heights[i + 1])))
    if pad > count:
        out = exp_small(a * hy * np.arange(count + 1, pad + 1, dtype=T))
        value = np.concatenate((value, out))
    z = np.arange(k, -k - 1, -1, dtype=T) * hy / sd
    kernel = (G0 * hy / sd) * exp_small(-(z * z + a * a * dt) / 2)
    return value, kernel, z, sd, step


def backward(heights, grid):
    """Positive Cole-Hopf factors on the half grids, using even symmetry."""
    r = [None] * len(grid)
    r[-1], ul, wl = last(grid[-1], heights[-1])
    for i in range(len(grid) - 2, -1, -1):
        v, k, _, _, h = step(grid, heights, i, r[i + 1])
        cap = len(k) // 2
        r[i] = np.convolve(np.concatenate((v[cap:0:-1], v)), k, "valid")[::h].copy()
        assert len(r[i]) == grid[i][0] + 1 and r[i].min() > T(9) / 10
    return r, ul, wl


def dispersion(heights, grid, r, ul, wl):
    """Propagate folded masses and bound the four nodal observables."""
    prob = np.ones(1, dtype=T)
    log = []
    for i, (n, h, tau) in enumerate(grid):
        if i == len(grid) - 1:
            u, w = ul, wl
        else:
            value, kernel, z, sd, st = step(grid, heights, i, r[i + 1])
            cap = len(kernel) // 2
            mix = np.concatenate((value[cap:0:-1], value))
            a = T(heights[i]) / HEIGHT_DEN
            # First two standardized moments of the tilted kernel.
            mean = np.convolve(mix, kernel * z, "valid")[::st] / r[i]
            second = np.convolve(mix, kernel * z * z, "valid")[::st] / r[i]
            u = mean / (a * sd)
            w = (second - mean * mean - 1) / (a * sd * sd)
        assert len(prob) == len(w) == n + 1 and prob.min() >= 0
        moments = (
            np.sum(prob * (1 - u * u)),
            np.sum(prob * w),
            np.sum(prob * w * w),
            w[0],
        )
        log.append(tuple(int(x * OUT) for x in moments))
        if i == len(grid) - 1:
            break
        # Transpose of the normalized grid transition. Only nonnegative
        # target sites are kept. Fold mass at a common zero just once.
        norm = prob / r[i]
        norm[0] *= 2
        start = np.zeros(2 * st * n + 1, dtype=T)
        start[::st] = np.concatenate((norm[:0:-1], norm))
        out = np.convolve(start, kernel, "full")[n * st + cap :] * value
        out[0] /= 2
        m = grid[i + 1][0] + 1
        prob = out[:m] if len(out) >= m else np.pad(out, (0, m - len(out)))
    return log


def ceil_to(x, scale=10**12):
    return Q(-(-x * scale // 1), scale)


def floor_to(x, scale=10**12):
    return Q(x * scale // 1, scale)


def sqrt_down(x):
    assert x >= 0
    g = 10**12
    return Q(isqrt(x.numerator * g * g // x.denominator), g)


def check_rounding(heights, grid):
    # Estimate local logarithmic errors by backward transport through the powers.
    assert len(grid) <= 4100
    err = Q(0)
    margins = []
    for i in reversed(range(len(grid))):
        a = Q(heights[i], HEIGHT_DEN)
        dt = Q(grid[i][2] - (grid[i + 1][2] if i + 1 < len(grid) else 0), TDEN)
        assert dt >= Q(1, 200000000)
        err = ceil_to(
            err + (Q(2, 10**15) if i + 1 < len(grid) else Q(2, 10**14)) / a, 10**24
        )
        assert err * a < Q(22, 10**13)
        eu = ceil_to(10 * err / sqrt_down(dt), 10**15)
        ew = ceil_to(40 * err / dt, 10**15)
        assert eu < Q(1, 10**8) and ew < Q(1, 10**6)
        margins.append((eu, ew))
    return err, margins[::-1]


def energy(heights, grid, r0, err):
    p = Q(*r0)
    assert 1 < p < Q(11, 10)
    y = (p - 1) / (p + 1)
    f = 2 * sum(y**j / j for j in range(1, 22, 2))
    h0 = Q(heights[0], HEIGHT_DEN)
    tail = 3 * y**23 / h0
    adj = sum(
        Q(x * (y * y - z * z), 4 * HEIGHT_DEN * TDEN**2)
        for x, y, z in zip(
            heights, [a[2] for a in grid], [a[2] for a in grid[1:]] + [0]
        )
    )
    return floor_to(f / h0 + adj - err, 10**16), ceil_to(
        f / h0 + adj + err + tail, 10**16
    )


def deductions(heights, grid, log, margins, parts=8):
    # bounds for (1-h), A, B, sup psi_xx.
    m = [Q(i, HEIGHT_DEN) for i in heights]
    tau = [Q(a[2], TDEN) for a in grid]
    dt = [p - q for p, q in pairwise(tau)]
    threshold = []
    target = []
    A = []
    low = []
    high = []
    M = []
    for (h, a, b, v), (eu, ew) in zip(log, margins, strict=True):
        hh, aa, bb, vv = [Q(int(i), OUT) for i in (h, a, b, v)]
        assert (
            abs(hh) <= Q(11, 10)
            and abs(aa) <= 2
            and Q(1, 4) <= bb <= 2
            and 0 < vv < 100000
        )
        threshold.append(3 * eu + Q(21, 10**9) * abs(hh) + Q(1, 10**10))
        target.append(hh)
        A.append(aa + ew + Q(6, 10**8))
        eb = 3 * ew + Q(6, 10**8)
        low.append(bb - eb)
        high.append(bb + eb)
        M.append(vv + ew + Q(2, 10**12))

    # Check that the enclosures obey the integrated drift identity.
    for i in range(len(dt)):
        slack = 2 * Q(2, 10**6) + m[i] * (threshold[i] + threshold[i + 1])
        assert abs(A[i + 1] - A[i] - m[i] * (target[i + 1] - target[i])) <= slack
    # bend bounds max(0,-B'') times the squared cell length.
    bend = []
    for i, d in enumerate(dt):
        a = 5 * (m[i] * M[i + 1] * d) ** 2
        assert a < 8
        bend.append(ceil_to(a * max(high[i], high[i + 1]) / (1 - a / 8)))
    jump = sum(
        (m[i] - m[i - 1]) * (abs(tau[i] - target[i]) + threshold[i]) ** 2 / 4
        for i in range(1, len(m))
    )
    tail = A[-1] * (tau[-1] + target[-1] + threshold[-1]) / 2
    acc = Q(0)
    for i, d in enumerate(dt):
        a = i - int(i % SUB > 0)
        b = i + int(i % SUB < SUB - 1)
        assert m[a] == m[i] == m[b] and dt[a] == d == dt[b]

        # Use the nodal lower estimates and extrapolate a neighboring
        # chord after adding a quadratic to give convexity.
        for j in range(parts):
            t0 = Q(j, parts)
            t1 = Q(j + 1, parts)
            U = max(
                (1 - t) * high[i] + t * high[i + 1] + bend[i] * t * (1 - t) / 2
                for t in (t0, t1)
            ) + bend[i] / (8 * parts**2)
            L = 0
            if a < i:
                c = max(bend[a], bend[i])
                L = max(
                    L,
                    min(
                        low[i] + t * (low[i] - high[a]) - c * t * (1 + t) / 2
                        for t in (t0, t1)
                    ),
                )
            if i < b:
                c = max(bend[b], bend[i])
                L = max(
                    L,
                    min(
                        low[i + 1]
                        + t * (low[i + 1] - high[b + 1])
                        - c * t * (1 + t) / 2
                        for t in (1 - t0, 1 - t1)
                    ),
                )
            assert 0 <= L <= U
            loss = max(1 - sqrt_down(L), sqrt_down(U) + Q(1, 10**12) - 1)
            acc += ceil_to(A[i] * loss * loss * d / (2 * parts), 10**24)
    print(
        "Upper bounds in units of 1e-16 (jumps, terminal, bulk)",
        *[int(ceil_to(y, 10**16) * 10**16) for y in (jump, tail, acc)],
    )
    return ceil_to(jump + tail + acc, 10**16)


def hardware():
    info = np.finfo(T)
    if not __debug__ or info.nmant < 63 or info.maxexp < 1024:
        raise ArithmeticError("Run with assertions and binary extended precision.")
    np.seterr(over="raise", divide="raise", invalid="raise", under="ignore")
    # Exercise the long-double dot and convolution paths at both extremes.
    for length in (1, 1701):
        x = np.zeros(length, dtype=T)
        x[0] = T(1) + T(1) / (1 << 59)
        y = np.convolve(x, np.ones_like(x), "valid")
        assert y.dtype == np.dtype(T) and y[0] == x[0] and y[0] > 1

    def atan(q):
        s = sum((-1) ** j * Q(1, (2 * j + 1) * q ** (2 * j + 1)) for j in range(32))
        return s, s + Q(1, 65 * q**65)

    a, b = atan(5)
    c, d = atan(239)
    pi0 = 16 * a - 4 * d
    pi1 = 16 * b - 4 * c
    s = Q(*G0.as_integer_ratio())
    e = Q(1, 10**18)
    assert (s - e) ** 2 * 2 * pi1 < 1 < (s + e) ** 2 * 2 * pi0
    l = sum(Q(2, j * 3**j) for j in range(1, 51, 2))
    k = Q(*LOG2.as_integer_ratio())
    assert k - e / 5 < l < l + Q(3, 3**51) < k + e / 5
    assert 2 * Q(36, 100) ** 19 / factorial(19) < Q(1, 10**24)
    assert 3 * Q(1, 3) ** 47 < Q(1, 10**21)
    # Tail of the entire normal CDF expansion, |x| <= 14.
    assert 28 * Q(98**421, factorial(421)) < Q(1, 10**60)
    # Strip quadrature factor.
    assert sum((21 * pi0) ** i / factorial(i) for i in range(112)) > 4 * 10**28


def main():
    hardware()
    heights, coarse = schedule(1)
    err, _ = check_rounding(heights, coarse)
    r = backward(heights, coarse)[0][0][0]
    lo, hi = energy(heights, coarse, r.as_integer_ratio(), err)
    heights, grid = schedule()
    err, margins = check_rounding(heights, grid)
    values, ul, wl = backward(heights, grid)
    lo2, hi2 = energy(heights, grid, values[0][0].as_integer_ratio(), err)
    assert max(lo, lo2) <= min(hi, hi2)
    moments = dispersion(heights, grid, values, ul, wl)
    cost = deductions(heights, grid, moments, margins)
    low = floor_to(lo - cost, 10**14)
    high = ceil_to(hi, 10**14)
    assert 0 < low < high < 1
    print(json.dumps({"interval": [str(low), str(high)]}))


# Gamma_j = HEIGHTS[j] / 2**38, j = 0,...,511.
HEIGHTS = (
    1075370678,
    3247673580,
    5381302099,
    7533931641,
    9646499950,
    11777292053,
    13866951085,
    15974336983,
    18039773793,
    20122668085,
    22163004855,
    24220714299,
    26235425969,
    28267575025,
    30256422041,
    32262892028,
    34225865313,
    36206744608,
    38144020507,
    40099563714,
    42011467036,
    43942061494,
    45829035169,
    47735173452,
    49597753608,
    51480010897,
    53318806391,
    55177821915,
    56993497486,
    58829959246,
    60623221703,
    62437853939,
    64209440811,
    66002993731,
    67753663963,
    69526905323,
    71257431697,
    73011139927,
    74722302860,
    76457261477,
    78149843998,
    79866837097,
    81541620771,
    83241429375,
    84899191079,
    86582590224,
    88224099543,
    89891855989,
    91517873201,
    93170743641,
    94782018139,
    96420747828,
    98018016951,
    99643338684,
    101227326836,
    102839960246,
    104411378294,
    106012029324,
    107571574243,
    109160934881,
    110709289517,
    112288037663,
    113825870706,
    115394670169,
    116922636211,
    118482136848,
    120000876528,
    121551714439,
    123061854728,
    124604652522,
    126106807003,
    127642174172,
    129136943391,
    130665476670,
    132153448573,
    133675732347,
    135157482700,
    136674089455,
    138150182309,
    139661673115,
    141132661246,
    142639586239,
    144106011669,
    145608910521,
    147071305014,
    148570707433,
    150029592978,
    151526019235,
    152981908549,
    154475869947,
    155929266990,
    157421266380,
    158872666836,
    160363199110,
    161813090887,
    163302643472,
    164751507178,
    166240560536,
    167688869968,
    169177898045,
    170626120682,
    172115591384,
    173564188839,
    175054564528,
    176503992997,
    177995730918,
    179446441658,
    180939994403,
    182392434164,
    183888250103,
    185342861573,
    186841385313,
    188298607533,
    189800280322,
    191260549140,
    192765809300,
    194229557762,
    195738841103,
    197206499878,
    198720240117,
    200192237886,
    201710867047,
    203187630919,
    204711579726,
    206193535628,
    207723233899,
    209210806973,
    210746684016,
    212240298989,
    213782783987,
    215282865573,
    216832387962,
    218339361227,
    219896351086,
    221410641831,
    222975530248,
    224497565393,
    226070784840,
    227600992792,
    229182977513,
    230721788525,
    232312974911,
    233860821469,
    235461648426,
    237018965617,
    238629874936,
    240197100830,
    241818537571,
    243396113584,
    245028526460,
    246616897731,
    248260739473,
    249860355261,
    251516083004,
    253127397055,
    254795472734,
    256418943661,
    258099834410,
    259735926085,
    261430104608,
    263079286587,
    264787231559,
    266449979445,
    268172175958,
    269848971807,
    271585911747,
    273277244509,
    275029426982,
    276735792912,
    278503724669,
    280225627755,
    282009823645,
    283747776031,
    285548759442,
    287303281902,
    289121585197,
    290893207593,
    292729372592,
    294518634315,
    296373212793,
    298180663261,
    300054217422,
    301880416568,
    303773519544,
    305619038346,
    307532274719,
    309397695690,
    311331662043,
    313217579786,
    315172885241,
    317079906989,
    319057173775,
    320985919987,
    322985784023,
    324936888960,
    326960000446,
    328934112791,
    330981136859,
    332978920332,
    335050537671,
    337072671688,
    339169579246,
    341216759573,
    343339671226,
    345412610710,
    347562257973,
    349661687269,
    351838820045,
    353965488340,
    356170875718,
    358325551525,
    360559982572,
    362743454536,
    365007739115,
    367220816883,
    369515786534,
    371759301602,
    374085810447,
    376360617097,
    378719542770,
    381026519018,
    383418763640,
    385758812224,
    388185303443,
    390559352850,
    393021044896,
    395430050443,
    397927925244,
    400372870197,
    402907938538,
    405389835287,
    407963138024,
    410483029312,
    413095638613,
    415654598834,
    418307619521,
    420906756033,
    423601326948,
    426241781507,
    428979076977,
    431662027142,
    434443258494,
    437169919240,
    439996336344,
    442767961620,
    445640854601,
    448458739023,
    451379439956,
    454244920616,
    457214805350,
    460129263608,
    463149753741,
    466114617169,
    469187182013,
    472203926470,
    475330085150,
    478400236926,
    481581560590,
    484706698654,
    487944812816,
    491126571171,
    494423158149,
    497663228338,
    501020029832,
    504320163543,
    507738983352,
    511100995155,
    514583702029,
    518009472319,
    521558002937,
    525049480987,
    528665843131,
    532225050280,
    535911326205,
    539540359306,
    543298709181,
    546999744177,
    550832409868,
    554607705557,
    558517014524,
    562368916573,
    566357286000,
    570288231175,
    574358172362,
    578370692984,
    582524815967,
    586621544648,
    590862563084,
    595046237715,
    599376974095,
    603650443129,
    608073834239,
    612440062333,
    616959165036,
    621421239010,
    626039236430,
    630600371514,
    635320579613,
    639984126141,
    644810000623,
    649579451163,
    654514594819,
    659393591707,
    664441762269,
    669434105615,
    674599224057,
    679708880314,
    684995039649,
    690226150658,
    695637625476,
    700994518050,
    706535774511,
    712022970787,
    717698677294,
    723320905713,
    729135944273,
    734898151326,
    740857629731,
    746764992377,
    752874257243,
    758932196285,
    765196846871,
    771411041232,
    777836944326,
    784213346254,
    790806652081,
    797351503530,
    804118662629,
    810838512796,
    817786294358,
    824688018370,
    831823529692,
    838914348776,
    846245056299,
    853532559344,
    861066311142,
    868558477922,
    876303527891,
    884008754092,
    891973787974,
    899900911997,
    908095075429,
    916253407356,
    924686336108,
    933085688820,
    941767541406,
    950418264338,
    959359756997,
    968272772567,
    977485217407,
    986672060150,
    996167406183,
    1005640265456,
    1015431143027,
    1025202908946,
    1035302678042,
    1045386991410,
    1055809793855,
    1066221100430,
    1076981916637,
    1087735525924,
    1098850236640,
    1109962385949,
    1121447839301,
    1132935763511,
    1144809848072,
    1156691855635,
    1168973580194,
    1181269135986,
    1193978716569,
    1206708532543,
    1219867487634,
    1233053621796,
    1246684876449,
    1260350841499,
    1274478841442,
    1288649723768,
    1303300560646,
    1318003151058,
    1333204699999,
    1348467637430,
    1364249708552,
    1380103638309,
    1396498143484,
    1412975891805,
    1430017028799,
    1447153795601,
    1464878251593,
    1482711823707,
    1501159000430,
    1519729987756,
    1538942251507,
    1558294349088,
    1578317307708,
    1598497587389,
    1619380399096,
    1640439633614,
    1662235350665,
    1684228376117,
    1706994328672,
    1729980448676,
    1753778674576,
    1777822113276,
    1802719839392,
    1827890249790,
    1853960432601,
    1880333468289,
    1907655402347,
    1935313361310,
    1963973365964,
    1993005917988,
    2023098113086,
    2053603123209,
    2085230308856,
    2117314771324,
    2150589426911,
    2184370527934,
    2219415950086,
    2255022280213,
    2291973882123,
    2329546821799,
    2368553621895,
    2408248931241,
    2449475261893,
    2491464909586,
    2535092385522,
    2579566658589,
    2625796452444,
    2672966397589,
    2722021877977,
    2772122138434,
    2824251937603,
    2877544059316,
    2933025656856,
    2989801955550,
    3048945877497,
    3109533980588,
    3172688741793,
    3237456944443,
    3305014886852,
    3374378495796,
    3446782719324,
    3521211599225,
    3598964225601,
    3678991819254,
    3762663895065,
    3848898062004,
    3939141486278,
    4032277592175,
    4129839562988,
    4230676382443,
    4336416995645,
    4445876142459,
    4560789966259,
    4679939793958,
    4805182487749,
    4935267683010,
    5072189079520,
    5214667576016,
    5364853100003,
    5521442485057,
    5686765433290,
    5859501777557,
    6042189884809,
    6233502995111,
    6436223986413,
    6649034609235,
    6875007271257,
    7112853982589,
    7365993954823,
    7633200701658,
    7918314155207,
    8220214246026,
    8543258536098,
    8886498242973,
    9254937754910,
    9647894014972,
    10071193707536,
    10524558427236,
    11014880390905,
    11542493000074,
    12115698859022,
    12735757220283,
    13412882450150,
    14149745297370,
    14959221614206,
    15846162740887,
    16827263217919,
    17910807905009,
    19119161978391,
    20466154844220,
    21982912357914,
    23692511627659,
    25640252796841,
    27865281243750,
    30437121666988,
    33424323364555,
    36940651768832,
    41112151110584,
    46140328397191,
    52273807743382,
    59907570571497,
    69583831077180,
    82189480139796,
    99095023708096,
    122720233722083,
    157427269051045,
    212208511234970,
    307848888025322,
    504177695753460,
    1043286024718610,
    3937546832033056,
)

if __name__ == "__main__":
    main()
