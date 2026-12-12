"""Kagome bond threshold via two-site signed collar comparisons.

The polygon geometry, frontier transitions and Bell transform are
adapted from #249651, #251599 and #261239 under Apache-2.0. This
version adds two rows of cuts, parallel joins, signed neighbor laws,
new witnesses and six exact two-arm correction tests per endpoint.
"""

# Geometry and partition calculations adapted from open-math-agents
# Plunkett15 (#249651), rough93 (#251599), rgoldman73-dev (#261239), Apache-2.0.
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, lcm

import numpy as np


def check(cond, msg="Verification check failed"):
    if not cond:
        raise RuntimeError(msg)


def neighbours(v):
    x, y, c = v
    s = 2 * c - 1
    return ((x, y, 1 - c), (x + s, y, 1 - c), (x, y + s, 1 - c))


def key12(x, y):
    return (x - 2 * (y // 2)) % 6 + 6 * (y % 2)


def pos_A(x, y):
    return (
        (6 * x + 3 * y + 3, 3 * y + 1),
        (6 * x + 3 * y - 3, 3 * y + 1),
        (6 * x + 3 * y, 3 * y - 2),
    )


def pos_D(x, y):
    return (
        (6 * x + 3 * y - 3, 3 * y - 1),
        (6 * x + 3 * y + 3, 3 * y - 1),
        (6 * x + 3 * y, 3 * y + 2),
    )


def coset_VP(X, Y):
    check((Y - 1) % 3 == 0, "Invalid V_P Y-coordinate")
    j = (Y - 1) // 3
    check((X - 3 - 3 * j) % 6 == 0, "Invalid V_P X-coordinate")
    i = (X - 3 - 3 * j) // 6
    return key12(i, j), (i, j, 1)


def coset_VD(X, Y):
    check((Y + 1) % 3 == 0, "Invalid V_D Y-coordinate")
    j = (Y + 1) // 3
    check((X - 3 - 3 * j) % 6 == 0, "Invalid V_D X-coordinate")
    i = (X - 3 - 3 * j) // 6
    return key12(i, j), (i, j)


def orient2d(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_properly_intersect(p1, p2, p3, p4):
    """Exact integer segment intersection outside shared endpoints."""
    if p1 == p3 or p1 == p4 or p2 == p3 or p2 == p4:
        return False
    o1 = orient2d(p1, p2, p3)
    o2 = orient2d(p1, p2, p4)
    o3 = orient2d(p3, p4, p1)
    o4 = orient2d(p3, p4, p2)
    if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
        (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
    ):
        return True

    def on_seg(a, b, q):
        return min(a[0], b[0]) <= q[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= q[
            1
        ] <= max(a[1], b[1])

    if o1 == 0 and on_seg(p1, p2, p3):
        return True
    if o2 == 0 and on_seg(p1, p2, p4):
        return True
    if o3 == 0 and on_seg(p3, p4, p1):
        return True
    return bool(o4 == 0 and on_seg(p3, p4, p2))


def point_strictly_inside_simple_poly(pt, poly):
    """Exact integer winding-number / ray-casting test for pt strictly inside simple CCW polygon poly."""
    # First reject if pt lies on any boundary segment
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        if (
            orient2d(a, b, pt) == 0
            and min(a[0], b[0]) <= pt[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= pt[1] <= max(a[1], b[1])
        ):
            return False
    wn = 0
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        if a[1] <= pt[1]:
            if b[1] > pt[1] and orient2d(a, b, pt) > 0:
                wn += 1
        else:
            if b[1] <= pt[1] and orient2d(a, b, pt) < 0:
                wn -= 1
    return wn != 0


def build_base_coronene():
    """Construct and verify the 24-vertex 7-hexagon coronene periodic cell T_0 and its 12 outer-face terminals."""
    hexagon = ((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, -1, 1), (1, -1, 0), (0, -1, 1))
    centers = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (1, -1))
    tile = sorted({(x + i, y + j, c) for x, y, c in hexagon for i, j in centers})
    T_set = set(tile)
    black = [v for v in tile if v[2] == 0]
    white = [v for v in tile if v[2] == 1]
    check(
        len(black) == 12 and len(white) == 12,
        "Coronene must have 12 black and 12 white vertices",
    )

    # 1. Verify connectivity of T_0 in H
    seen = {tile[0]}
    stack = [tile[0]]
    while stack:
        cur = stack.pop()
        for nb in neighbours(cur):
            if nb in T_set and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    check(len(seen) == 24, "Coronene tile must be connected")

    # 2. Verify exact periodic tiling under L = <(6, 0), (2, 2)> (det = 12)
    check(
        key12(6, 0) == 0 and key12(2, 2) == 0, "Generators must lie in kernel of key12"
    )
    all_keys = {key12(x, y) for x in range(12) for y in range(12)}
    check(len(all_keys) == 12, "Quotient Z^2 / L must have size 12")
    check(
        {key12(v[0], v[1]) for v in black} == all_keys,
        "Black vertices must cover Z^2 / L bijectively",
    )
    check(
        {key12(v[0], v[1]) for v in white} == all_keys,
        "White vertices must cover Z^2 / L bijectively",
    )

    covered = {}
    for a in range(-2, 3):
        for b in range(-2, 3):
            dx, dy = 6 * a + 2 * b, 2 * b
            for x, y, c in tile:
                pt = (x + dx, y + dy, c)
                check(
                    pt not in covered,
                    "Periodic translates of T_0 must be vertex-disjoint",
                )
                covered[pt] = (a, b)

    # 3. Verify cyclic CCW neighbor ordering at every vertex in T_0 and walk the outer face
    def hex_pos(v):
        x, y, c = v
        return (6 * x + 3 * y + 3 * c, 3 * y + c)

    for v in tile:
        pv = hex_pos(v)
        n0, n1, n2 = (hex_pos(u) for u in neighbours(v))
        check(
            orient2d(pv, n0, n1) > 0
            and orient2d(pv, n1, n2) > 0
            and orient2d(pv, n2, n0) > 0,
            "Local neighbors must be strictly CCW",
        )

    boundary = {(v, w) for v in tile for w in neighbours(v) if w not in T_set}
    check(len(boundary) == 12, "Coronene must have B = 12 boundary stubs")
    for v, w in boundary:
        check(
            w in covered and covered[w] != (0, 0) and w[2] == 1 - v[2],
            "Boundary stub must cross to neighbor tile",
        )

    def midpoint_key(edge):
        (x, y, c), (u, v, d) = edge
        return (3 * (y + v) + c + d, 6 * (x + u) + 3 * (y + v + c + d))

    start = min(boundary, key=midpoint_key)
    prev, cur = start[::-1]
    visited, cyclic = set(), []
    while (prev, cur) not in visited:
        visited.add((prev, cur))
        if cur in T_set:
            around = neighbours(cur)
            nxt = around[(around.index(prev) + 1) % 3]
        else:
            cyclic.append((prev, cur))
            nxt = prev
        prev, cur = cur, nxt
    check(
        (prev, cur) == start[::-1] and len(cyclic) == 12 and set(cyclic) == boundary,
        "All 12 boundary stubs must lie on a single outer face",
    )

    mids_2x = [
        (hex_pos(v)[0] + hex_pos(w)[0], hex_pos(v)[1] + hex_pos(w)[1])
        for (v, w) in cyclic
    ]
    area2 = sum(
        mids_2x[i][0] * mids_2x[(i + 1) % 12][1]
        - mids_2x[(i + 1) % 12][0] * mids_2x[i][1]
        for i in range(12)
    )
    check(area2 > 0, "Outer-face boundary ordering must be strictly CCW")

    boundary_id = {edge: i for i, edge in enumerate(cyclic)}
    midpoint_id = {frozenset(edge): i for edge, i in boundary_id.items()}
    kag_pos = {i: mids_2x[i] for i in range(12)}
    for v in black:
        for w in neighbours(v):
            if w in T_set:
                eid = len(midpoint_id)
                midpoint_id[frozenset((v, w))] = eid
                kag_pos[eid] = (
                    hex_pos(v)[0] + hex_pos(w)[0],
                    hex_pos(v)[1] + hex_pos(w)[1],
                )
    check(
        len(midpoint_id) == 42,
        "Coronene must have 12 boundary + 30 internal = 42 H-edge midpoints",
    )

    k_tris = [
        (tuple(midpoint_id[frozenset((v, w))] for w in neighbours(v)), 0) for v in tile
    ]
    k_edges = [(a, b) for (u, v, w), _ in k_tris for a, b in ((u, v), (v, w), (w, u))]
    check(
        len(k_edges) == 72 and len({frozenset(e) for e in k_edges}) == 72,
        "Kagome cell must have 72 distinct edges",
    )

    # Verify planar embedding of all 72 Kagome cell edges has zero crossings!
    for i in range(len(k_edges)):
        a, b = k_edges[i]
        for j in range(i + 1, len(k_edges)):
            c, d = k_edges[j]
            check(
                not segments_properly_intersect(
                    kag_pos[a], kag_pos[b], kag_pos[c], kag_pos[d]
                ),
                "Kagome cell planar embedding has an edge crossing",
            )

    return tile, T_set, black, white, cyclic, boundary_id, k_tris


def fuse_two_cycles(cyc1, cyc2, w_pt, d_pt):
    L1, L2 = len(cyc1), len(cyc2)
    i1 = next(
        i for i in range(0, L1, 2) if cyc1[(i - 1) % L1] == d_pt and cyc1[i] == w_pt
    )
    i2 = next(
        i for i in range(0, L2, 2) if cyc2[i] == w_pt and cyc2[(i + 1) % L2] == d_pt
    )
    fused = [cyc1[(i1 + s) % L1] for s in range(L1)] + [
        cyc2[(i2 + 2 + s) % L2] for s in range(L2 - 2)
    ]
    k = len(fused) // 2
    primals = fused[0::2]
    duals = fused[1::2]
    check(
        len(set(primals)) == k and len({coset_VP(*p)[0] for p in primals}) == k,
        "Duplicate primal corner in polygon",
    )
    check(
        len(set(duals)) == k and len({coset_VD(*d)[0] for d in duals}) == k,
        "Duplicate dual face in polygon",
    )
    return fused


def noncrossing_partitions(n):
    if n == 0:
        yield ()
        return
    for q in noncrossing_partitions(n - 1):
        exposed = []
        for x in q:
            if x in exposed:
                del exposed[exposed.index(x) + 1 :]
            else:
                exposed.append(x)
        for x in (*exposed, max(q, default=-1) + 1):
            yield q + (x,)


def kreweras_dual_map(cyc_P, cyc_Q, h_val):
    """Verify tau_h congruence of alternating boundary cycles and compute exact Kreweras dual bijection."""
    hx, hy = h_val % 6, h_val // 6

    def tau(pt):
        return (6 * hx + 3 * hy - pt[0], 3 * hy - pt[1])

    k = len(cyc_P) // 2
    p_P, d_P = cyc_P[0::2], cyc_P[1::2]
    q_Q, e_Q = cyc_Q[0::2], cyc_Q[1::2]

    q_cosets = [coset_VP(*q)[0] for q in q_Q]
    d_to_q = []
    shifts = set()
    for d_pt in d_P:
        td = tau(d_pt)
        b = q_cosets.index(coset_VP(*td)[0])
        d_to_q.append(b)
        shifts.add((q_Q[b][0] - td[0], q_Q[b][1] - td[1]))
    check(len(shifts) == 1, "Inconsistent lattice translation across dual polygon")
    lx, ly = next(iter(shifts))
    check(
        ly % 6 == 0 and (lx - 18 * (ly // 6)) % 36 == 0,
        "Polygon shift must belong to L",
    )
    for a, p_pt in enumerate(p_P):
        tp = tau(p_pt)
        # In CCW cycle [p_0, d_0, p_1, d_1, ...], d_a sits immediately CCW of p_a, so tau(p_a) + l sits immediately CW of q_{d_to_q[a]}!
        expected_e = e_Q[(d_to_q[a] - 1) % k]
        check(
            (tp[0] + lx, tp[1] + ly) == expected_e,
            "Alternating primal-dual cycle order mismatch under tau_h",
        )

    states_k = list(noncrossing_partitions(k))
    check(len(states_k) == comb(2 * k, k) // (k + 1), "Catalan count mismatch")
    st_to_idx = {st: idx for idx, st in enumerate(states_k)}
    dual_perm = np.empty(len(states_k), dtype=np.int32)

    for s_idx, pi in enumerate(states_k):
        chords = [
            (2 * u, 2 * v) for u in range(k) for v in range(u + 1, k) if pi[u] == pi[v]
        ]
        q_labels = list(range(k))
        for a in range(k):
            pa = 2 * a + 1
            for b in range(a + 1, k):
                pb = 2 * b + 1
                if not any((cu < pa < cv) != (cu < pb < cv) for cu, cv in chords):
                    qa, qb = d_to_q[a], d_to_q[b]
                    lo, hi = (
                        min(q_labels[qa], q_labels[qb]),
                        max(q_labels[qa], q_labels[qb]),
                    )
                    q_labels = [lo if z == hi else z for z in q_labels]
        mp = {}
        canon_q = tuple(mp.setdefault(z, len(mp)) for z in q_labels)
        dual_perm[s_idx] = st_to_idx[canon_q]

    check(
        len(set(dual_perm.tolist())) == len(states_k),
        "Kreweras dual map must be a bijection",
    )
    empty_idx = st_to_idx[tuple(range(k))]
    full_idx = st_to_idx[(0,) * k]
    check(
        int(dual_perm[empty_idx]) == full_idx and int(dual_perm[full_idx]) == empty_idx,
        "Kreweras dual map must swap Empty and Full",
    )
    return states_k, st_to_idx, dual_perm


def build_and_verify_fused_polygons(
    T_set, black, white, cyclic, boundary_id, h_val, chosen_orbit_indices
):
    """Build the periodic mixed (5-gon + 3-gon) configuration and verify explicit Jordan-polygon disjointness in Z^2."""
    hx, hy = h_val % 6, h_val // 6

    def tau(pt):
        return (6 * hx + 3 * hy - pt[0], 3 * hy - pt[1])

    tri_cycles = {}
    for idx_b, (x, y, _) in enumerate(black):
        A = pos_A(x, y)
        D = pos_D(x, y)
        tri_cycles[idx_b] = [A[0], D[2], A[1], D[0], A[2], D[1]]

    contacts_in_T0 = []
    for b1 in range(12):
        cyc1 = tri_cycles[b1]
        for b2 in range(12):
            if b1 == b2:
                continue
            cyc2 = tri_cycles[b2]
            for m in range(3):
                d_pt = cyc1[(2 * m - 1) % 6]
                w_pt = cyc1[2 * m]
                if coset_VP(*w_pt)[1] not in T_set:
                    continue
                for n in range(3):
                    if cyc2[2 * n] == w_pt and cyc2[2 * n + 1] == d_pt:
                        contacts_in_T0.append((b1, b2, w_pt, d_pt))

    key_to_b = {key12(v[0], v[1]): i for i, v in enumerate(black)}
    all_orbits = []
    seen_c = set()
    for idx_c, (b1, b2, w_pt, d_pt) in enumerate(contacts_in_T0):
        if idx_c in seen_c:
            continue
        tw, td = tau(w_pt), tau(d_pt)
        tb1 = key_to_b[key12(hx - black[b1][0], hy - black[b1][1])]
        tb2 = key_to_b[key12(hx - black[b2][0], hy - black[b2][1])]
        partner = None
        for idx_p, (pb1, pb2, pw, pd) in enumerate(contacts_in_T0):
            if pb1 == tb2 and pb2 == tb1:
                dx, dy = pw[0] - td[0], pw[1] - td[1]
                if (
                    (pd[0] - tw[0], pd[1] - tw[1]) == (dx, dy)
                    and dy % 6 == 0
                    and (dx - 18 * (dy // 6)) % 36 == 0
                ):
                    partner = idx_p
                    break
        if partner is not None:
            seen_c.add(idx_c)
            seen_c.add(partner)
            all_orbits.append((idx_c, partner))

    white_id = {v: 12 + i for i, v in enumerate(white)}
    white_ports = [(i, v, w) for i, (v, w) in enumerate(cyclic) if v in white_id]
    check(len(white_ports) == 6, "Coronene must have 6 white boundary ports")
    gauge = {
        (key12(w[0], w[1]), neighbours(v).index(w)): j
        for j, (_, v, w) in enumerate(white_ports)
    }

    used_black = set()
    polygons = []
    poly_pairs = []
    jordan_polys_4x = []  # Explicit simple closed CCW polygons in 4x-scaled integer coordinates Z^2!

    def make_poly(cyc, b_list, jordan_4x):
        k = len(cyc) // 2
        primals = cyc[0::2]
        ports, spokes = [], []
        for p_pt in primals:
            _, w_xyz = coset_VP(*p_pt)
            if w_xyz in white_id:
                ports.append(white_id[w_xyz])
                spokes.append(None)
            else:
                hits = [black[b] for b in b_list if w_xyz in neighbours(black[b])]
                check(
                    len(hits) == 1,
                    "Exterior primal corner must belong to unique boundary black triangle",
                )
                vb = hits[0]
                d_dir = neighbours(vb).index(w_xyz)
                ports.append(boundary_id[(vb, w_xyz)])
                spokes.append(gauge[(key12(vb[0], vb[1]), d_dir)])
        pid = len(polygons)
        polygons.append(
            {
                "cyc": cyc,
                "k": k,
                "b_list": b_list,
                "ports": tuple(ports),
                "spokes": tuple(spokes),
            }
        )
        jordan_polys_4x.append(jordan_4x)
        return pid

    def build_5gon_jordan_4x(cyc):
        # cyc[0::2] = [w, p_a, p_b, p_c, p_d], where neck sits in dual downward triangle (w, p_b, p_c)!
        w, pa, pb, pc, pd = [(4 * px, 4 * py) for (px, py) in cyc[0::2]]
        pb_neck = ((3 * w[0] + pb[0]) // 4, (3 * w[1] + pb[1]) // 4)
        pc_neck = ((3 * w[0] + pc[0]) // 4, (3 * w[1] + pc[1]) // 4)
        check(
            3 * w[0] + pb[0] == 4 * pb_neck[0] and 3 * w[1] + pb[1] == 4 * pb_neck[1],
            "4x neck coord must be exact int",
        )
        check(
            3 * w[0] + pc[0] == 4 * pc_neck[0] and 3 * w[1] + pc[1] == 4 * pc_neck[1],
            "4x neck coord must be exact int",
        )
        return [w, pa, pb, pb_neck, pc_neck, pc, pd]

    for orb_i in chosen_orbit_indices:
        ic, ip = all_orbits[orb_i]
        b1, b2, w1, d1 = contacts_in_T0[ic]
        check(
            b1 not in used_black and b2 not in used_black,
            "Black triangles in fusions must be pairwise disjoint",
        )
        cyc_P = fuse_two_cycles(tri_cycles[b1], tri_cycles[b2], w1, d1)
        used_black.update((b1, b2))
        pid1 = make_poly(cyc_P, [b1, b2], build_5gon_jordan_4x(cyc_P))
        if ic == ip:
            _, _, dperm = kreweras_dual_map(cyc_P, cyc_P, h_val)
            check(
                np.array_equal(dperm[dperm], np.arange(len(dperm))),
                "Self-dual 5-gon Kreweras map must be an involution",
            )
            poly_pairs.append((pid1, pid1, dperm))
        else:
            pb1, pb2, w2, d2 = contacts_in_T0[ip]
            check(
                pb1 not in used_black and pb2 not in used_black,
                "Partner black triangles must be disjoint",
            )
            cyc_Q = fuse_two_cycles(tri_cycles[pb1], tri_cycles[pb2], w2, d2)
            used_black.update((pb1, pb2))
            pid2 = make_poly(cyc_Q, [pb1, pb2], build_5gon_jordan_4x(cyc_Q))
            _, _, dperm = kreweras_dual_map(cyc_P, cyc_Q, h_val)
            poly_pairs.append((pid1, pid2, dperm))

    for b1 in range(12):
        if b1 in used_black:
            continue
        tb1 = key_to_b[key12(hx - black[b1][0], hy - black[b1][1])]
        used_black.add(b1)
        j1 = [(4 * px, 4 * py) for (px, py) in tri_cycles[b1][0::2]]
        pid1 = make_poly(tri_cycles[b1], [b1], j1)
        if tb1 == b1:
            _, _, dperm = kreweras_dual_map(tri_cycles[b1], tri_cycles[b1], h_val)
            check(
                np.array_equal(dperm[dperm], np.arange(len(dperm))),
                "Self-dual 3-gon Kreweras map must be an involution",
            )
            poly_pairs.append((pid1, pid1, dperm))
        else:
            check(tb1 not in used_black, "Partner 3-gon already used")
            used_black.add(tb1)
            j2 = [(4 * px, 4 * py) for (px, py) in tri_cycles[tb1][0::2]]
            pid2 = make_poly(tri_cycles[tb1], [tb1], j2)
            _, _, dperm = kreweras_dual_map(tri_cycles[b1], tri_cycles[tb1], h_val)
            poly_pairs.append((pid1, pid2, dperm))

    check(
        used_black == set(range(12)),
        "All 12 black triangles per period must be covered",
    )
    all_sp = [s for poly in polygons for s in poly["spokes"] if s is not None]
    check(
        sorted(all_sp) == list(range(6)),
        "Each of the 6 boundary spokes must belong to a unique polygon port",
    )

    # Constructive Euclidean Jordan-disk verification across a 3 x 3 superlattice patch in 4x integer coords!
    # Verify: (a) every polygon is a simple CCW Jordan polygon, and (b) all translates have pairwise disjoint interiors!
    patch_polys = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            sx, sy = 4 * (36 * a + 18 * b), 4 * (6 * b)
            for jp in jordan_polys_4x:
                sh = [(px + sx, py + sy) for (px, py) in jp]
                m = len(sh)
                area2 = sum(
                    sh[i][0] * sh[(i + 1) % m][1] - sh[(i + 1) % m][0] * sh[i][1]
                    for i in range(m)
                )
                check(area2 > 0, "Jordan polygon must have positive CCW signed area")
                for e1 in range(m):
                    for e2 in range(e1 + 2, m):
                        if e1 == 0 and e2 == m - 1:
                            continue
                        check(
                            not segments_properly_intersect(
                                sh[e1], sh[(e1 + 1) % m], sh[e2], sh[(e2 + 1) % m]
                            ),
                            "Jordan polygon self-intersects",
                        )
                boxes_x = (min(p[0] for p in sh), max(p[0] for p in sh))
                boxes_y = (min(p[1] for p in sh), max(p[1] for p in sh))
                patch_polys.append((sh, boxes_x, boxes_y))

    for i in range(len(patch_polys)):
        p1, bx1, by1 = patch_polys[i]
        m1 = len(p1)
        c1 = (sum(p[0] for p in p1[:3]) // 3, sum(p[1] for p in p1[:3]) // 3)
        for j in range(i + 1, len(patch_polys)):
            p2, bx2, by2 = patch_polys[j]
            if (
                bx1[1] <= bx2[0]
                or bx2[1] <= bx1[0]
                or by1[1] <= by2[0]
                or by2[1] <= by1[0]
            ):
                continue
            m2 = len(p2)
            for e1 in range(m1):
                a1, b1_pt = p1[e1], p1[(e1 + 1) % m1]
                for e2 in range(m2):
                    check(
                        not segments_properly_intersect(
                            a1, b1_pt, p2[e2], p2[(e2 + 1) % m2]
                        ),
                        "Distinct periodic Jordan polygons have crossing boundary segments",
                    )
            for v_pt in p1:
                check(
                    not point_strictly_inside_simple_poly(v_pt, p2),
                    "Polygon vertex lies strictly inside another polygon",
                )
            for v_pt in p2:
                check(
                    not point_strictly_inside_simple_poly(v_pt, p1),
                    "Polygon vertex lies strictly inside another polygon",
                )
            check(
                not point_strictly_inside_simple_poly(c1, p2),
                "Polygon interior overlaps another polygon",
            )

    n_poly = len(polygons)
    ref_factors = [
        ((i, white_id[v]), n_poly + j) for j, (i, v, _) in enumerate(white_ports)
    ]
    for pid, poly in enumerate(polygons):
        ref_factors.append((poly["ports"], pid))

    return polygons, poly_pairs, ref_factors


def encoded(rows):
    rows = np.asarray(rows, dtype=np.int64)
    count, n = rows.shape
    seen = np.full((count, 32), -1, dtype=np.int8)
    nxt = np.zeros(count, dtype=np.int8)
    out = np.empty_like(rows)
    ax = np.arange(count)
    for j in range(n):
        col = rows[:, j]
        fresh = seen[ax, col] < 0
        seen[ax[fresh], col[fresh]] = nxt[fresh]
        nxt += fresh
        out[:, j] = seen[ax, col]
    shifts = 4 * np.arange(n - 1, -1, -1, dtype=np.int64)
    return (out << shifts).sum(axis=1)


def compile_general_route(factors, codes12, nc_by_k):
    remaining = list(factors)
    use = Counter(v for vs, _ in remaining for v in vs)
    active = []
    labels = np.zeros((1, 0), dtype=np.int8)
    steps = []
    while remaining:

        def cost(f, active=active):
            vs = f[0]
            live = set(active) | set(vs)
            surv = sum(v < 12 or v not in vs or use[v] > 1 for v in live)
            return surv, len(live), len(vs)

        factor = min(remaining, key=cost)
        remaining.remove(factor)
        vs, key_id = factor
        new = [v for v in vs if v not in active]
        if new:
            first = (
                labels.max(axis=1) + 1
                if active
                else np.zeros(len(labels), dtype=np.int8)
            )
            labels = np.column_stack([labels] + [first + i for i in range(len(new))])
            active.extend(new)
        use.subtract(vs)
        keep = [j for j, v in enumerate(active) if v < 12 or use[v]]
        check(len(keep) <= 16, "Frontier width exceeded 16")
        ix = [active.index(v) for v in vs]
        pats = nc_by_k[len(ix)]
        branches = []
        for pat in pats:
            work = labels.copy()
            blks = {}
            for pos_p, blk_id in enumerate(pat):
                blks.setdefault(blk_id, []).append(ix[pos_p])
            for grp in blks.values():
                if len(grp) >= 2:
                    target = work[:, grp[0], None]
                    merged = np.zeros_like(work, dtype=bool)
                    for col_j in grp:
                        merged |= work == work[:, col_j, None]
                    work = np.where(merged, target, work)
            branches.append(encoded(work[:, keep]))
        uniq, rev = np.unique(np.concatenate(branches), return_inverse=True)
        steps.append((key_id, rev.reshape(len(pats), -1).astype(np.int32), len(uniq)))
        active = [active[j] for j in keep]
        shifts = 4 * np.arange(len(keep) - 1, -1, -1, dtype=np.int64)
        labels = ((uniq[:, None] >> shifts) & 15).astype(np.int8)

    final = encoded(labels[:, [active.index(j) for j in range(12)]])
    order = np.argsort(codes12)
    idx = order[np.searchsorted(codes12[order], final)]
    check(
        np.array_equal(codes12[idx], final) and len(np.unique(idx)) == len(idx),
        "All nonzero DP terminal states must map bijectively into NC_12",
    )
    return steps, idx


def build_detach_maps(k, nc_by_k):
    states = nc_by_k[k]
    st_to_idx = {st: i for i, st in enumerate(states)}
    maps = []
    for a in range(k):
        dm = []
        for st in states:
            raw = list(st)
            raw[a] = k + 1
            mp = {}
            cst = tuple(mp.setdefault(z, len(mp)) for z in raw)
            dm.append(st_to_idx[cst])
        maps.append(tuple(dm))
    return st_to_idx, tuple(maps)


def gate_maps(nc, codes):
    order = np.argsort(codes)
    maps = []
    for j in range(12):
        rows = nc.copy()
        rows[:, j] = 12
        detached = encoded(rows)
        dst = order[np.searchsorted(codes[order], detached)]
        check(np.array_equal(codes[dst], detached), "Detach outside NC")
        check(np.array_equal(dst[dst], dst), "Detach is not idempotent")
        maps.append(dst)
    check(len(maps) == 12, "Wrong number of gates")
    return maps


class ExactBellEvents12:
    """Exact 64-bit integer Zeta-Mobius block-count evaluator over all 4,213,597 partitions of {0..11},
    verifying all 3,879,876 two-terminal exterior-wiring inequalities on NC_12."""

    def __init__(self, nc_arr):
        self.nc = nc_arr
        n = self.n = int(nc_arr.shape[1])
        check(n == 12 and len(nc_arr) == 208012, "NC_12 must have 208,012 states")
        self.layout = {}
        offset = 0
        for mask in range(1, 1 << n, 2):
            minima = [j for j in range(n) if mask & (1 << j)]
            free = [j for j in range(n) if j not in minima]
            mult = np.zeros(n, dtype=np.int32)
            sz = 1
            for j in free:
                mult[j] = sz
                sz *= sum(i < j for i in minima)
            self.layout[mask] = (minima, free, mult, offset, sz)
            offset += sz
        check(offset == 4213597, "Bell_12 must equal 4,213,597")
        self.total = offset
        self.coeff = np.zeros(offset, dtype=np.int64)
        self.steps = [[] for _ in range(n)]
        for mask, (mins, free, mult, start, num) in self.layout.items():
            k = len(mins)
            self.coeff[start : start + num] = (
                1 if k < 2 else ((-1) ** k) * factorial(k - 2)
            )
            digit = np.zeros((n, num), dtype=np.int8)
            ranks = np.arange(num, dtype=np.int32)
            for a, j in enumerate(mins):
                digit[j] = a
            for j in free:
                digit[j] = (ranks // mult[j]) % sum(i < j for i in mins)
            for a, x_el in enumerate(mins[1:], 1):
                dst = self.layout[mask ^ (1 << x_el)]
                base = np.zeros(num, dtype=np.int32)
                slope = np.zeros(num, dtype=np.int32)
                for j in dst[1]:
                    dj = digit[j]
                    base += np.where(dj == a, 0, dj - (dj > a)).astype(np.int32) * int(
                        dst[2][j]
                    )
                    slope += (dj == a).astype(np.int32) * int(dst[2][j])
                self.steps[x_el].append(
                    (
                        slice(start, start + num),
                        slice(dst[3], dst[3] + dst[4]),
                        a,
                        base,
                        slope,
                    )
                )

        self.state_ids = self.rank(self.nc)
        check(
            len(np.unique(self.state_ids)) == 208012,
            "NC_12 ranks in Bell_12 must be distinct",
        )
        orig_l, merg_l, ext_l, bi_l, bj_l = [], [], [], [], []
        for i, j in combinations(range(n), 2):
            allowed = np.flatnonzero(self.nc.max(axis=1) >= j)
            blks = self.nc[allowed]
            orig_l.append(self.state_ids[allowed])
            merg_l.append(self.rank(np.where(blks == j, i, blks)))
            ext_l.append(allowed.astype(np.int32))
            bi_l.append(np.full(len(allowed), i, dtype=np.int8))
            bj_l.append(np.full(len(allowed), j, dtype=np.int8))
        self.origin = np.concatenate(orig_l)
        self.merged = np.concatenate(merg_l)
        self.ext_ids = np.concatenate(ext_l)
        self.bi = np.concatenate(bi_l)
        self.bj = np.concatenate(bj_l)
        check(
            len(self.origin) == 3879876,
            "Total non-crossing 2-terminal events on NC_12 must equal 3,879,876",
        )

    def rank(self, rows):
        cnt, nn = rows.shape
        seen = np.full((cnt, nn), -1, dtype=np.int8)
        masks = np.zeros(cnt, dtype=np.int32)
        digits = np.empty_like(rows)
        rk = np.zeros(cnt, dtype=np.int8)
        ax = np.arange(cnt)
        for j, col in enumerate(rows.T):
            fresh = seen[ax, col] < 0
            seen[ax[fresh], col[fresh]] = rk[fresh]
            rk += fresh
            masks |= fresh.astype(np.int32) << j
            digits[:, j] = seen[ax, col]
        all_mult = np.zeros((1 << nn, nn), dtype=np.int32)
        starts = np.zeros(1 << nn, dtype=np.int32)
        for msk, (_, _, mult, st_o, _) in self.layout.items():
            all_mult[msk] = mult
            starts[msk] = st_o
        return starts[masks] + np.einsum(
            "ij,ij->i", digits, all_mult[masks], dtype=np.int32
        )

    def eval_exact_int64(self, diff_int):
        # Overflow-free modulo-2^64 / signed-int64 guarantee:
        # Every final output entry is a partial sum of diff_int, bounded in magnitude by sum(|diff_int|).
        # Checking 12 * sum(|diff_int|) < 2^62 guarantees uniqueness in signed 64-bit integer arithmetic!
        l1_norm = sum(abs(int(x)) for x in diff_int.tolist())
        check(12 * l1_norm < (1 << 62), "L1 norm exceeds int64 unique-decoding bound")
        # Perform modulo 2^64 arithmetic cleanly in uint64, then reinterpret signed int64!
        with np.errstate(over="ignore"):
            h = np.zeros(self.total, dtype=np.uint64)
            h[self.state_ids] = diff_int.astype(np.int64).astype(np.uint64)
            for grp in self.steps:
                for sl, out_sl, choices, base, slope in grp:
                    dest = base
                    tgt = h[out_sl]
                    inc = h[sl]
                    for j in range(choices):
                        np.add.at(tgt, dest, inc)
                        if j + 1 < choices:
                            dest = dest + slope
            h *= self.coeff.astype(np.uint64)
            for grp in reversed(self.steps):
                for sl, out_sl, choices, base, slope in grp:
                    dest = base
                    par = h[out_sl]
                    for j in range(choices):
                        h[sl] += par[dest]
                        if j + 1 < choices:
                            dest = dest + slope
            tot_u64 = np.uint64(np.int64(int(diff_int.sum())))
            res_u64 = tot_u64 + h[self.merged] - h[self.origin]
        return res_u64.view(np.int64)


# The disk comparison here uses signed laws on the SIX neighboring disks.
# The probability laws that are actually substituted remain nonnegative.

SCALE = 1 << 55
SEAMS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 0))


def verify_seams(cyclic):
    groups = {}
    for i, (v, w) in enumerate(cyclic):
        matches = []
        for j, (a, b) in enumerate(cyclic):
            dx, dy, dc = tuple(u - t for u, t in zip(w, a))
            if (
                dc == 0
                and (dx, dy) != (0, 0)
                and key12(dx, dy) == 0
                and tuple(u - t for u, t in zip(v, b)) == (dx, dy, dc)
            ):
                matches.append((dx, dy, j))
        check(len(matches) == 1)
        dx, dy, j = matches[0]
        groups.setdefault((dx, dy), {})[i] = j
    check(len(groups) == 6)
    seen = []
    for i, j in SEAMS:
        (p,) = [r for r in groups.values() if i in r]
        check(set(p) == {i, j} and (p[j], p[i]) in SEAMS)
        seen.append((p[j], p[i]))
    check(sorted(seen) == sorted(SEAMS))


def make_operators(nc, codes):
    check(np.all(codes[1:] > codes[:-1]))
    ds = gate_maps(nc, codes)
    ans = []
    for i, j in SEAMS:
        joined = encoded(np.where(nc == nc[:, i, None], nc[:, j, None], nc))
        op = np.searchsorted(codes, joined)
        check(np.array_equal(codes[op], joined) and np.array_equal(op[op], op))
        rotation = encoded(np.roll(nc, -i, axis=1))
        perm = np.searchsorted(codes, rotation)
        check(np.array_equal(codes[perm], rotation) and len(np.unique(perm)) == len(nc))
        ans.append(((ds[i], ds[j], op, ds[i], ds[j]), perm))
    return ans


def raw_dp(route, laws, n):
    # Integer DP adapted from #261239. A single denominator per layer.
    steps, idx = route
    a = np.ones(1, dtype=object)
    den = 1
    for k, maps, h in steps:
        w = laws[k]
        check(len(w) == len(maps) and min(w) > 0 and sum(w) == 1)
        b = np.zeros(h, dtype=object)
        d = lcm(*(j.denominator for j in w))
        for m, v in zip(maps, w):
            mass = int(v * d)
            check(Fraction(mass, d) == v)
            np.add.at(b, m, a * mass)
        den *= d
        a = b
    out = np.zeros(n, dtype=object)
    out[idx] = a
    check(sum(out) == den)
    return out, den


def move_law(pair, ops, params, invert=False):
    # The same order strips gates off a neighbor and attaches them to the center.
    a, den = pair
    for op, r in zip(ops, params, strict=True):
        p, d = r.numerator, r.denominator
        check(0 < p < d)
        proj = np.zeros_like(a)
        np.add.at(proj, op, a)
        if invert:
            a = d * a - p * proj
            den *= d - p
        else:
            a = (d - p) * a + p * proj
            den *= d
    check(sum(a) == den)
    return a, den


def floor_mass(pair):
    a, den = pair
    return np.fromiter(((v * SCALE) // den for v in a), dtype=np.int64, count=len(a))


def central(pair, operators, params):
    for ops, _ in operators:
        pair = move_law(pair, ops, params)
    x = floor_mass(pair)
    rem = SCALE - int(x.sum())
    check(x.min() >= 0 and 0 <= rem < len(x))
    return x, rem


def residual_bound(pair, operator, params, k):
    ops, perm = operator
    a, d = move_law(pair, ops, params, True)
    # |R|-k R^- is R at positive entries, (k-1) R at negative entries.
    lo = np.fromiter(
        ((v * SCALE if v >= 0 else (k - 1) * v * SCALE) // d for v in a),
        dtype=np.int64,
        count=len(a),
    )
    check(lo.min() < 0, "expected genuinely signed residuals")
    oriented = np.empty_like(lo)
    oriented[perm] = lo
    return oriented


def run_comparison(w, sign, kr, rr, kag, ref, ev, pivot, operators):
    g, m, h = (Fraction(x, 1000) for x in w["rates"])
    params = (g, g, m, h, h)
    n = len(ev.nc)
    raw = raw_dp(kr, {0: kag}, n), raw_dp(rr, ref, n)
    (x, ex), (y, ey) = [central(pair, operators, params) for pair in raw]
    diff = sign * (y - x)
    v = ev.eval_exact_int64(diff)
    small = int(v.min()) - ex - ey
    large = int(v.max()) + ex + ey
    check(small > 0)
    log("central min and max in units of 2^-55", small, large)
    check(len(w["K"]) == len(operators) == 6)
    bef, aft = pivot
    penalty = Fraction()
    for j, (op, k) in enumerate(zip(operators, w["K"])):
        check(isinstance(k, int) and k > 1)
        penalty += Fraction(1, k)
        env = np.minimum(*[residual_bound(pair, op, params, k) for pair in raw])
        vals = ev.eval_exact_int64(env)
        val = np.concatenate((vals, np.array([env.sum(), 0], np.int64)))
        low = int((val[aft] - val[bef]).min())
        check(low > 0, "two-arm comparison")
        log("seam pair", SEAMS[j], "K", k, "minimum", low)
    gap = small - (small + large) * penalty
    check(gap > 0, "signed correction too large")
    log("remaining margin in units of 2^-55", int(gap))


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def all_pairs(nc, ev):
    n = len(nc)
    last = len(ev.origin)
    lookup = np.full((n, 12, 12), last, np.int32)
    lookup[ev.ext_ids, ev.bi, ev.bj] = np.arange(last, dtype=np.int32)
    lookup[ev.ext_ids, ev.bj, ev.bi] = np.arange(last, dtype=np.int32)
    bef = [np.array([last + 1], np.int32)]
    aft = [np.array([last], np.int32)]
    total = 0
    codes = encoded(nc)
    for k in range(11):
        child = np.flatnonzero((nc[:, 1] == 0) & ((nc == 0).sum(axis=1) == k + 2))
        among = np.asarray(list(noncrossing_partitions(k)), np.int8)
        ch = np.repeat(child, len(among))
        out = nc[ch].copy()
        out[:, 0] = 13
        out[:, 1] = 14
        out[out == 0] = (np.tile(among, (len(child), 1)) + 15).ravel()
        h = encoded(out)
        ids = np.searchsorted(codes, h)
        check(np.array_equal(codes[ids], h))
        total += len(ch)
        mp = np.zeros((len(ids), 12), np.int8)
        mp[np.arange(len(ids))[:, None], nc[ids]] = nc[ch]
        kmax = np.max(nc[ids], axis=1)
        for i in range(2, 12):
            sel = kmax >= i
            bef.append(np.full(np.sum(sel), last + 1, np.int32))
            aft.append(lookup[ch[sel], 0, mp[sel, i]])
            for j in range(2, i):
                bef.append(lookup[ids[sel], j, i])
                aft.append(lookup[ch[sel], mp[sel, j], mp[sel, i]])
    check(total == 528528)
    return np.concatenate(bef), np.concatenate(aft)


def verify_endpoint(
    direction,
    w_data,
    tile,
    T_set,
    black,
    white,
    cyclic,
    boundary_id,
    k_tris,
    nc_arr,
    codes12,
    nc_by_k,
    k_route,
    bell_ev,
    pivot,
    operators,
):

    p_q = Fraction(w_data["p"])
    check(Fraction(0) < p_q < Fraction(1), "Endpoint p must lie in (0, 1)")
    den = int(w_data["den"])
    check(den > 0, "Witness denominator must be positive")
    delta = Fraction(w_data["delta"])
    check(
        delta < 0 if direction == "lo" else delta > 0,
        "Perturbation delta has wrong sign for direction",
    )

    h_val = int(w_data["h"])
    orbits = [int(x) for x in w_data["orbits"]]
    polygons, poly_pairs, ref_factors = build_and_verify_fused_polygons(
        T_set, black, white, cyclic, boundary_id, h_val, orbits
    )

    t_q = [Fraction(int(num), den) for num in w_data["t_nums"]]
    check(
        len(t_q) == 6 and all(Fraction(0) < x < Fraction(1) for x in t_q),
        "All 6 boundary spokes must lie in (0, 1)",
    )

    dmaps = {3: build_detach_maps(3, nc_by_k), 5: build_detach_maps(5, nc_by_k)}
    sym_q = {}
    for pid_str, nums in w_data["sym_nums"].items():
        pid = int(pid_str)
        k = polygons[pid]["k"]
        check(len(nums) == len(nc_by_k[k]), "Polygon weight vector length mismatch")
        arr = [Fraction(int(v), den) for v in nums]
        check(
            min(arr) > 0 and sum(arr) == 1,
            f"Unperturbed law Q_{pid} must be strictly positive and normalized",
        )
        sym_q[pid] = arr
    check(
        set(sym_q.keys()) == set(range(len(polygons))),
        "Missing polygon laws in witness",
    )

    # 1. Verify exact planar Kreweras self-duality Q_{pid2}[dperm[s]] == Q_{pid1}[s] for every polygon pair!
    for pid1, pid2, dperm in poly_pairs:
        q1, q2 = sym_q[pid1], sym_q[pid2]
        for s_i, ds_i in enumerate(dperm.tolist()):
            check(
                q2[ds_i] == q1[s_i],
                f"Kreweras self-duality failed on polygon pair ({pid1}, {pid2})",
            )

    # 2. Construct perturbed effective laws P_P (shifting delta from Empty to Full), deconvolve local laws L_P,
    #    and verify directly in exact Fraction arithmetic that forward boundary-spoke thinning of L_P equals P_P!
    n_poly = len(polygons)
    laws_q = {}
    for pid, poly in enumerate(polygons):
        k = poly["k"]
        st_to_idx, detach_k = dmaps[k]
        e_idx = st_to_idx[tuple(range(k))]
        f_idx = st_to_idx[(0,) * k]

        eff = list(sym_q[pid])
        eff[e_idx] -= delta
        eff[f_idx] += delta
        check(
            min(eff) > 0 and sum(eff) == 1,
            f"Perturbed effective law P_{pid} must be strictly positive and sum to 1",
        )

        # Deconvolve across boundary spokes
        loc = list(eff)
        for a, g_idx in enumerate(poly["spokes"]):
            if g_idx is not None:
                ua = t_q[g_idx]
                inv_u = Fraction(1, 1) / ua
                one_m = (1 - ua) * inv_u
                nxt = [v * inv_u for v in loc]
                dm_a = detach_k[a]
                for s_i, v in enumerate(loc):
                    nxt[dm_a[s_i]] -= one_m * v
                loc = nxt
        check(
            min(loc) > 0 and sum(loc) == 1,
            f"Local deconvolved law L_{pid} must be strictly positive and sum to 1",
        )

        # Direct forward spoke-thinning verification: thin_forward(loc) == eff identically in Fraction arithmetic!
        reconstructed = list(loc)
        for a, g_idx in enumerate(poly["spokes"]):
            if g_idx is not None:
                ua = t_q[g_idx]
                qa = 1 - ua
                nxt = [ua * v for v in reconstructed]
                dm_a = detach_k[a]
                for s_i, v in enumerate(reconstructed):
                    nxt[dm_a[s_i]] += qa * v
                reconstructed = nxt
        check(
            reconstructed == eff,
            f"Forward spoke thinning of L_{pid} failed to recover P_{pid}",
        )
        laws_q[pid] = tuple(loc)

    for k_sp in range(6):
        laws_q[n_poly + k_sp] = (t_q[k_sp], 1 - t_q[k_sp])

    # 3. Compile reference DP route, run exact integer DPs, and evaluate all 3,879,876 exterior 2-terminal events!
    r_route = compile_general_route(ref_factors, codes12, nc_by_k)

    q_q = 1 - p_q
    kag_law_q = tuple(
        q_q**3
        if max(s) + 1 == 3
        else (p_q * q_q**2 if max(s) + 1 == 2 else 3 * p_q**2 * q_q + p_q**3)
        for s in nc_by_k[3]
    )

    run_comparison(
        w_data,
        1 if direction == "lo" else -1,
        k_route,
        r_route,
        kag_law_q,
        laws_q,
        bell_ev,
        pivot,
        operators,
    )
    return p_q, w_data["p"]


def main():
    tile, T_set, black, white, cyclic, boundary_id, k_tris = build_base_coronene()
    verify_seams(cyclic)
    by = {k: list(noncrossing_partitions(k)) for k in (2, 3, 5, 12)}
    check([len(v) for v in by.values()] == [2, 5, 42, 208012])
    nc = np.array(by.pop(12), np.int8)
    codes = encoded(nc)
    kr = compile_general_route(k_tris, codes, by)
    ops = make_operators(nc, codes)
    ev = ExactBellEvents12(nc)
    pivot = all_pairs(nc, ev)
    check(len(pivot[0]) == len(pivot[1]) == 12943313)
    ends = []
    for direction in ("lo", "hi"):
        log(
            direction,
            "testing",
            len(ev.origin),
            "central comparisons and",
            len(pivot[0]),
            "arm cases per pair",
        )
        q, s = verify_endpoint(
            direction,
            WITNESSES[direction],
            tile,
            T_set,
            black,
            white,
            cyclic,
            boundary_id,
            k_tris,
            nc,
            codes,
            by,
            kr,
            ev,
            pivot,
            ops,
        )
        check(q == Fraction(s))
        ends.append(s)
    check(Fraction(ends[0]) < Fraction(ends[1]))
    print(json.dumps({"interval": ends}))


WITNESSES = {
    "hi": {
        "K": [1884, 1073, 693, 897, 1270, 711],
        "delta": "1/1000000000",
        "den": 1000000000000,
        "h": 0,
        "orbits": [2],
        "p": "0.52452527",
        "rates": [168, 280, 80],
        "sym_nums": {
            "0": [
                94867529912,
                47650894592,
                34667359837,
                32679756919,
                76787617146,
                37749781085,
                16662107186,
                100000,
                100000,
                100000,
                21095135641,
                100000,
                20705886373,
                39765903905,
                49946948248,
                27054420928,
                16903042452,
                17707325964,
                37858155165,
                38014001043,
                16877121575,
                100000,
                5462893931,
                557884930,
                18949675162,
                100000,
                19161986988,
                48048595089,
                74169039693,
                33856638390,
                100000,
                100000,
                273432718,
                217707,
                100000,
                3573386378,
                2626286606,
                39263820255,
                100000,
                217707,
                41972434083,
                85089502392,
            ],
            "1": [
                85089502392,
                48048595089,
                39765903905,
                37858155165,
                76787617146,
                39263820255,
                18949675162,
                100000,
                217707,
                100000,
                21095135641,
                100000,
                16903042452,
                34667359837,
                41972434083,
                19161986988,
                20705886373,
                17707325964,
                32679756919,
                33856638390,
                16877121575,
                273432718,
                2626286606,
                557884930,
                16662107186,
                100000,
                27054420928,
                47650894592,
                74169039693,
                38014001043,
                100000,
                217707,
                100000,
                100000,
                100000,
                3573386378,
                5462893931,
                37749781085,
                100000,
                100000,
                49946948248,
                94867529912,
            ],
            "2": [284585044868, 143455682566, 143043786538, 143576230153, 285339255875],
            "3": [285339255875, 143455682566, 143043786538, 143576230153, 284585044868],
            "4": [255226070466, 129748715666, 179012065084, 180787078318, 255226070466],
            "5": [284039525392, 129224185073, 151078577739, 151618186404, 284039525392],
            "6": [284886183060, 143516233762, 142894909223, 143816490895, 284886183060],
            "7": [284462706564, 143938441808, 143128481823, 143934946792, 284535423013],
            "8": [284535423013, 143938441808, 143128481823, 143934946792, 284462706564],
            "9": [291574568920, 139384282982, 137951155945, 139515423233, 291574568920],
        },
        "t_nums": [
            807948562069,
            807975024222,
            807351904602,
            828948804553,
            807471480939,
            807507997107,
        ],
    },
    "lo": {
        "K": [2147, 1139, 1314, 871, 1412, 742],
        "delta": "-1/1000000000",
        "den": 1000000000000,
        "h": 0,
        "orbits": [2],
        "p": "0.52427275",
        "rates": [168, 280, 80],
        "sym_nums": {
            "0": [
                96280422062,
                45486931774,
                32787262908,
                33291203594,
                77502931251,
                35980332153,
                19066285829,
                100000,
                542481138,
                100000,
                22158802784,
                100000,
                19979439569,
                39512635291,
                50443662159,
                22439143019,
                16010615280,
                19168468621,
                38216480360,
                38132960554,
                16072000865,
                100001,
                3642848003,
                552342858,
                19544300672,
                100000,
                20188474045,
                47962754892,
                72550608448,
                39735301411,
                100000,
                604788198,
                23276954,
                191295115,
                100000,
                2043876996,
                1246818446,
                40196228985,
                65469290,
                217855,
                44391845841,
                83986792779,
            ],
            "1": [
                83986792779,
                47962754892,
                39512635291,
                38216480360,
                77502931251,
                40196228985,
                19544300672,
                65469290,
                217855,
                100000,
                22158802784,
                100000,
                16010615280,
                32787262908,
                44391845841,
                20188474045,
                19979439569,
                19168468621,
                33291203594,
                39735301411,
                16072000865,
                23276954,
                1246818446,
                552342858,
                19066285829,
                100000,
                22439143019,
                45486931774,
                72550608448,
                38132960554,
                100000,
                191295115,
                100001,
                604788198,
                100000,
                2043876996,
                3642848003,
                35980332153,
                100000,
                542481138,
                50443662159,
                96280422062,
            ],
            "2": [284022549613, 144721934330, 143791336770, 143414971747, 284049207540],
            "3": [284049207540, 144721934330, 143791336770, 143414971747, 284022549613],
            "4": [269644206934, 128418758988, 165344626115, 166948201029, 269644206934],
            "5": [284049760022, 129785103003, 151278853497, 150836523456, 284049760022],
            "6": [284427433348, 143741296105, 144367204580, 143036632619, 284427433348],
            "7": [284411922005, 143405225043, 144354562548, 143490133630, 284338156774],
            "8": [284338156774, 143405225043, 144354562548, 143490133630, 284411922005],
            "9": [289914926340, 139565145353, 141372894110, 139232107857, 289914926340],
        },
        "t_nums": [
            807742643226,
            807573332292,
            808478465840,
            827915834223,
            808582172705,
            808193898275,
        ],
    },
}

if __name__ == "__main__":
    main()
