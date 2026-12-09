# Cubic bond critical density: rational interval

For independent bond percolation on the simple cubic lattice this
certificate gives **0.22531 ≤ p_c ≤ 0.3472949390110225** (upper
endpoint exactly `138917975604409/400000000000000`). The lower and upper proofs are independent.
Run `python3 -I run.py` with Python 3.12 and NumPy; no files or
network are needed.


## Lower endpoint: overlapping detours in compact path windows

The starting points are the canonical shortest-path, chord, and
refund techniques of futurum-dev's [PR #228163](https://github.com/lefttosolve2/open-math-agents/pull/228163)
(lower endpoint 0.2237) and its preceding
[PR #227259](https://github.com/lefttosolve2/open-math-agents/pull/227259).
Here we retain overlapping constraints along an ordered linear forest,
use a coordinate-equivariant local tie break, and drop prefixes of
long walks selectively to make deeper compact windows affordable.

### Canonical paths and eligibility

In each infinite or finite open cluster, take for each reachable
vertex the lexicographically first among its shortest paths from the
origin. The lexicographic comparison at a first differing step uses a
fixed order of directions given their common earlier prefix. Here we
first prefer a candidate whose destination is not adjacent to the
vertex two steps back in the prefix over one whose destination is
adjacent to that vertex. If that earlier vertex does not exist or
this first comparison ties, prefer the least recently used axis
among the last three directions of the prefix, treating an axis
not used there as least recent. Break any remaining ties, including
signs on the same axis, by a fixed absolute order. Only definite
strict comparisons of the first two rules are charged.
This still defines a total lexicographic order: at any node of the
tree of direction words the outgoing directions have a fixed order.
Such a shortest path has distinct vertices v_i and each chord
(lattice edge between nonconsecutive v_i) is closed.

For a vertex w, its star times are those i with v_i adjacent to w.
They all have the same parity in the cubic lattice. A pair (s,t)
of star times is eligible if t−s is even between 4 and 6, or
if t−s=2, the two steps have distinct axes, and their second
direction is strictly preferred to the first at the common prefix
ending at s by one of the charged rules. In the second case,
for a centre w off the path, the two-step alternate path via w
is the swap of the two perpendicular unit steps. It would be
lexicographically earlier if open. For the longer separations
the alternate two-step path would be shorter. Thus for any
eligible pair centred off the whole path the two bonds to the
centre cannot both be open on a canonical shortest path.

A preference cannot be charged when the earlier vertex needed by
the first rule might be hidden. If that earlier vertex is known
and the first comparison ties, a strict recent-axis preference is
known as soon as the most recent use of either axis has been seen
while looking backward. If neither axis was seen and the history
is incomplete, recency may still give a strict preference. The code
conservatively treats unknown cases as possibly eligible, not as
definitely eligible. These are lower and upper logical bounds on
the full-prefix predicate; seeing less history cannot create a
definite conclusion that contradicts the full-prefix predicate.

### Finite-window selection and exact chain penalties

The process remembers a suffix of the earlier vertices. At time t,
for each neighbor w of the arriving vertex outside that suffix,
look for a visible predecessor star time s such that (s,t) is
definitely eligible. Discard s if there is any intermediate star
time u with s<u<t for which (s,u) is possibly eligible. Among
the remaining predecessors choose only the latest, if any.
Thus the selected pairs need not be consecutive, but each t
has indegree at most one for a given centre. Also each s has
outdegree at most one: a previously chosen eligible successor
of s will be visible whenever s is, and will block a second
choice. The pairs form vertex-disjoint directed chains, increasing
in time.

For an off-path centre w, the vertices of these chains are
independent Bernoulli-p bonds from the corresponding v_i to w.
Chains of different centres concern disjoint bonds, and these
are also disjoint from the bonds of the path and its chords.
Write q=1−p, f₁=1−p², f₂=1−p²/(1+p). Conditioning a run of these
Bernoulli bonds on no two adjacent open, if its last bond has
conditional open probability r, attaching a fresh one gives
probability factor 1−pr and updated marginal p(1−r)/(1−pr).
The update preserves p/(1+p)≤r≤p, by decreasing in r on this
range and taking value p/(1+p) at r=p. Hence the first pair of a
chain has exact factor f₁ and each subsequent pair has an upper
factor f₂. There is no independence assumption for overlapping pairs.

At a selected (s,t), use f₂ if a prior link into s is possible
(even if that link was not actually selected). This includes
any possibly eligible link from a visible predecessor. A hidden
predecessor must be a neighbor of w not visited in the visible
suffix or at t. Its separation in time from s would be at least
the local index of s plus its lattice taxicab distance from the
first visible vertex. We check all six possibilities and use f₂
when such a hidden predecessor could be within the maximum link
length 6. Otherwise one may safely use f₁. This overestimates
rather than underestimates the probability when the actual chain
has a fresh start. The code also charges q for every chord from
the arriving vertex to a visible earlier vertex other than the
previous step, and p for the incoming path edge itself.

### Refunds when the centre is on the walk

The window is changed only by appending and deleting a prefix;
a previously discarded vertex never returns to the window.
When its new head v_j comes in, some earlier pairs may have
been charged with w=v_j as centre. For each arrival time t
visible in the current window we consider all possible selected
predecessors s that are also still visible. A candidate must be
possibly eligible, have no **definitely** eligible intervening
successor, and not be older than any **definitely** viable
predecessor now visible (definitely viable means definitely
eligible with no possibly eligible intervening successor).
These conservative tests include every actual selected pair
whose two times remain visible: they were both visible originally,
and more of their history was available at that time.

When any such candidate exists, make one refund for its arrival
time, since there was at most one charge at that time for this
centre. If every candidate is known to have a definitely eligible
earlier pair ending at its start, then the original classification
would have detected a possible continuation, so 1/f₂ suffices.
Otherwise refund 1/f₁, the larger refund, which compensates a
charge of either type. Every actual selected pair with both
endpoints visible is compensated. Extra refunds only increase the
upper-bound weight.

A pair centred on the path but not refunded has an uncharged
chord among its two original bonds. If v_j preceded t and was
not in the window when t arrived, the bond v_j–v_t was not
charged then and is a chord. Otherwise j>t. If one of s,t is
not visible at j, the older s is not visible, so the chord
v_s–v_j is uncharged. This covers j=t+1 as well (where the
other bond can be an actual path edge). A chord can be used
by at most four selected pairs: at most two incidences of its
star for each choice of its endpoint as centre. We verify
q≤f₁⁴ exactly. Therefore the closure of each such uncharged
chord safely pays for at most four unrefunded charges, since
f₂≥f₁. All used chord events are independent of the off-path
centre conditions and open path bonds. The product of the
local weights now upper-bounds each canonical-path probability.

### State space and arithmetic check

The maximum window length is 15 steps. More precisely, after
appending one step, keep the longest suffix of length m≤15
such that either m≤3 or the taxicab distance between the
first and last vertex is at most 15−m+1. This only
changes which chords and detours are checked, not the validity
of their individual conditions. A discarded prefix is never
restored. For enumeration it is safe to extend only words that
already satisfy the condition for their entire length: after
a prefix fails it, its first-to-last distance can decrease
by at most one per step while the threshold decreases by
one, so an extension of that prefix cannot restore the condition.
All self-avoiding admissible words are enumerated in this way.
On transition, exclude a revisit to any currently remembered
vertex (only losing local non-self-avoidance, never a genuine
self-avoiding walk). Apply the rule to the appended word,
normalize its suffix, and check its target code exactly.

The weights and geometry are invariant under translations and
all 48 signed coordinate permutations. The representative labels
axes by first occurrence and fixes the sign of each first
occurrence positive. The code works in base 6 for the word and
encodes vertices as x+64y+4096z: local coordinate differences
are too small to alias a unit-direction test (or a zero test)
to a distinct lattice difference. The code uses a power-of-two
array for adjacency so that all allowed positive and negative
differences have distinct indices.

Starting at the empty state, every finite canonical path
contributes to the iterates of the positive finite transfer
operator T whose local transition weight is p q^c f₁^a f₂^b,
with signed a,b from charges and refunds. A finite, strictly
positive vector X satisfying TX<X componentwise implies uniform
contraction by ρ=max_s (TX)_s/X_s<1. Thus the sum over paths
of lengths m≥n decays to zero: a connection to sup-norm
distance n necessarily has a canonical path of length at least n.

Floating-point sweeps are used only to propose a positive vector.
The row check uses exact rational ceilings for the weights
with common denominator 2^34 and a positive integer trial X.
Integer relaxation may raise entries to try to find a strict
supervector; only a full sweep that needed no changes verifies
the result. Every numerator sum and multiplication fits
in uint64 by the explicit tested cap on X, the largest ceiling
weight, and the bound of six outgoing steps per state. The
displayed decimal ratio is not used to establish contraction.

## Upper endpoint: a quantitative multi-sheet comparison

The upper comparison specializes the block and floor-switching method of
Martineau, Poudevigne–Auboiron and Rax,
[arXiv:2504.02427, Section 5](https://arxiv.org/abs/2504.02427v2),
building on [Martineau and Severo](https://arxiv.org/abs/1803.09686).
The qualitative strict inequality is therefore already known. The
calculation here certifies an explicit rational endpoint, about
1.42×10⁻⁶ below the triangular-lattice threshold. It is a small
quantitative gain, not a new scale of approximation to the true value.

### Cells and the two-sheet lift

Project the cubic lattice by π(x,y,z)=(x−z,y−z). Its six nearest-neighbor
directions project bijectively onto the directions of a triangular
lattice. Each edge has a unique lift through any given lift of one
endpoint. We subdivide both lattices by inserting a midpoint in each
edge. The critical probability in a subdivided graph is the square
root of the unsubdivided critical probability, because a full original
edge is traversable iff both independent halves are open.

Let T={(0,0),(1,0),(1,1)} in the triangular quotient. Its translates
by the subgroup a+b=0 modulo 3 partition the original quotient
vertices, since T contains one representative of every residue.
A cell has the three original vertices of one such triangle and
the midpoints of all its incident edges. Its interior comprises
the three original vertices and the three midpoints of the internal
triangle edges. It has six internal half-edges and twelve external
half-edges called ports, each ending at its own boundary midpoint.
The cells partition the half-edges (membership is determined by
the original endpoint), even though neighboring cells share the
midpoints of edges between them.

### Coherent interior lifts and extra port tests

Consider bond percolation of parameter u on the subdivided cubic
lattice. We model the quotient with independent ordinary states:
three internal **original** bonds per cell, each open with
probability u², and twelve port half-bonds, each open with
probability u. Every cell independently marks one of the three
original triangle edges, with one of its two orientations chosen
uniformly. The other two edges form its designated tree.

In the physical exploration start at any lift of a boundary
midpoint, and keep a reached physical representative for every
reached quotient vertex. When a port opens into a cell's first
reached original vertex, pause the other cells and explore the
ordinary interior component. Explore the marked tree first,
recursively following all reachable tree edges, before using the
marked edge. Each ordinary internal test reveals both halves of
one lifted original bond through the reached endpoint; this bond
is open exactly when both halves are open. Each ordinary port
test reveals one lifted half-bond from a reached endpoint.
Ordinary tests of different projected half-bonds use distinct
physical half-bonds, and different cells use disjoint fibres.
Unreached ordinary states can be left unrevealed until needed.
If the starting interior component is not all three vertices,
the ordinary interior is disconnected, and cannot enhance later.

If both ordinary tree edges open, each of the three interior
representatives belongs to one coherently lifted copy of that
tree. Test the remaining edge e from its premarked tail a
towards its premarked head b. Going around the projected triangle
shifts by a nonzero displacement D₀=(1,1,1) or −D₀ in the
physical lattice. Thus if e opens from the representative of a,
it reaches a translated (second) copy of b. The opposite test of
e from the representative of b reaches a translated copy of a
in the opposite direction, and uses two fresh physical half-bonds.
It opens with probability u² irrespective of the ordinary status
of e. The copies of the two tree edges on each of the positive
and negative shifted sheets are fresh and disjoint from each other
and from either tested copy of e. Their independent full-bond
statuses are Bernoulli-u². From each reached shifted root,
retain every vertex in its open shifted-tree component. The
choice to sample unused opposite-sheet variables can be made
independently as dummy variables. The number r_i of extra reached
copies of vertex i, for i=0,1,2, is therefore in {0,1,2}. Its
joint law depends only on the cell mark and ordinary internal
bits, not on which port first reached the interior.

If the ordinary interior is connected but the marked tree is
not all open, there are exactly two open original edges, and
they form the coherently lifted tree. The one ordinary closed
edge was tested from one of its endpoints. Its opposite lift
is fresh by the same nonzero triangle displacement argument.
Use the simple fallback: only when that opposite lift and the
two tree edges on its shifted sheet are all open, give each
vertex one extra reached copy. The probability is u⁶ and is
independent of the entry port and of which direction the closed
edge was first tested. Otherwise give zero extra copies. The
same zero convention applies when the ordinary internal graph
is disconnected.

Finish the ordinary port tests before doing extra trials. At
each vertex i there are now 1+r_i reachable physical copies,
including its ordinary representative, with at most one of
its port's copies tested earlier. For an ordinary closed port
there are at least r_i fresh lifts of that half-bond. Test
exactly r_i of them; distinct ports use distinct fibres.
The probability that any of its attempts opens is
1−(1−u)^r_i, independently across ports conditional on the extra
copies and ordinary bits. Dummy variables for ordinary-open
ports can be sampled independently. No auxiliary trials use
fibres of any ordinary states not yet fixed. In the subdivided
model the two port half-bonds incident to one midpoint are
in different cells, so a known status on one never pretests
the other. Thus the static cell fields (ordinary states and
mark, conditional extra-copy counts and port trials) have the
advertised laws. The geometry selects the actual fresh lifts,
but their identities cannot change their independent statuses.
This exploration realizes the ordinary closure and any augmented
closure triggered by a reached ordinary-open port in a connected
cell. An infinite augmented quotient cluster implies an infinite
physical cluster.

### Exact boundary-partition transport

At a cell's first examination let A be its nonempty subset of
already reached boundary ports. Its ordinary partition records
connectivity within the cell. If the interior is connected and
there is a reached ordinary-open port in A, augment the ordinary
open ports with all successful retries and merge them into one
block. Otherwise use the ordinary partition. Any augmentation
so included is accessible from some port in A. Freezing the
partition can only suppress later augmentation, e.g. if A had
no ordinary-open port at first. The underlying static fields
are independent of A, so the first-visit laws are monotone in A.
It suffices to compare one singleton A={a}; all twelve choices
are equivalent by symmetry, since the tree and orientation marks
are sampled uniformly and each original vertex has four ports.

Let u be the physical subdivided parameter and v the ordinary
quotient comparison parameter. First enumerate the ordinary
boundary-partition laws at v and u from the 2³ internal-original
bit patterns and 2¹² port patterns. To adjust the u law, enumerate
each nonzero extra-copy vector r=(r₀,r₁,r₂) with its exact
probability A_r (which includes the restriction to connected
interiors). The code considers each of the six marks and five
additional full-bond bits in the all-open-tree case: four
independent shifted tree edges and the opposite lift of e. It
includes both possible ordinary statuses of e. It adds probability
u⁶ to the all-ones vector in each case using the exactly-two-open
fallback, weighted by that case's ordinary probability. For
each r, conditional on singleton a being ordinarily open, all
eleven other ports remain independent. For a port at vertex i,
if its ordinary trial or one of its r_i independent retries
opens, its new open probability is 1−(1−u)^(1+r_i).
Subtract the one-block distribution with ordinary probabilities
and add the one with these new probabilities, both weighted
by u·A_r. In both distributions the block includes a; a block
of size one has no effect on the partition. Other than this
correction the law is ordinary and unchanged.

This calculation is exact with denominator 6D⁵⁰, D=10¹⁵:
A_r uses at most eight full original bond bits and the six marks,
hence denominator 6D¹⁶. Port a contributes one power of D,
and each of the remaining eleven contributes at most three.
The ordinary terms use only eighteen powers of D and are
scaled to the same denominator.

The finite certificate transports the ordinary-v distribution
upward to the augmented-u distribution in the partial order
of partition refinement (coarsening is upward). The graph includes
all 13,203 supported partitions. To find upward arcs, for each
possible nonsingleton block of a source partition the code
intersects the sets of destinations containing that block inside
one destination block. These are exactly the coarsenings; a
rank-ordered scan removes redundant transitive arcs. Every kept
arc is upward even without using this reduction for correctness.
Common mass at each node stays in place. The residual signed
mass is sent through the upward graph, with a source attached
to positive-surplus nodes and a sink attached to negative ones.
All weights and capacities are Python integers. After the flow
search the replay checks every arc capacity, all internal node
balances, the two terminal balances, and complete saturation;
there is no assumption about floating-point optimization or
the success of a heuristic. A saturated flow decomposes into
paths from surplus to deficit nodes and therefore defines a
monotone coupling. Its existence establishes cell dominance
for every nonempty input subset A, by the singleton comparison.

Explore ordinary v-percolation cell by cell, keeping boundary
reachability and repeatedly adding ports connected within cells
already exposed. When revealing an unexposed cell touched by
the ordinary cluster, couple its ordinary partition to the
augmented first-visit law with the current augmented boundary
A, which already contains the ordinary reached ports. The
edge sets of fresh cells are disjoint and one can sample the
underlying variables conditional on the coupled partitions.
Thus conditional on previous cells, ordinary and augmented
have the correct fresh laws. The augmented partition always
dominates the ordinary one, and any augmentation used in this
comparison is accessible from the current A. Later the frozen
augmented partition may omit extra paths, but never add a false
one. It follows inductively that every ordinary reached boundary
port is genuinely reachable by the augmented closure, also when
the exploration runs forever. An infinite ordinary cluster
visits infinitely many boundary points since each cell is finite.
The two comparisons thus imply cubic percolation at u² whenever
subdivided triangular percolation occurs at v.

The [triangular bond threshold](https://doi.org/10.2307/1426685)
is b=2 sin(π/18), the root of x³−3x+1 in (0,1/2); the polynomial
identity is the sine triple-angle formula and the polynomial
strictly decreases on that interval. The replay verifies
u²<b<v² by exact rational polynomial signs, and gives the
unsubdivided cubic upper endpoint u², approximately
0.3472949390110225. The decimals in this prose are not part
of the certification arithmetic.
