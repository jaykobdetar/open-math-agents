# A signed two-port comparison for kagome bond percolation

The checked interval is
\[
  0.52427275 \ \le\ p_c^{\rm bond}(\mathcal K)\ \le\ 0.52452527 .
\]
Its width is 0.00025252, about 32.4% smaller than the 0.00037359 in
[#261239](https://github.com/lefttosolve2/open-math-agents/pull/261239).

The method keeps the 12 terminals but treats the **two contacts with
each neighbor together**. A random join between these contacts can
smooth a difficult exterior wiring. Extracting such a join from the
actual neighbor generally produces negative weights on some partitions.
We keep those signs and bound their effect *relative to the weight of
configurations in which the center can matter*. A second family of
finite tests gives the required bound. All physical cell distributions
are positive probability laws on their factors.

The seven-hexagon geometry, polygon family, frontier recursion and Bell
transform use work of [Plunkett15, #249651](https://github.com/lefttosolve2/open-math-agents/pull/249651),
[rough93, #251599](https://github.com/lefttosolve2/open-math-agents/pull/251599)
and [rgoldman73-dev, #261239](https://github.com/lefttosolve2/open-math-agents/pull/261239)
under Apache-2.0. The last submission introduced independent
neighbor gates. This version introduces the signed comparison, its
relative error tests and new rational polygon and spoke parameters.
I selected the latter by linearizing the cell laws and repeatedly
adding violated exterior tests. No optimizer is used in the certificate.

## 1. Two probability models on the same disks

### Kagome disks

Use honeycomb vertices \((x,y,c)\), with black \(c=0\) adjacent to
whites \((x,y,1),(x-1,y,1),(x,y-1,1)\). Kagome is the line graph. The
midpoints of the three edges at each vertex form a triangle, and the
triangles partition the kagome bonds. At bond probability p the
triangle gives all three singletons with probability \((1-p)^3\),
each specified pair alone with \(p(1-p)^2\), and full connectivity with
\(3p^2(1-p)+p^3\).

The disk contains all vertices of a hexagon and its six edge-neighbor
hexagons, 24 vertices in total. The 12 black vertices and separately
the 12 white ones represent every class modulo the periods
\((6,0),(2,2)\) once. The residue used in the code is
\((x-2\lfloor y/2\rfloor\bmod 6)+6(y\bmod 2)\). The translates
therefore partition honeycomb vertices. There are 30 internal edges
and 12 edges leaving the disk. The latter give its cyclically numbered
terminals, identified by pairs across seams. The check walks the
external face in the integer embedding
\((6x+3y+3c,3y+c)\). A disk thus contains 72 independent kagome bonds.

The six neighbors each see **two consecutive terminals**. In local
numbering the six pairs are
\((1,2),(3,4),(5,6),(7,8),(9,10),(11,0)\).
The reversed incident stubs give terminal indices
\((5,8,7,10,9,0,11,2,1,4,3,6)\) across the seams. The code checks this
pair geometry by matching translated, reversed stubs. In particular
the six pair types on the neighboring sides occur once each.

### Reference disks

Use the periodic polygon construction from the cited submissions. The
primal vertices of the hyperlattice are the whites. The three whites
around each black vertex are the corners of a shaded triangle. The
other triangles are unshaded, with dual sites at
\((6x+3y+3,3y-1)\). The map \(z\mapsto -z\) in the embedding interchanges
primal and dual sites. A shaded triangle of index \((x,y)\) goes to
the dual triangle of index \((-x,-y)\), with the alternating cycle of
corners and faces shifted by an odd step.

At two paired contacts per period, fuse the two shaded triangles
incident across the sector of a specified unshaded face at a common
corner \(w\). If the triangles are \((w,a,b),(w,c,d)\) in order,
bridge the sector by the triangle
\((w,w+(b-w)/4,w+(c-w)/4)\). This is a disk with five marked corners
\((w,a,b,c,d)\), retaining the common corner. The bridge removes a
single incidence of \(w\) with the unshaded face. These removed
incidences are paired by the half-turn. No shaded triangle is used
twice. The bridges lie within the indicated sectors and the quarter
corners at different vertices in a face are disjoint. The code
constructs the orbit (index 2 with shift 0), checks the polygon
boundaries in integer coordinates on a periodic patch, and verifies
the cyclic correspondence of primal corners and dual faces, including
the common translation for each image cycle. There are two five-corner
and eight three-corner disks in the resulting period. Connectivity of
the underlying hypergraph persists since the fusions retain the
vertices of both triangles.

This describes an isomorphism of the periodic map to its dual. Indeed
the alternating incidence cycles are those of the triangular construction
with precisely the paired incidences deleted and the incident shaded
sectors combined. The map of these cycles extends over the subdivided
faces by mapping edges in order and coning each face from its center.
Use period translates of these extensions, so the lattice map on
periods is negation. The metric shape of a bridge is immaterial.

For each polygon P let \(Q_P\) be the strictly positive distribution
on its noncrossing partitions given by the witness. The dual partition
on the intervening arcs connects two arcs exactly if no primal chord
separates them. The code checks that this permutation takes \(Q_P\)
to its paired distribution. The product model is self-dual.
Move \(\delta\) from the singleton partition to the full partition,
with \(\delta=-10^{-9}\) at the lower endpoint and \(+10^{-9}\) at the
upper. All probabilities remain positive and every nontrivial increasing
event at every polygon changes by precisely \(\delta\). Thus
[Theorem 2.1 of Bollobás and Riordan, *Percolation on self-dual polygon configurations*](https://arxiv.org/abs/1001.4674)
gives exponential decay at the lower endpoint and percolation at the
upper for these reference laws.

To represent them by 12-terminal disks, put independent Bernoulli
spokes on the six leaving stubs based at white vertices. A spoke of
probability \(t\) connects the seam terminal to its white hub. Each
spoke belongs to exactly one polygon corner in a neighboring disk. For
the ports requiring a spoke, undo its independent thinning on the
perturbed polygon law as in the next section. Here the resulting law
must be positive. The program checks positivity, normalization and
exact recovery after forward thinning. Each spoke and each local
polygon is sampled independently. After gluing, it follows that the
original perturbed polygon laws on the hubs are realized independently.
A component touching no hub is confined to a polygon and its spokes,
so percolation agrees. The seam is at the stub between the split
pieces. This gives the same planar disk layout for both models.

## 2. Extracting the joint collars

Write \(D_i\) for detaching i into a singleton while retaining all
other connections and \(J_{ij}\) for joining the blocks of i and j.
They act by push-forward on signed measures. The joins used here
are between consecutive ports and preserve planarity. Each operator
\(P\) is idempotent. Consequently the random operation
\(T=(1-r)I+rP\) has inverse
\[
  T^{-1}=(I-rP)/(1-r).
\]
We use the following operations in order, starting at the central disk
and going outwards at each of the six pairs.

1. Independently cut the two lines with probability \(168/1000\) each.
2. Join the two lines with probability \(280/1000\).
3. Independently cut the two lines with probability \(80/1000\) each.

This thin strip of planar edges is called the collar. Viewed from the
neighbor the order is reversed. To extract it from the neighbor law,
apply the inverses in the displayed order. This gives a **signed**
residual law \(R_j\) on its twelve terminals. Reattaching the strip
in the reverse order restores the exact original neighbor law, as an
identity of measures on connectivity partitions. The two cut operators
at one stage commute. A given neighbor is subjected to this operation
at just its one pair facing the center.

For the comparison at a single center, expand the product over its six
neighbors in these signed laws with independent positive collars.
Move the collars into the central disk. The other ten contacts of each
neighbor stay in place. This is a finite multilinear identity even
when some of the coefficients are negative. It is used separately for
each replacement. No assumption of a simultaneous global construction
of the residuals is needed.

## 3. Central comparison and the cost of signs

Fix a planar finite connection problem with two marks outside the
central and neighboring disks. In the surrounding network, condition
on everything except the center and these six neighbors. Let the
source and destination be kagome then reference at the lower endpoint,
and reference then kagome at the upper. Given the six residual
partitions, the exterior induces a noncrossing wiring q on the central
disk (including collars). Let E be the event that filling the disk
connects the marks, but leaving it empty does not. This depends only
on the exterior. Off E the change is zero. On E the marks reach
distinct blocks a and b of q. For a central partition \(\sigma\), put
\[
 F_{q,a,b}(\sigma)={\bf1}\{a,b\text{ connected in }q\vee\sigma\},
\]
where the join is ordinary equivalence closure. The verifier bounds
the destination minus source expectation between \(s>0\) and \(L\)
for every one of the 3,879,876 marked q tests.

Suppose for every pair j the following holds, with the other five
residuals fixed arbitrarily, and with either neighbor law,
\[
 K_j\sum_\sigma R_j^-(\sigma){\bf1}_E
 \ \le\ \sum_\sigma |R_j(\sigma)|{\bf1}_E,\qquad
 R^-=\max(0,-R).
\]
In the product absolute measure let W be the mass of E. The mass on
E where the product has negative sign is at most
\(W\sum_j 1/K_j\) by the union bound and the inequalities just stated.
Thus the connection probability increases by at least
\[
 W\left[s-(s+L)\sum_{j=1}^6 1/K_j\right].
\]
The program checks a strictly positive bracket. This also handles
exteriors with \(W=0\).

### The relative tests

Rotate the chosen residual disk to put its two contacts to the
central disk at 0 and 1. When the center is empty they are separate
singletons in the exterior wiring \(q_0\) of this residual disk.
The other ten ports have an arbitrary noncrossing partition.
Filling the center gives \(q_1\) by merging 0, 1 and some of the
other blocks into a single block. The resulting partition is
noncrossing. All remaining blocks are unchanged.

* If both marks already meet the residual disk before filling, and
  are in different exterior blocks, the indicator of E is their
  connectivity test with \(q_1\) minus their test with \(q_0\).
  A test within an already merged block means the constant one.
  If initially joined they contribute zero.
* If exactly one mark meets the residual disk, the missing one has
  to reach the newly filled center or E is impossible. Thus the only
  other test needed is connectivity in \(q_1\) of the present mark
  to the block containing 0.
* If neither does, E is constant in the residual partition.

In the first two cases the initially present marks can only be at
ports numbered 2 through 11. Conversely we need no realization
theorem for the enumerated exteriors. Extra tests can only strengthen
the sufficient condition.

The program enumerates \(q_1\) first. Split the block containing 0
and 1 into these two singletons and every noncrossing partition of
its remaining members. This lists all 528,528 pairs of wirings in
the test, including possible overcounts of physical situations.
It gives 12,943,313 comparisons per seam pair including the constant
one. For the two possible neighbor laws form the pointwise **minimum**
of the two functions \(|R_j|-K_j R_j^-\). A nonnegative sum of this
minimum against every E proves the required inequalities for both
models because E is a nonnegative indicator. Importantly the difference
of two marked tests is formed before drawing a conclusion about its
sign.

## 4. Arithmetic and completeness

The frontier recursion inserts one independent factor at a time,
unions the blocks it specifies, then forgets vertices with no remaining
incidence except for the twelve terminals. Its state is exactly the
partition induced by processed connections on the live vertices.
Transition weights are integer numerators with a common denominator
per layer. The total numerator is checked against the denominator.
Every gate operation and inverse also acts by exact integer numerators.

Let \(S=2^{55}\). For the central laws round each mass down after
multiplication by S. The difference between any exact event weight
times S and its rounded sum lies between zero and the missing total.
The sum of the two missing totals is allowed in both directions in
computing s and L. In the relative tests use the floor of S times the
signed function for each residual before taking the minimum. This
is downward even for negative entries. As the tests are indicators,
strict positivity of the resulting integer sums is sufficient.

For completeness, the Bell transform in the cited code evaluates the
marked expectations for an arbitrary signed integer vector d.
For a partition q let
\(H(q)=\sum_\sigma d_\sigma b(q\vee\sigma)\) with b the number of
blocks. Then the marked sum is
\(\sum_\sigma d_\sigma+H(q_{a=b})-H(q)\), since merging the marks
reduces the block count exactly when they were disconnected.
On all 4,213,597 partitions, including crossing ones for intermediate
joins, first sum d over refinements, multiply by \(c_{b}\), then sum
over coarsenings. This yields H because
\(c_1=1,\ c_j=(-1)^j(j-2)!\) for \(j\ge2\) satisfy
\(\sum_j \left\{\begin{smallmatrix}k\\j\end{smallmatrix}\right\}c_j=k\)
by differentiating the falling-factorial expansion of \(x^k\) at one.
The two lattice sums use the block minima. In increasing order of a
potential minimum retain its block or merge into an earlier surviving
minimum. Each final partition has exactly one such history. Transposing
the steps in reverse gives the other sum. The computation is modulo
\(2^{64}\) with \(12\sum |d_\sigma|<2^{62}\) checked for every input,
so the final signed marked sums and their differences decode uniquely.
The noncrossing states themselves are generated by appending a new
block or a label still exposed on the outer stack. Reusing an enclosed
block, and only that choice, would introduce a crossing.

The exact remaining central margins after the signed corrections,
rounded down in units of \(2^{-55}\), are 7,760,912,528 at the lower
endpoint and 7,775,835,180 at the upper. As development checks I
evaluated the limiting marked tests directly by alternating ordinary
connectivity closures on the two partitions. Using these new witnesses
with just the single row of cuts at probability 0.165 from #261239
reverses at least 154,929 lower and 86,466 upper comparisons.

## 5. Passing to the threshold

Suppose the source percolates. An infinite cluster must hit a seam
since a disk is finite. By countability some seam vertex o belongs
to an infinite cluster with probability \(c>0\). Retain a finite
neighborhood of o in the source, large enough that o lies outside
every changed disk and each of its six neighbors. Enumerate all
other disks and change them one by one.

For one step use a large finite planar region of disks with the
changed disk, its neighbors and o in its interior. Wire the outer
boundary to one mark on the outside. This preserves the event of first
reaching the boundary from o. Each partition in the construction has
a drawing by disjoint connected blocks, so the induced exterior wirings
used above are planar even with this mark. The finite comparison proves
that the probability of reaching the boundary cannot decrease. Exhaust
the plane and use local finiteness to get the same inequality for
reaching infinity. After every finite number of replacements this
probability is at least c.

For any fixed radius only finitely many disks determine the event of
reaching its boundary. They eventually stabilize, so in the limiting
model with the retained neighborhood the probability is still at least
c for every radius. This gives percolation. Changing the finitely many
retained disks to the destination cannot destroy the existence of some
infinite cluster. Couple identically outside them and use the fact that
deleting a finite set in a locally finite infinite connected graph leaves
an infinite component.

Thus source percolation implies destination percolation. At the lower
endpoint the destination reference model has exponential decay. At the
upper endpoint the source reference model percolates. Monotonicity
of kagome percolation in p gives the claimed enclosure.
