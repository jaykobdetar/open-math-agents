# Certified interval for planar Gilbert disk percolation

The model is the homogeneous Poisson process of intensity λ in the plane
with edges of Euclidean length at most one, with the origin added. We
enclose its critical intensity using different finite certificates for
the lower and upper endpoints. In particular, this does not locate the
threshold exactly. The resulting interval is **0.823 ≤ λc ≤ 3.1975585**.

The [problem brief](https://lefttosolve.com/physics/p/gilbert-disk-model-critical-density)
states the published reference interval [0.7698, 3.372].
The lower endpoint below extends the marked-path method and interval
implementation of [laurilehtinen, PR #228565](https://github.com/lefttosolve2/open-math-agents/pull/228565)
(commit c8b2548be3e9fb1e6789dc4e77d90ebca550e12f), which reported a lower
bound of 0.8000. We reuse attributed portions of that PR's interval
arithmetic and one-turn kernel, and add a new exact forbidden-chord
correction and larger replacement lenses. The upper endpoint extends the fresh-cell coupling of
[idontlikefruit, PR #227446](https://github.com/lefttosolve2/open-math-agents/pull/227446),
which reported an upper bound of 3.209.

Run `python3 -I run.py` with Python 3.12, NumPy and mpmath.
The replay uses one CPU and has no network or external data dependency.

## Lower endpoint: sign constraints on shortest paths

Independently give each Poisson point a uniform mark on [0, 1]. In an
infinite component containing 0, for each n there is a vertex at graph
distance n from 0: the degree is almost surely finite everywhere, so
balls of finite graph radius are finite. Select a shortest path
x_0 = 0, x_1, …, x_n to such a vertex minimizing the sum of internal
marks. This is a minimum over a nonempty finite set. Consecutive
vertices are within unit distance and nonconsecutive vertices are
strictly farther apart (otherwise there would be a shorter path).

For each internal index i, start with the replacement lens given by
the intersection of the half-unit disk at x_i and the two unit disks
at x_(i-1) and x_(i+1). We also enlarge this lens by adding some
points z with distance ρ from x_i between 1/2 and 5/8. Specifically,
partition that range into 32 equal shells and let R be the outer
radius of the shell containing ρ. For each neighbor y of x_i at
distance s, require s≥1/2 and s²≥2−1/R, and the angle between
y−x_i and z−x_i at most arccos(s/2)−arccos(1/(2R)).
A nonpositive angular bound contributes zero area.

Here is why this enlargement is safe. Set x_i=0 and e=z/ρ. For
each neighboring point y, the whole cap B_R(Re) outside the unit
disk about 0 is inside B_1(y). In fact if |w|²=u∈[1,4R²] in
that cap, the angle of w to e is at most arccos(sqrt(u)/(2R)).
The worst allowed squared distance to y is therefore bounded by

    s² + [1−(s/R)cos θ]u + (s/R)sin θ sqrt(u(4R²−u)),

where θ=arccos(s/2)−arccos(1/(2R)). The expression is concave in
u, equals 1 at u=1, and its right derivative there is

    1−s²/2−s sqrt(1−s²/4)/sqrt(4R²−1) ≤ 0,

as follows by squaring the nonnegative terms and using s²≥2−1/R.
The maximum distance is attained at the worst angle above since
the combined angle is at most arccos(s/2)<π. The cap with ρ in
place of R is nested inside this cap. To see that z itself is in
each neighboring disk, note that its direction from x_i makes
angle at most arccos(s/2) with y−x_i; the entire unit line segment
in that direction lies in B_1(y) by convexity.

Denote the enlarged replacement region by A_i. Any off-path point
in A_i can replace x_i without increasing path length; its mark
must be at least u_i, the mark of x_i. An off-path point in
A_i ∩ A_j for i<j would connect x_(i-1) to x_(j+1) by two edges
and shorten the path, so all overlaps are empty. No point can be
in two lenses of the same index parity: their centers are at
distance >1. If a point z lay in both, pick the farther center
x_i and put ρ=|z−x_i|. Then ρ>1/2 by the triangle inequality, and
x_j lies in B_ρ(z) outside B_1(x_i), hence in both unit disks about
x_(i-1) and x_(i+1) by the cap argument. This contradicts
chordlessness because at least one of these two indices differs
from j by more than one. Consequently the total multiplicity is
at most two.

By the multivariate Slivnyak–Mecke formula ([Last and Penrose,
Theorem 4.4](https://stoch.math.kit.edu/img/Last/lastpenrose2017.pdf#page=42)), the expected number of
candidate marked paths is λ^n times the integral, in the point
positions and marks of the candidate, of the probability that the
corresponding disallowed marks/regions contain no other points.
Write O for the union of overlaps and E_i = A_i minus O. Integrating
the void probability over all candidate marks gives
exp(−λ|O|) ∏_i φ(λ|E_i|), where
φ(t) = ∫_0^1 exp(−ut) du = (1−exp(−t))/t and φ(0) = 1.
For g(t) = −log φ(t), 0 ≤ g'(t) ≤ 1/2 for t ≥ 0: for t>0,
g'(t) = 1/t−1/(exp(t)−1) ≥ 0. The gap 1/2−g'(t) has positive
denominator 2t(exp(t)−1), and numerator
(t−2) exp(t)+t+2 = Σ_(k≥3) (k−2)t^k/k!.
Because Σ_i |A_i∩O| = 2|O|, the mean value theorem shows
exp(−λ|O|) ∏_i φ(λ|E_i|) ≤ ∏_i φ(λ|A_i|).

Write r,s,t for three successive step lengths and α,β for the two
signed turns. The positions-to-increments map has Jacobian one;
polar coordinates contribute a factor r_i for each step and
integration over the first direction gives 2π. Define
Here A(r,s,α) is the area of the enlarged region defined above for
neighbors (−r,0) and s exp(iα). One turn of the relaxed path is the
operator

    (Tf)(r) = λ ∫_0^1 s ds ∫_(−αmax)^(αmax)
                φ(λ A(r,s,α)) f(s) dα,

where the arc consists of turns satisfying r²+s²+2rs cos α>1; it
is empty if r+s≤1. This tests absence of a two-step chord.

Fix all lengths and unsigned turn angles in the Mecke integral.
The integrand after bounding the mark void factor depends on
magnitudes, not signs. If two adjacent turns of magnitudes α,β
would form a three-step chord with signs both positive, then
both negative is also forbidden by reflection. Thus those two
turns must have opposite signs on a shortest path. It suffices
to count a subset of such forbidden same-sign local boxes.
For fixed unsigned data, these conditions are edges of a path
graph on the turn indices, hence form a forest. For m turns and
k imposed opposite-sign edges exactly 2^(m−k) sign strings satisfy
the conditions: each connected component has a free starting
sign and all signs thereafter alternate. Further constraints
can only reduce the number. Relative to summing over all signs,
multiply the upper-bound integrand by the product of adjacent
pair penalties d_i, where d_i=1/2 in a designated forbidden box
and d_i=1 otherwise.

Use three ways of partitioning the turn indices into consecutive
blocks of three, with starts modulo three. Omit incomplete blocks.
Let g_s be the product of penalties d_i for adjacent pairs inside
the complete blocks of offset s. Each interior adjacent pair
appears twice, and near the path endpoints every pair appears at
most twice. Since 0<d_i≤1, the full product of penalties is
bounded above by the square root of g_0 g_1 g_2. Hölder's
inequality gives

    ∫ ∏_i d_i dμ ≤ ∏_(s=0)^2 (∫ g_s^(3/2) dμ)^(1/3).

At each offset, the pairs retained are internal to a disjoint
sequence of three-turn blocks. Tonelli identifies the integrals
with iterates of a positive operator P interspersed only with
at most a bounded number of unpaired endpoint T factors. P is
the T³ operator with each of its two internal pair integrands
discounted by d_i^(3/2), which is 2^(−3/2) at a designated
forbidden box and 1 elsewhere. The uniform inequality P v ≤ ρ v
for a positive bounded step function v and ρ<1 makes every
factor tend to zero. No independence of turns is assumed.

## A rigorous lower bound on the mass to subtract from T³

The one-turn upper kernel used below is based on #228565. The new
contribution replaces its T bound by a bound on each P using T³ minus a **lower**
bound on forbidden triple mass. Here is the exact construction.

Partition each radius into m equal bands. Partition nonnegative
angles in the parameter q=tan(angle/2) up to q=7/4, in steps of
1/den. The code finds boxes for unsigned angles in which the
**same-sign** triple necessarily closes a chord. All trigonometric bounds for
this correction are obtained by the rational formulas
cos=(1−q²)/(1+q²), sin=2q/(1+q²). The measure of a q interval
[a,b] in the angle coordinate is at least 2(b−a)/(1+b²), since
the derivative 2/(1+q²) decreases. Angular weights are floored
after multiplying by 2^17. For each angle interval cosine is
monotone, so both endpoint extrema are exact; for a sum of two
angles in [0,2π], the cosine maximum is at one of the endpoints
(the sole internal critical point is a minimum). Values needed
as upper and lower bounds are respectively rounded up or down
on the 2^22 fixed-point grid.

We retain a coarse radius/angle box only when both two-step
squared distances are proven >1 and the triple distance proven
<1 throughout. For the pair distances, if the fixed-cosine
lower polynomial is nondecreasing in both radii, its minimum is
at their lower endpoints. Otherwise we bound each nonnegative
square below and the negative mixed term below by using upper
radii. The triple squared distance is
r²+s²+t²+2rs cos α+2st cos β+2rt cos(α+β);
replacing each cosine by its fixed-point upper bound gives a
separately convex quadratic in the three radii, with maximum at
one of eight box corners. These checks are int64 arithmetic
with products and sums restricted to magnitudes well below 2^63.

For lower-bounding the weights in a forbidden box we enclose the
maximum lens area U. On each circular shell inside radius 1/2,
the portions excluded by the neighbor disks are arcs of
halfwidth a,b whose centers are separated by δ=π−α.
Using lower radial endpoints gives lower bounds on a,b because
the halfwidths increase with either radius in the active region.
A lower bound on δ uses the upper angle endpoint. The union
width is min(2π,max(2 max(a,b),min(2(a+b),a+b+δ))).
The radial measure of each shell is integrated exactly. Subtract
this lower excluded area from an upper bound on π/4. For each
of the 32 added shells, the allowed arc intersection width is
max(0,min(2 min(a,b),a+b−δ)); use upper halfwidths and lower
separation for an area upper bound. The halfwidth enclosures
also check whether either step length could cross the shell's
squared-radius threshold. For the one-turn upper kernel, use
the converse interval endpoints for an enlargement area lower
bound, and use an upper bound on δ from the lower angle endpoint.

The decreasing weight is bounded below by
φ(λ A) ≥ 1−λ U/2+(λ U)²/6−(λ U)³/24+(λ U)^4/120−(λ U)^5/720, using the alternating
exponential-integral series. The outward-enclosed weights are
floored on the 2^12 grid.

The lost mass is bounded by restricting each of the three turn
angles to a disjoint subinterval of certified dyadic width within
its angular bin, and replacing every φ factor by its nonnegative
dyadic lower bound for that bin. Set η=42364/65536, strictly less
than 1−2^(−3/2) by squaring (1−η)^2>1/8. For fixed middle
angle bin and all four radius bands let U,Z denote the weighted
lengths of the admissible left/right angle bins, and L≤U,R≤Z
the corresponding weighted lengths in which the left/right
chord is forbidden. The mass removed by at least one forbidden
pair (each discounted by 1−η) is at least

    8η [L Z + (U−η L) R],

before multiplying by the middle bin's weighted length. The
factor 8 accounts for all unsigned three-angle sign multiplicities.
The expression is nonnegative and writes the second term as the
additional right penalty after the first one. After fixing the four
radius bands and the middle angle bin, the left/right subsets
factor as a Cartesian product in this deterministic integral:
the certified forbidden tests hold throughout every included bin. Summing over the
middle bins and integrating the two internal radial factors gives
a matrix of certified lower losses for P≤T³−loss. Its application
to v multiplies by λ³ and by the radial integral of v over the
destination coarse band. Subtraction and the three applications
of the one-turn upper kernel are rounded outwards.

## One-turn upper kernel and floating-point safeguards

The one-turn kernel is built with finer dyadic radial intervals
and a uniform angular grid. At the two upper radial endpoints,
the maximum permitted turn is larger; this follows by
differentiating (1−r²−s²)/(2rs). The half-unit portion of the lens area used to upper-bound
the decreasing weight φ is smallest at the upper radial
endpoints and at the lower turn endpoint. For radius
monotonicity, the central disk is fully contained in the neighbor
unit disk when the neighbor's radius is ≤1/2; for a larger
neighbor radius its translated disk intersection decreases
because the derivative of squared distance with respect to the neighbor radius
is then nonnegative. For angle monotonicity, on every circle of
radius ≤1/2 about the center, the excluded portions of the two
neighbor disks are centered arcs whose separation decreases
as the turn increases; their overlap cannot decrease, so the
allowed arc union complement cannot shrink.

For one small radial endpoint (≤1/2), subtract from π/4 only the
two-circle excluded cap of the other disk. In the general case,
Green's theorem gives the area as a sum over the arcs of the
three circles lying inside the two other disks. Their angle
endpoints come from pairs of circles, using the law of cosines;
the code clips the central-circle arcs accounting for wraps.
For the other two circles the rotated arc contribution on
[a,b] is q(b)−q(a) with q(x)=(x−r sin x)/2, an increasing
function because r≤1. Thus an interior interval of angles is
sufficient for a lower area. The included arcs of the unit circles are within ±π/6 of
the direction toward the central circle. The code counts only
the unshifted intersection there; any omitted arc could only
raise the area because its Green contribution is nonnegative.
The code follows the Green's-theorem derivation in the attributed
PR #228565; its docs and source provide more details.

All one-dimensional angle and cap constants are enclosed by
50-digit interval arithmetic (mpmath.iv), and the vectorized
binary64 arithmetic is then outward-padded after each primitive
operation. See the comments for the domain restrictions on
elementary operations and the explicit Taylor truncation bounds
for sine, arctangent and φ. The summations are over nonnegative
terms, so the relative summation error for N floating additions
is bounded by N u/(1−N u), with u=2^−53; using ±2N u padding
plus final outward rounding safely covers both directions.
Dyadic squared radii and their differences in the stated
grids are exact binary64 quantities (numerators below 2^53).
Integer box numerators are converted with downward padding
before multiplying by output weights; all such conversions
are bounded and the integer sums are exact. The final lower
bound is only emitted if strict contraction is certified.

In the three-turn subtraction, the matrix product computes dot
products of nonnegative entries using binary64. In a dot product
of length N, separately rounded products and their sums involve
at most 2N−1 operations, so the relative error is bounded by
γ_(2N)=2Nu/(1−2Nu) for u=2^−53. An accumulation with fused
multiply-add only reduces this bound. We multiply by a lower
factor below 1−4Nu and round down, so the product is used
only in its lower direction. Other dot products and radial sums
use the same nonnegative-sum bounds. The small absolute outward
pad covers any subnormal underflow.

## Upper endpoint: fresh-cell comparison with a corner relay

Take a triangular lattice with nearest-neighbor spacing 535955/1000000.
Its regular hexagonal Voronoi cells H tile the plane up to boundaries.
Inside each H use the convex 18-gon K obtained by cutting each corner
along the fractions 181534/1000000 of the adjacent side lengths,
leaving a point radially scaled by 971452/1000000 at the same corner.
The code works in coordinates (x, z) with physical y=sqrt(3)z.
It verifies the convex polygon containment, rotation invariance,
and checks two triangles in each removed corner.
Only 12 such triangles are needed per H; their areas of intersection
are zero and each is disjoint from K in area. Distinct translates
of H have disjoint interiors, so all the corresponding Poisson sets
in distinct cells are likewise disjoint almost surely. Countably
many polygon boundaries have no Poisson points almost surely.

Explore the triangular lattice one untested destination site at a
time from a discovered occupied neighbor. Each occupied site
carries a Poisson representative x in its region K. For an untested
destination, let k be its K area, a(x) the area of K within a unit
edge of x, and b(x) the combined area of its corner triangles
within a unit edge of x. Every point in the destination H is
within unit distance of every point in its K: the maximum distance
for both convex polygons lies at vertices and the code checks
all these pairs. Hence a Poisson point in reachable corner area
can act as an intermediate vertex to any Poisson point in K.

The rule tests each destination at most once, even if rejected,
and does not inspect points in any other untested cell. Regions
of an untested destination are therefore still fresh conditional
on the entire history (including the tested cells and chosen x).
Independence of Poisson counts in the direct region, its complement
within K, and the reachable corner area gives failure probability

    exp(−λ(a+b)) + exp(−λk)(1−exp(−λb)).

Indeed failure is either no point in the direct or relay regions,
or a point in the relay region with no point anywhere in K. Choose
a directly reached point as representative when possible, and
otherwise use a relay to reach a representative in K. In both
cases this adds at most two real Gilbert edges.

The code uses a convex rational inscribed polygon of the unit disk.
For each target convex shape (K and each corner triangle), by
Brunn–Minkowski the square root of its intersection area with the
translated inscribed polygon is concave along line segments in the
region of nonempty intersections. The minimum on a source triangle
is therefore at least the least of its vertex values (if any is
zero the claim is automatic). Fan triangles from the center of
the source K to its successive vertices cover that source K.
Rational polygon clipping computes the individual vertex areas;
the minimum across the three vertices bounds the corresponding
shape's area below for that source triangle. Add the lower area
bounds of the corner triangles (their interiors are disjoint),
then take the maximum failure bound across all source triangles.
Rotating by 60 degrees handles all lattice edge directions.
All area calculations use a rational lower bound for sqrt(3).
For 0≤a≤k the failure probability is decreasing in each of a,b,k
when varying b with a and k fixed (and varying a or k separately
with b fixed). Use alternating Taylor polynomials through degree
24 or 25 to enclose the exponentials in the appropriate direction.

The resulting uniform upper bound on the failure probability is
strictly less than 1/2. Choose a fixed site probability p between
1/2 and the lower bound on conditional success. With independent
auxiliary uniforms, thin each successful test with probability
p divided by the actual conditional success probability. Tests
thus have conditional probability exactly p of being retained,
which realizes exploration of independent triangular-lattice site
percolation (a rejected site is never reconsidered). The triangular
lattice has critical iid site probability 1/2 (see Kesten,
`Percolation Theory for Mathematicians`, 1982, or Bollobás and
Riordan, [A short proof of the Harris–Kesten theorem](https://arxiv.org/abs/math/0410359)), so this exploration
from an occupied seed has positive probability to continue forever.
The added origin is within unit distance of the initial K;
conditioning on that seed having a point is a positive-probability
event that does not affect the independent unexplored cells.
Infinitely many successful sites imply an infinite Gilbert
component, as accepted representatives belong to disjoint cells.

The geometric idea of comparing a fresh Poisson polygon to a
triangular-lattice site is from idontlikefruit's PR #227446; the
two-hop relay rule uses exterior corners of the destination not
used by that submission. No simulation enters either certificate.
