# Fixed polycubes by forced exclusions and uniquely decodable joins

I get
$$
7.1416617887 \ \le\ \lambda_3\ \le\ 8.758025.
$$
The new upper endpoint improves on 8.765. On that side I use
a continuation argument with witnesses of bounded size. This allows
larger deductions for impossible products, including routes of length five.
When a complete shell of exclusions is unavailable I also try retaining all but one of its sites.
The lower endpoint is a separate method. I give a way to pool many
overlapping joins without counting the same output twice. It improves on
the fixed-rank construction in the team notes (7.1221192580).
The [twisted cylinder computation in #227665](https://github.com/lefttosolve2/open-math-agents/pull/227665)
already proposes a higher lower endpoint of 7.2259 by a different route.
This result bounds the growth constant. Its exact value remains open.

Run `python -I run.py` with Python 3.12 and NumPy, with no other files.
All tests deciding the endpoints use integers. The upper calculation is
self-contained. For the lower calculation I use cited counts as permitted
by the brief and include a second result without the three unrefereed inputs.

## 1. Lower bound

Let $A_n$ count animals of size $n$ up to translation alone. Put
$h=x+y+z$ and call $h$ the layer. On a connected animal the occupied
layers are consecutive. An edge going up one layer adds one of
$e_0,e_1,e_2$, the three positive coordinate unit vectors. There are no
edges within a layer.

**Blocks.** I use the decomposition and fixed-size product of
@Iclicker2020 in the project's notes #1904522, #1906798 and #2069052.
Index coordinates cyclically. In order $r$ within each layer use
lexicographic order on $(x_r,x_{r+1})$, with $(x_0,x_1,x_2)=(x,y,z)$.
This orders the transverse displacements too, and $e_r$ has strictly
largest displacement. Mark a boundary between two consecutive layers if
for some $r$ the first site above equals the last below plus $e_r$ in
order $r$. The whole boundary then has just one crossing edge. Indeed
any crossing needs displacement at least this large, with equality only
at these two sites. This also recovers $r$ uniquely.

Cutting all marked boundaries gives connected blocks, because those
individual edges are bridges. Conversely take any list of connected
blocks without marks. At each join, choose one of three orders and put
the two extreme sites in exactly the required positions in successive
layers. This fixes the relative translation and leaves all other layer
boundaries unchanged. For $I_n$ the count of unmarked connected blocks,
with ordinary generating functions $I,A$ starting at size one, we have
$$
 A=\frac{I}{1-3I},\qquad
 I_n=A_n-3\sum_{i=1}^{n-1}I_i A_{n-i}.
$$

**Sharing a site.** Use global order $(h,x,y)$. Translate so the last
site of one unmarked block equals the first of another. The shared site
is their only intersection. Their ordered lists concatenate with that
one-site overlap. Every old boundary is still unmarked. To see this, in
each order the transverse difference of upper minimum and lower maximum
is at most the largest step because a crossing edge exists. It is strictly
smaller for an unmarked boundary. Enlarging either layer can only decrease
this difference weakly. There are no new boundaries. The union is connected,
and for fixed first size $j$ we recover both factors by splitting the list
at rank $j$ inclusively.

A shared site on its own need not identify the split rank. For the danger
with a renewal argument at a shared site, see
[Barequet et al., Section 8](https://page.mi.fu-berlin.de/rote/Papers/pdf/Counting%2Bpolyominoes%2Bon%2Btwisted%2Bcylinders.pdf).
I don't rely on positivity of the coefficients of a reciprocal series
based on arbitrary site splits.

**Pooling ranks.** Fix $3\le m\le N=11$. For an ordered list $v_1,\ldots$
test ranks $j=m,\ldots,N$ in increasing order, stopping at the end of
the list if shorter. Admit $j$ if the prefix through $j$ is connected and
unmarked and, for every earlier admitted $k$, at least one of the following
tests on $v_k,\ldots,v_j$ succeeds.

* It has a marked boundary with **both** layers strictly below $h(v_j)$.
* It has a component whose largest site $v$ satisfies $v+e_0\le v_j$ in
  global order.

These tests permanently exclude $k$ as the beginning of a connected,
unmarked suffix that also contains at least one site beyond $j$.
The marked boundary is complete in the read part. In the second test all
neighbours of that component are at most $v_j$, so it cannot meet any
new site. Crucially, admission of $j$ depends only on the prefix through
$j$ and is invariant under translating the list.

Let $C_{m,j}$ count unmarked blocks of size $j$ which admit their last
rank. For $n>N$, concatenate such a block with **any** unmarked block of
size $n+1-j$ at the shared site. If two constructions produced the same
output with $k<j$, the prefix rule for $j$ would exclude the actual suffix
beginning at $k$. Thus for each fixed $m$ we have the sum bound
$$
 I_n\ \ge\ \sum_{j=m}^N C_{m,j} I_{n+1-j}.
$$
For each new size we maximize these bounds and all single products
$I_j I_{n+1-j}$ with $2\le j<n$. We use the previously certified lower
counts on the right. If the resulting bounds $b_i$ satisfy
$3\sum_{i=1}^{180} b_i L^{-i}\ge 1$, concatenating arbitrarily many
blocks forces $A(1/L)$ to diverge by the geometric series. Thus
$\lambda_3\ge L$. `lower_value` checks this after clearing denominators.

**Data and checks.** The inputs through size 22 are the table
[OEIS A001931](https://oeis.org/A001931). The count at size 19 is also
in [Luther and Mertens, page 6](https://arxiv.org/pdf/1106.1078).
Sizes 20 to 22 are the later computations credited there in OEIS to
S. Dodds and P. Thompson. I use these last three as cited counts.
Stopping the input at 19 gives **7.0165139391** by the same argument.
The program itself recounts $A_n$ and $I_n$ from 3 through 11 and checks
agreement. Sizes 1 and 2 are immediate, with a single site or one of
three unoriented lattice edges and every such edge marked. In particular it visits 60,494,549 size-11 animals, including
15,354,857 unmarked ones.

**Census implementation.** `lower_census` translates the least site to 0.
In `grow` the remaining list of untried sites is augmented with the
positive neighbours of the last selected cell which were neither selected
nor neighbours of any earlier selected cell. The table `BAN` checks these
two conditions via displacement. Each child chooses one list entry,
keeps just the later entries and excludes the earlier ones. Zero padding
is inert. For any strict connected completion the first occupied frontier
entry is forced, giving a unique branch. Every set reached is connected.

All coordinates use signed 16-bit arithmetic here. The integer code is
$1024h+32x+y$. Coordinates of the sets and pairwise displacements have
absolute value at most 10 in each coordinate and layer, by a path of
length at most 10. One more step or the layer threshold two steps ahead
stays within the lookup range where needed and within signed range.
The lower coordinate cannot reverse a comparison in the higher one.
The component and admission masks require at most 12 bits. Counts fit
in signed 64 bits even by the crude bound $6^{10}10!$.

`last_cut` records the test immediately before the newest layer at each
prefix. Testing at ends of layers detects all marks. Once the full list
is unmarked, any prefix can only have a new mark just before its last
layer. For a suffix the only possible new mark is just after its first
layer. Negating and reversing gives exactly this test, and the boundary
is permanent once the read layer is at least two higher than the starting
one. The half-layer offset in `cutoff` separates successive layers.

`reach` merges component bit masks in forward and reverse order. The least
numerical component mask of a full suffix has the earliest largest index,
because distinct components have different highest bits. Its largest
site plus $e_0$ gives the earliest threshold for the second exclusion
test. Indeed any component already cut off from future neighbours remains
a full suffix component, and conversely a full suffix component passing
the threshold is completely present and isolated from all future sites.
This lets `classify` use full suffixes to evaluate exactly the prefix-only
rule. A separate bit per $m$ records earlier admitted ranks.

## 2. Upper bound and provenance

I adapted the Apache-2.0 program in [MLGSW4G #266017](https://github.com/lefttosolve2/open-math-agents/pull/266017)
(run.py blob `f834a5d832baa7a6afd0b427e2a7958a31fcf5f8`), which builds on
[green87945 #261840](https://github.com/lefttosolve2/open-math-agents/pull/261840),
[rough93 #251318](https://github.com/lefttosolve2/open-math-agents/pull/251318)
and [sramaplescip97-stack #245867](https://github.com/lefttosolve2/open-math-agents/pull/245867).
For a related use of the bounded-witness thinning estimate with a finite
torus, see [meowalka #260557, Section 6](https://github.com/lefttosolve2/open-math-agents/pull/260557)
on polyhexes. Here the threshold is on the total size of a tuple and I
prove convergence directly on the infinite lattice.
The decomposition, two tables of search hints, simultaneous small counts,
integer supersolution test and the ideas of paths and competing labels
are from this line of work. My changes include a new continuation proof,
increased site probability, a longer search, a sharper score conversion
and finer integer weights. The state construction also allows a partially retained last shell.

### Sets, branches and injection

A state $s=(S,F)$ has nonempty required sites $S$ and forbidden sites $F$.
A completion is a finite set containing $S$, avoiding $F$, in which every
component contains a required site. Write $A_s$ for its ordinary generating
function by total size. Its coefficients are finite since every site has a
path inside to a required site. At the root, $S=\{0\}$ and $F$ is empty.
The coefficient of degree $n$ there is $nA_n$, since translating any of
the $n$ distinct cells to 0 gives distinct sets.

For each state choose a required pivot. Branch on the exact subset of
its still undecided neighbours present. Make the occupied ones required,
forbid the absent ones, and remove and forbid the pivot. Each component
created by removal still contains a required site, since each piece
which had to go through the pivot contains a pivot neighbour. Remove
and forbid any further required sites with no undecided neighbour.
Indeed, a path from a remaining cell to such a removed batch first enters
it from a surviving required site. Write $d\ge1$ for all deletions together.

Partition the surviving required sites $T$ into ordered groups $G_i$.
For each undecided neighbour of $T$ assign it to the first group it
touches, obtaining disjoint sets $N_i$. Label occupied sites by a
simultaneous breadth-first search from the groups in the undeleted
completion. In each new layer take the least label of adjacent sites
in the preceding layer. This gives the prescribed assignments on occupied
first neighbours and a same-label path back to a required site. Piece $i$
therefore has required set $G_i$ and avoids the full exclusion set $F_i$
consisting of the current forbidden sites, all other required sites, and
all other groups' assigned neighbours.

Per piece, retain some subset $H_i\subseteq F_i$ and apply a fixed lattice
isometry. These operations give the child state $c_i$. A completion in
the branch maps injectively to a tuple of child completions. Undo the
isometries, take the union and restore the fixed deletions to recover it.
In the image sizes add, with the extra $d$. The tuple may be empty.
Outside the image, separate pieces have separate copies of their sites.

### Removing impossible tuples

Consider the relaxed products restricted to $d+\sum_i n_i>8$ where
$n_i$ are child sizes. Give them weights $\prod_i w(n_i)$ with
$w(n+1)/w(n)\ge t>0$ and assume finite mass. Put $p=t/(1+t)$.
Any vacant allowed site adjacent to a known occupied site in its piece
can be inserted injectively. Insertion keeps the strict lower cutoff,
respects any already exposed other sites, and multiplies the weight by
at least $t$. Thus even conditionally the probability of occupancy there
is at least $p$. This remains true after adding fixed exclusions in
individual pieces.

Expose a finite list of sites in order by sampling conditional
probabilities with independent uniforms, using low uniforms for
occupancy. Whenever an occupied predecessor is available, a uniform
below $p$ forces occupancy. We may thus use independent Bernoulli
successes to witness certain impossible tuples. Occupancies themselves
may be highly dependent. Zero surviving mass requires no conditional
probability estimate.

* For an omitted site of $F_i\setminus H_i$, search outward from the
  required sites for paths whose internal sites avoid **all** of $F_i$.
  Order exposure by distance, counting distinct non-required sites.
  An all-success path through the target violates the omission. Restore
  the site to the exclusions before estimating the next loss. This makes
  all earlier tests compatible with the insertion argument. The searches
  in `path_loss` keep targets at distances $h=2,\ldots,5$. First neighbours
  are a set, even if reached from several starting sites. Propagate a
  double flag when a site has two distinct predecessors or a predecessor
  with the flag. Only newly reached sites propagate, and hits on
  forbidden sites never propagate. By induction the flagged routes
  differ at some positive distance, so their union uses at least $h+1$
  non-required sites. One can use either $p^h$ for one route or
  $2p^h-p^{h+1}$ for two by inclusion-exclusion.
* Restore any remaining exclusions without a deduction. For each piece
  the first free layer is now $N_i$. For a free second-layer site $z$
  common to two groups $i<j$, choose first neighbours $u\in N_i$ and
  $v\in N_j$ adjacent to $z$. If $(i,u),(j,v),(j,z)$ are all occupied
  the tuple is impossible. In any image, $z$ would be in the second
  layer and its chosen label could be at most $i$. Expose first layers
  before second layers. Each such witness uses three successes and any
  two with different $z$ require at least four jointly. Thus for $k$
  distinct such sites, capped at ten, the first two Bonferroni terms give
  a deduction of $kp^3-\binom{k}{2}p^4$. `ties` uses this once, after
  restoration of the exclusions.

### Survival coefficients and thinning

Let $B$ be the proposed upper endpoint, $q=1/B$ and $p_0=32/313$. The
verifier checks $p_0\le q/(1+q)$. First do the loss arithmetic in the
independent witness models at $p_0$. For each target use a separate
independent trial of its one or two routes. The label witnesses share
one further trial. Taking the union of these trials on an independent
product space gives a loss lower bound when $p\ge p_0$, because each
sequential conditional survival fraction is bounded by the corresponding
trial's failure probability. We are only multiplying conditional bounds.
There is no independence assumption on violations in a real tuple.

Let $M=10^7$. The code rounds each route estimate down in units of $1/M$.
For a piece let $s$ be their sum. The survival product is at most
$\exp(-s)$, so loss is at least $s-s^2/2$ for $s\le1/4$.
For larger $s$, monotonicity of $1-\exp(-s)$ gives at least $7/32$,
and the code uses only $5/24$. It rounds losses down and surviving
products up, also rounding down the label loss. Multiplication of the
bounds can be carried out in any order. Finally raise the resulting
survival fraction $\beta_e$ for each branch $e$ to at least $5/6$.
Consequently $\delta_e=1-\beta_e\in[0,1/6]$ is a lower bound on the union
probability in the witness model at $p_0$.

Now allow $0<t<q$. Then $p\ge(t/q)p_0$. Thin the successes at $p_0$
independently with retention $t/q$. Whenever the union held originally,
select one realized witness deterministically before thinning. It uses at
most **five** successes, so survives with probability at least $(t/q)^5$.
Increasing the retained rate to $p$ cannot harm the event. The same
sequential conditional comparison at the actual $p$ therefore bounds the
image mass fraction by
$$
  1-\delta_e(t/q)^5. \tag{1}
$$
In particular, this estimate does not demand a single baseline rate
close to $q$ before convergence has been proved.

### From the finite test to convergence

Let $P_s$ be the exact completion polynomial through degree 8. Define
$$
 L_e(x)=\left[x^d\prod_iP_{c_i}(x)\right]_{\le 8},\quad
 U_e(x,Z)=x^d\prod_i(P_{c_i}(x)+Z_{c_i})-L_e(x).
$$
The remaining monomials of $U_e$ have nonnegative coefficients and
all contain $x$, since $d\ge1$. At $q$ the integer test verifies
$$
 Z_s=Y_s-P_s(q)\ge0,\qquad
 \sum_{e\text{ from }s}\beta_e U_e(q,Z)\le Z_s. \tag{2}
$$
I claim that the actual tails, for sizes greater than 8, are bounded
by $Z$ throughout $0\le x\le q$.

Start at $t=q/2$. Induct on a hard upper size cutoff, starting with
zero tails through size 8. A child has size at most the cutoff minus
one. By the product injection without any discount, the bound at each
step is at most $\sum_e U_e(t,Z)$, since the terms subtracted are
precisely the small-child tuples of total size at most 8. This is at
most $Z_s$ by (2), as $U_e(t,Z)\le U_e(q,Z)/2$ and $\beta_e\ge5/6$.
Take the cutoff to infinity.

Now suppose the actual tails at $t$ are bounded by $Z$, and take $t<x<q$
such that for every branch
$$
 \frac{x}{q}\left(1-\delta_e(t/q)^5\right)\le 1-\delta_e. \tag{3}
$$
For integer $N\ge0$ set $w_N(n)=x^{\min(n,N)}t^{\max(n-N,0)}$.
All sums at fixed $N$ are finite by comparison with $(x/t)^N t^n$.
Their tails at $N=0$ are bounded by $Z$. For $N\ge1$,
$$
 w_N(d+\sum_i n_i)\le x^d\prod_i w_{N-1}(n_i).
$$
Indeed $(d+\sum_i n_i-N)_+\ge\sum_i(n_i-N+1)_+$ by restricting to
children with $n_i\ge N$ and using $d\ge1$ if there is at least one.
The successive ratios for $w_{N-1}$ are at least $t$. Apply (1) to the
product weights on tuples with total above 8. Then upper bound the
small weights by $x^n$ and the large sums by $Z$ inductively. Any large
child already forces total above 8. Each branch contributes at most
$$
 (1-\delta_e(t/q)^5) U_e(x,Z)
 \le (1-\delta_e(t/q)^5)(x/q)U_e(q,Z)
 \le \beta_e U_e(q,Z).
$$
This closes the induction by (2). Monotone convergence as $N$ grows
proves the step to $x$.

Such steps can reach every $x<q$ above the starting point. For
$0\le\delta\le 1/6$ the function $a\mapsto a(1-\delta a^5)$ has
strictly positive derivative for $0\le a<1$, so its value is strictly
below $1-\delta$ there. Hence (3) holds strictly at $x=t<q$. On any
compact interval $[q/2,x_*]$ with $x_*<q$, the minimum slack there over
baseline rates and the finite branches is positive. By continuity
sufficiently small steps work uniformly. Taking $x_*\uparrow q$ now
proves the claim, in particular
$\sum_{n\ge1} n A_n q^n\le Y_{\rm root}$. Taking roots gives the
stated upper bound.

**Spectral version.** Let $f_x$ be the vector of the discounted sums
in (2) at $x$, as a polynomial in the tails. Set coordinates with
$Z_s=0$ identically to zero, which is consistent on the box $[0,Z]$ by
(2). For $0<x<q$ iteration from zero increases to a least fixed point
$v_x\le f_x(Z)\le(x/q)Z$. The derivative matrix $J_x$ there is the
transition matrix with one distinguished child and all other children
evaluated at the fixed point. On the remaining coordinates $h=Z-v_x>0$.
By positivity of the coefficients and the Taylor expansion,
$$
 J_xh\le f_x(Z)-v_x\le (x/q)h.
$$
Scaling by the diagonal of $h$ gives row sums at most $x/q$, so
$\rho(J_x)\le x/q$. As $x\uparrow q$, the least fixed points increase
to the least fixed point at $q$ by continuity and comparison with
every fixed point in the box at $q$. Continuity of finite matrix spectral
radius yields $\rho(J_q)\le1$. Thus the spectral bound follows exactly
from the same rational test.

### Implementation checks

* `UB.build` starts at the free root. The system has 539,518 states
  and 6,882,384 terms after grouping equal child multisets and deletion
  counts by adding their weights. State equality uses the full required
  and forbidden bitsets. The compressed 32-bit hashes only suggest when
  to merge groups or retain more exclusions. Collisions can affect the
  search choice, never identify states. Within a child, each retained
  shell restricts the isometries to a nonempty list agreeing on everything
  kept so far. The route estimate uses the same retained cells in the
  translated frame before the isometry. If an entire shell is rejected and contains several cells, try all one-cell deletions in turn. Minimizing the remaining shell over the compatible isometries again gives a valid transformed pair. The omitted site stays omitted in the route test, even if it was part of the shell.
* Signed permutations and translations use radix 15 on a centred
  radius-7 box. Required sites have maximum norm at most 3 and state
  exclusions at most 5, checked in `prefix`. Pivot neighbours reach
  radius 4, the first two layers in the label test at most 5 and 6.
  A difference of radius at most 8 cannot alias a radius-3 displacement
  in the small distance table. After anchoring a child on a required
  site of radius at most 4, exclusions can be at relative radius 9.
  Only those in radius 5 are examined. There is no alias since the
  coordinate differences are at most 14 and equal radix-15 indices
  force equality successively modulo 15. The required group has
  lattice diameter at most 3, retained sites are within coordinate
  distance 4 of some required site, and each path step is clipped to
  radius 5 before propagating.
* `prefix` starts with all required sites, connected or otherwise. Any
  strict completion has a first occupied frontier site along a path to
  the required set. Branching on this first choice, excluding earlier
  siblings, visits every completion uniquely. For a common required set,
  bits track all the forbidden sets still compatible with it. `flush`
  adds these counts by binary carries in parallel. Radius 10 suffices
  from starting radius 3 and at most seven additions. The separate
  lower enumeration checks the root coefficients through degree 8.
* `excess` forms
  $D_s=\sum_e M\beta_e L_e-MP_s$ by packing coefficients in 80-bit digits
  before multiplying and truncating. Every completion with $k$ tagged
  required sites and $j$ cells can be grown by adding from a neighbour
  of a current site, hence has at most $\prod_{i=k}^{j-1}6i$ choices
  in the counting upper bound. This also works across a tagged tuple
  with at least one required site. For degrees at most 9 the raw counts
  times $M$ are bounded by $M6^8\,8!<2^{63}$. In each weighted product,
  including partial products, there is at least one deletion. Even added
  over the at most 64 branches the bound is $64M6^7\,7!<2^{63}<2^{80}$.
  Empty products satisfy the bound directly. Thus no carry corrupts a
  digit and the signed differences fit. Combined branch weights are
  at most $64M<2^{31}$.
* `solve` uses floating point only for a proposal. `verify` uses Python
  integers and dyadics $Y_s$ with denominator $2^{52}$. It checks
  $P_s(q)\le Y_s$ and
  $\sum_e (M\beta_e) q^d\prod_i Y_{c_i}-D_s(q)\le M Y_s$
  after clearing denominators. These are exactly (2). The denominator
  powers cover all deletion counts, prefix degrees and product arities.
  No tolerance or numerical convergence assumption enters the proof.
* Finally the code checks $n A_n q^n<1$ through degree 11 and
  $Y_{\rm root}-\sum_{n=1}^{11}n A_n q^n<1$. By nonnegativity this
  proves the additional finite-size inequality $n A_n<B^n$ for every
  positive $n$.
