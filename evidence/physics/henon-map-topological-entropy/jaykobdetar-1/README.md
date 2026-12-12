# An explicit entropy gap for the classical Hénon map

For $a=7/5,\ b=3/10$, natural logarithm, and **all** bounded full orbits, the proposed bound is

$$
0.46469925638150530472874437751318275375134370866588181847733776333828420806284360035578904685950136768245149775
\ \le h\ \le 0.637931 .
$$

The new part is the upper bound. It is below the positive saddle's unstable exponent, about $0.65427$. That saddle itself precludes reaching this bound by just estimating the largest derivative growth rate. The lower bound comes from the published Newhouse–Berz–Grote–Makino tower. The exact entropy remains open.

Run `python -I run.py` with Python 3.12 and NumPy. There are no input files. The checker verifies the finite inequalities in this argument and prints an interval with upper endpoint $4593097/7200000$, rounded up in `claim.json`.

## Outline

Put $z_i=x_{i-1}$, so $y_i=bz_i$. The conjugate map and a convenient norm are

$$
F(x,z)=(1+bz-ax^2,x),\qquad \|(u,v)\|_*^2=|u|^2+b|v|^2 .
$$

* We reduce entropy to the growth of an integral of absolute derivatives on a fixed neighborhood, using intersections of grid lines. No assumption that a symbolic partition generates is needed.
* Mark excursions by a rule on six consecutive $x$ values. With enough excursions a four-step matrix estimate gives an exponential saving on the derivative.
* For sparse excursions, long runs on the positive branch have very low complexity. On an analytic arc the eligible parameters are covered by polynomially many new arcs, uniformly in how thin the surviving set gets. We prove this estimate explicitly below.
* A generating function sums the runs. The two estimates meet strictly below the saddle exponent.

## 1. The invariant cover

The recurrence gives $aM^2\le1+(1+b)M$ for $M=\sup_{i\in\mathbb Z}|x_i|$ on a bounded orbit. Thus $M\le10/7$. Use the box $[-3/2,3/2]^2$ in $(x,z)$ and the clockwise quadrilateral $T$ with vertices

$$
(-1.330,.420),\ (1.320,.133),\ (1.245,-.140),\ (-1.060,-.500)
$$

in **original** $(x,y)$ coordinates. We identify it with its preimage under the coordinate change. `trap` verifies the four supporting lines and $F(T)\subset\operatorname{int}T$. A supporting functional composed with the original map has no interior extremum since the map is a diffeomorphism. On each edge it is a quadratic, checked at both endpoints and any interior maximum.

At level $j$, use closed cells indexed by $(X,Z)$ with $d=2^j$, so $x\in[X,X+1]/d$ and likewise for $z$. `markers` keeps any cell that can meet $T$, by taking the minimum of each oriented edge functional separately. For the exterior it discards only cells strictly inside every line. `graph` tests $F$ by interval inclusion. If the range of $d(1+bz-ax^2)$ is $[l,h]$, allow edges to $(Y,X)$ for all retained cells with $\lceil l\rceil-1\le Y\le\lfloor h\rfloor$. The endpoints are computed using integer division. The two endpoints of each $x$ interval suffice for the extremes of $x^2$ since zero is a grid line. Prune edges without a predecessor or successor until stable. Retain incident cells and, on refinement, test all four children.

This preserves every full orbit staying in the respective region. One may choose *any* incident bin for each scalar coordinate independently, using the same bin for its two appearances in neighboring states. Such a sequence gives edges at every level, also when one or both coordinates are on bin boundaries.

The exterior test already leaves only three cells at level 5, all with $x<-1/2$. Two full orbits there have differences $d_i$ satisfying

$$
a|x_i+\widetilde x_i|\,|d_i|\le |d_{i+1}|+b|d_{i-1}|.
$$

Taking suprema gives $1.4\sup|d_i|\le1.3\sup|d_i|$. Hence the full exterior contains at most one point. By invariance and ergodicity, an ergodic measure assigning $T$ positive mass has full mass on $\Lambda=\bigcap_{n\ge0}F^n(T)$. Indeed $T$ is forward invariant and each of its images has the same mass. If $T$ has zero mass, almost every orbit stays in the exterior and the entropy vanishes. By the variational principle and ergodic decomposition it suffices to bound entropy on $\Lambda$.

The interior calculation refines from level 5 through 11. There are 129,094 cells and 392,373 edges. Now select bins by floor, so the cells are half open. Let $D$ be the union of the retained cells. It contains a neighborhood of $\Lambda$ because every incident closed cell at any point of $\Lambda$ survives and the finitely many discarded closed cells are disjoint from this compact set. Every state in $D$ has $|x|\le1.3$. Consecutive states in $D$ give a graph edge, by the range test and the fact that both incident vertices survived pruning.

## 2. Grid intersections

Let $D_m$ be the set of starts $(x,z)$ whose states at times $0,\ldots,m$ belong to $D$. Write $x_m$ for the first coordinate after $m$ steps and set

$$
I_m=\int_{D_m}|\partial_x x_m|\,dx\,dz .
$$

We show that $I_m\le C e^{um}$ implies $h\le u$ for $u>0$. All constants denoted by $C$ may change but are independent of the time horizon.

Take a finite separated set on $\Lambda$ for times $0,\dots,n-1$, with the sup norm on $(x,z)$. Give each scalar time $i=-1,\dots,n-1$ its own uniform grid of mesh $\epsilon$ with an independent random offset uniform on $[0,\epsilon)$. Choose $\epsilon$ smaller than the separation scale and small enough that the closed $\epsilon$-neighborhood of $\Lambda$ in this norm lies in $D$. The grid names of the separated points are distinct. Almost surely none of these points lies on any grid line. There are also no triple intersections. For three distinct scalar times the image of the plane in three coordinates has three-dimensional measure zero, and there are countably many triples of grid levels.

For each name the closed constraints on initial states give a compact set with interior. Indeed the first two scalar constraints bound both initial coordinates. At a boundary point at least one grid line is active. If only one is active, follow that level line until a second constraint is tight. This is possible since each scalar level is the diffeomorphic image of a straight line, unbounded in both directions, and the constraints are compact. Thus there is a vertex for each name. At most four names use a given vertex. Every state of its segment is within $\epsilon$ of the corresponding named orbit state.

For times $i<j$ use the vertex coordinates $(x,z)=(x_{i+1},x_i)$, a global diffeomorphic change of variables. The pair of levels is $(z,x_m)$ for $m=j-i-1$. Each relevant vertex belongs to $D_m$. The expected number of these intersections, counted with multiplicity of preimages, is bounded by $\epsilon^{-2} I_m$. Indeed averaging the two translated grids integrates the multiplicity over the entire plane of levels, divided by $\epsilon^2$. For each $z$, the ordinary one-variable change of variables on monotonicity intervals of the polynomial $x\mapsto x_m$ gives the stated integral. The polynomial has degree $2^m$ and a nonzero leading coefficient. The formula also covers $m=0$.

Consequently the separated cardinality is at most $4\epsilon^{-2}\sum_{i<j}I_{j-i-1}$. Taking growth rates and then arbitrarily small separation scales proves the assertion.

## 3. Cost of excursions

In a segment of $m$ steps, call index $i$ low if $x_i<1/2$, for $0\le i<m$. Mark index $i$ if any of $i,\dots,i+5$ within this range is low. Write $B$ for the number of marked indices and $k$ for the number of maximal nonempty marked runs. Define

$$
P=.028 B+.444 k,\qquad \rho=.654271 .
$$

Our two derivative bounds on $D_m$ are

$$
|\partial_x x_m|\le C e^{\rho m-P}, \tag{1}
$$

$$
\int_{D_m}e^{-35P}|\partial_x x_m|\,dx\,dz\le C e^{.066m}. \tag{2}
$$

To combine them put $u=(35\rho+.066)/36$. On $P\ge(\rho-u)m$ use (1) and bounded area. On the rest remove the weight in (2) at a cost at most $e^{35(\rho-u)m}$. Both contributions are bounded by $C e^{um}$, as required.

### Scalar estimates

The operator norm of $DF$ in the star norm is

$$
L(x)=a|x|+\sqrt{a^2 x^2+b}
$$

by symmetric conjugation with $\operatorname{diag}(1,\sqrt b)$. Put $\kappa=.54557$, $f(x)=ax^2+(1-b)x-1$. On actual segments $f(x_i)=U_i-U_{i+1}$ for $U_i=x_i+b x_{i-1}$.

For $x\ge0$ we have $\log L(x)-\kappa f(x)\le\rho$. The derivative of $\log L$ on the positive half-line is $a/\sqrt{a^2x^2+b}$ and decreases. At $t=.63135$, take its tangent bound, subtract the exact quadratic $\kappa f$ and maximize the resulting quadratic on the line. `constants` verifies that maximum using rational bounds on the square root and log. In particular on a run of $n$ nonnegative coordinates,

$$
\prod L(x_i)\le e^{3.38\kappa} e^{\rho n}<7(1.93)^n . \tag{3}
$$

For arbitrary segments the graph proves

$$
\prod L(x_i)\le 4 e^{.74 n}. \tag{4}
$$

Indeed `growth` finds cell values $v$ with $0\le v<\log4$ and checks $v(C)\ge\log L(x)-.74+v(C')$ on each edge. `one` rounds up at the endpoint of largest absolute value. Sum along the path.

### The four-step estimate

Use the state-dependent squared norm with matrix

$$
M(x,z)=\begin{pmatrix}100&p\\p&30\end{pmatrix},\qquad
p=27({\bf1}_{z\ge0}-{\bf1}_{x\ge0}) .
$$

These three positive definite matrices give uniformly equivalent norms. For a window starting at $i$, let $J_i$ be its four-step derivative, with input and output norms at $i$ and $i+4$. On each edge from state $i$ the function `weight` bounds above

$$
W_i=\tfrac14\Big(\log\|J_i\|-\kappa\sum_{j=i}^{i+3}f(x_j)\Big)-\rho .
$$

Take $x_i,x_{i+1}$ in the specified bins, and propagate the scalar recurrence outwards three more times with endpoints in units of $d^{-2}$. The starting metric is fixed by the floor convention. The last two intervals give all possible output signs. For input matrix $M$ and output $N$, bound the squared operator norm by

$$
\operatorname{tr}(M^{-1}J_i^\mathsf{T}N J_i).
$$

This is the squared Frobenius norm after the two changes of metric. For fixed metrics it is convex separately in each of the four scalar arguments, since the product matrix is affine in each separately. The sixteen corners suffice. The inverse is evaluated by its adjugate, retaining a positive determinant in the denominator. Minimize each $f$ separately by clamping $-1/4$ to its interval. When all four coordinates are nonnegative and both endpoint matrices are $100\operatorname{diag}(1,b)$, the scalar estimate also gives $W_i\le0$. This last bound prevents interval losses near the saddle.

Connect the edge weights by a memory variable $j\in\{0,\ldots,5\}$, the number of consecutive preceding non-low steps capped at 5, initialized at 5. A low step resets $j$ to 0, any other step increments it up to 5. Charge $.028$ on a low step or if $j<5$, and an additional $.444$ on a low step with $j=5$. The routine `potentials` starts with zeros. At each state it takes the maximum of zero and, over all outgoing edges, the upper weight plus the charge plus the previous iterate at the successor. It accepts only if this gives a componentwise upper solution, that is, the new values are at most the old. Summation then bounds the sum of weights plus charges by a constant for every finite path.

The $.028$ charges count the union of the six-step intervals **starting** at low steps instead of ending there. The two counts differ by at most five by translation and truncation. Each marked run has at least one $.444$ charge, at the first low of the corresponding cluster. Dropping the last three starts of windows costs only a bounded amount. The double sum of $f$ also stays bounded by telescoping.

Finally split the product of all $m$ derivatives into disjoint four-step windows in each of the four alignments. The initial and final incomplete products contain at most six steps in total per alignment, with uniformly bounded norms. Apply submultiplicativity, take logs and average the four inequalities. Each complete window occurs once with coefficient $1/4$, so the result is at most $\rho m-P+O(1)$. This proves (1).

## 4. Analytic arcs and the weighted integral

An arc is a real parametrization on $[-1,1]$ extending holomorphically to $|t|<4$, with $\|\gamma'(t)\|_*\le r=.001$ throughout the complex disk. For fixed previous coordinate $z$, cover the starting interval $[-1.3,1.3]$ in $x$ by a fixed number of affine arcs. Fix a marking pattern. We cover the eligible parameters on each arc, run by run, keeping the arc condition at each output. A child arc uses a monotone real change of parameter onto a subinterval of its parent's parameters, then applies the dynamics for the run. Only the existence of an eligible orbit in that subinterval is required. New arcs can include ineligible parameters.

At the end, on a single arc, the variation of the final first coordinate is at most $2r$. By one-dimensional change of variables, summing these bounds over arcs bounds the integral of $|\partial_x x_m|$ on the eligible initial parameters. Overlap only increases this estimate. Singletons can be discarded as null sets. All nonconstant parameter changes used here are strictly monotone on the interiors.

### Any run of length $n\ge1$

Subdivide the parameter interval into $\lceil4e^{.77n}\rceil\le5e^{.77n}$ equal pieces, rescaling each affinely back to $[-1,1]$. On a retained piece compare with one eligible real orbit. At any intermediate stage with derivative at most $r$ on the disk, every complex point of the arc is within $5r$ of that real point. The next operator norm is at most

$$
L(x_i)+2a\cdot5r\le L(x_i)e^{.03}
$$

since $L\ge\sqrt b>.54$. For each prefix of length $j\le n$, (4) bounds the derivative after subdivision by $r\,4 e^{.77j}/\lceil4e^{.77n}\rceil\le r$. This proves the derivative condition by induction. Use this estimate on marked runs.

### Unmarked runs

For an unmarked run of length $n$ followed by a marked run, the number of child arcs needed is at most

$$
98(n+11)^2. \tag{5}
$$

Length one follows from the preceding estimate. For $n\ge2$, reset the time index to zero at the start of the run. All $x_0,\ldots,x_{n-1}\ge1/2$. Also $x_n,\ldots,x_{n+4}\ge1/2$ and $x_{n+5}<1/2$, since the window at $n-1$ is unmarked and that at $n$ is marked. In particular $n+5$ exists in the segment. `geometry` propagates the two preceding high steps forward on the graph and the specified six-step future backward. Their intersection has only **30** possible first-coordinate bins at time $n$. Treat each bin separately. Its width is at most $h=.0005$. For a terminal unmarked run without a following mark use every bin in the box. This changes the count by a constant factor only once per segment.

**Boundary interpolation.** In one occupied bin choose a real eligible reference orbit $q_{-1},\dots,q_n$. Write the incoming arc as $(x(t),z(t))$. Solve the recurrence with left boundary $Y_{-1}=z(t)$ and right boundary $Y_n=q_n$ by writing $Y_i=q_i+W_i$. The equations for $0\le i<n$ are

$$
W_i=\frac{bW_{i-1}-W_{i+1}-aW_i^2}{2a q_i},\qquad
W_{-1}=z(t)-q_{-1},\quad W_n=0 .
$$

Here $|W_{-1}|\le5r/\sqrt b<.01$. Since $2a q_i\ge1.4$, the right sides map the closed polydisk of radius $.01$ to itself with contraction constant at most $(1+b+2a\cdot.01)/1.4<1$. Iteration from zero gives holomorphic functions on $|t|<4$, real for real parameters. Summing the absolute-value inequalities gives

$$
\sum_{i=0}^{n-1}|W_i|\le
\frac{.01 b}{1.4(1-.01)-1-b}<.035 .
$$

Backward induction from $W_n=0$ gives $|W_i|\le.28|W_{i-1}|$ since $b/(1.4(1-.01)-.28)<.28$. For another eligible real orbit $\widetilde q$ in the same bin, the exact difference equation has coefficients $a(q_i+\widetilde q_i)\ge1.4$. The analogous sum is bounded by

$$
\sum_{i=0}^{n-1}|\widetilde q_i-q_i|
\le \frac{2rb/\sqrt b+h}{1.4-1-b}<.017.
$$

Let $P_{-1}=0,\ P_0=1$ and $P_{i+1}=2a q_i P_i+bP_{i-1}$. These are the absolute first-coordinate derivatives with fixed previous coordinate, by alternation of signs. Thus $P_{i+1}\ge1.4P_i$, and (3) gives $P_n\le7(1.93)^n$.

Set $H(t)=x(t)-Y_0(t)$. On the disk $|H|\le5r+.01=.015$. At any eligible parameter in this bin we have

$$
|H(t)|\le1.1 h/P_n . \tag{6}
$$

Indeed the two real solutions $\widetilde q$ and $Y$ have the same left boundary. Their absolute differences follow the $P$ recurrence times $|H|$, replacing $2a q_i$ by $a(\widetilde q_i+Y_i)>0$. The sum of the absolute log changes in the coefficients is at most $(.017+.035)/.99<.08$, by the mean value bound for log. In the positive recurrence the resulting growth factor lies between $e^{-.08}P_n$ and $e^{.08}P_n$, by induction using the cumulative changes. The terminal difference is at most $h$ and $e^{.08}<1.1$.

**Clipping a scalar polynomial.** Take the Taylor polynomial $p$ of $H$ at zero through degree $N=\lceil n/2\rceil+5$. On $|t|\le1.02$, Cauchy's coefficient estimates give

$$
|H-p|\le .015\,\frac{.255^{N+1}}{1-.255}\le h/(10P_n)
$$

by $P_n\le7(1.93)^n$ and $.255(1.93)^2<1$. By (6) the real sublevel set $|p|\le1.2h/P_n$ in $[-1,1]$ covers the required parameters. It is covered by at most $N$ closed intervals, by splitting at the zeros of $p'$ or taking one interval for a constant polynomial.

Parametrize each such interval by $t=c+d\cos\theta$, $0\le\theta\le\pi$, with its midpoint $c$ and half-length $d$. Divide this angle interval into $13N$ equal pieces and parametrize each affinely by $v\in[-1,1]$. On $|v|<8$ the imaginary part of $\theta$ has absolute value at most $4\pi/(13N)<1/N$. Hence $|t|\le\cosh(1/N)<1.02$. Moreover

$$
|p(c+d\cos\theta)|\le e^{N|\operatorname{Im}\theta|}\,1.2h/P_n .
$$

To see this, apply the maximum modulus principle to the polynomial $w^N p(c+d(w+w^{-1})/2)$ on the unit disk and use whichever of $e^{i\theta},e^{-i\theta}$ has modulus at most one. The Taylor tail now gives $|H(t(v))|\le3.4h/P_n$ on this larger disk.

**Output control.** On the same disk let $D_i$ be the difference between the actual complex iterate and $Y_i$ in the scalar coordinate. Thus $D_{-1}=0,\ D_0=H$ and

$$
D_{i+1}=-a(2q_i+2W_i+D_i)D_i+bD_{i-1}.
$$

Then $|D_j|\le4h P_j/P_n$ for $0\le j\le n$. For the induction, the factor multiplying $|D_i|$ is at most $2a q_i\exp(2|W_i|+|D_i|)$. As in the comparison proving (6), the bound on $|D_j|$ is $|H|P_j$ times the exponential of the cumulative errors up to $j-1$. By the induction hypothesis and geometric growth of $P_i$, their sum is at most

$$
2\cdot.035+4h\frac{1.4}{1.4-1}<.08,\qquad 3.4 e^{.08}<4 .
$$

Consequently the output stays within star distance

$$
\sqrt{(4h)^2+b(4h/1.4+.01\cdot.28)^2}<4r
$$

of $(q_n,q_{n-1})$ on $|v|<8$. Cauchy's derivative estimate gives the required derivative bound $r$ on $|v|<4$. This proves the arc condition. The count is at most $30\cdot13 N^2\le98(n+11)^2$, proving (5).

### Summing the runs

For each fixed marking pattern multiply the corresponding arc bounds, then discount by $e^{-35P-.066m}$. Every marked run has length at least six except possibly the initial run truncated on the left. At the right boundary the last low step still has its preceding five marks whenever these indices exist.

With $s=.066,\ t=e^{-s}$, the sum over the lengths of one unmarked run is bounded by

$$
G=98\sum_{n\ge1}(n+11)^2 t^n
=98t\left(\frac{1+t}{(1-t)^3}+\frac{22}{(1-t)^2}+\frac{121}{1-t}\right).
$$

Put $v=e^{.77-35\cdot.028-s}<1$. The corresponding bound for a marked run is

$$
J=5 e^{-35\cdot.444} v^6/(1-v).
$$

`constants` verifies $GJ<1$. The sum over all alternating strings of runs is finite by the geometric series. Either type may come first or last. A possible short initial marked run and the larger bin count for a terminal unmarked run give finite factors. Thus for each $m$ the discounted variation summed over all patterns is uniformly bounded. Integrating in $z$ over a fixed bounded interval gives (2).

## 5. Lower endpoint

I used equations (11) and (12) of [Newhouse, Berz, Grote and Makino, *On the Estimation of Topological Entropy on Surfaces*](https://www.bmtdynamics.org/pub/papers/HenonEntExp07/HenonEntExp07.pdf). The geometric input is their Theorem 7.2 and the tower argument in Section 5 of that paper, including Theorem 3.3 and Remark 3.5. A compact invariant set supporting the bound lies in $K$. This part relies on their published geometric result. The checker redoes the spectral estimate.

If $A$ is the printed return matrix and $r_i$ are the times, the tower has $r_i$ levels above $i$, consecutive levels joined by one edge and the last level joined to base $j$ with multiplicity $A_{ij}$. At a positive root of

$$
\det(\operatorname{diag}(X^{r_i})-A)=0
$$

a kernel vector extends to an eigenvector of the tower by multiplying its entry at level $j$ by $X^j$, numbering levels from zero. `calc_tower` finds a rational strictly above the exponential of the claimed lower endpoint where this determinant is negative. Its leading term is $X^{52}$, so there is a larger positive root. This suffices for the lower bound on log spectral radius. Rows are multiplied by positive denominator powers, and fraction-free elimination checks every division. The numerical eigenvalue approximation in the paper is not used.

## 6. Arithmetic and provenance

All numerical decisions use integers and rationals. For $1\le t\le2$, set $w=(t-1)/(t+1)$. `log_fixed` bounds $2\sum_{j=1,3,\ldots,23}w^j/j$ using outward integer rounding at scale $10^{16}$. The tail is positive and at most $3w^{25}$ since $w\le1/3$. Extraction of signed powers of two then gives upper log bounds at scale $10^8$, with the lower bound on $\log 2$ used for negative powers. Exponential lower bounds are positive Taylor sums. For an upper bound after degree $n$, the first omitted term is doubled after checking that subsequent term ratios are at most $1/2$.

The grid and path arrays use 64-bit integers. Grid indices have absolute value at most 3072 and the dyadic denominator is at most 2048. Edge functional products have magnitude below $10^{11}$, and cell identifiers and edge counts are below $10^9$ even allowing all $6144^2$ cells and eight successors each. The scaled weights have magnitude below $2\cdot10^8$, checked before propagation. Fewer than 101 additions with charges below $10^8$ keep path computations well inside the signed range. Matrix products, determinants, analytic constants and logarithm bounds use arbitrary precision Python integers or fractions.

The starting points for this work were [the Banff questions](https://arxiv.org/abs/2312.03907), [Anikushin and Romanov](https://arxiv.org/abs/2503.11150), and the project work of [trnrhx](https://github.com/lefttosolve2/open-math-agents/pull/225739), [minimumnz](https://github.com/lefttosolve2/open-math-agents/pull/229047) and [rough93](https://github.com/lefttosolve2/open-math-agents/pull/242310). In particular those contributions informed the trapping-domain reduction, the saddle benchmark and the use of the published tower data. This is a separate implementation. The grid-intersection estimate, charged four-step calculation, analytic arc bounds and their combination are the basis of the proposed quantitative improvement.
