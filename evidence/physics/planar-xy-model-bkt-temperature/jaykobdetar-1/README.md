# Two bounds on the square-lattice XY transition

For the unit coupling and free exhaustion in the problem, the interval is

\[
 \boxed{\quad \frac{400000}{1251501}\le T_c\le\frac{1000}{1003}\quad}.
\]

The two arguments are independent. The first changes the boundary test in
the trivalent height proof. The second uses a spin-dependent contour and
requires **Theorem 1.1 of the September 24, 2026 preprint** linked below.
It would also suffice to know just the critical lower bound
\(C_{\beta_c}(ne_1)\ge n^{-1/4-o(1)}\). The program checks the numerical
inequalities in both arguments.

I used the asymmetric lattice construction of [#226161](https://github.com/lefttosolve2/open-math-agents/pull/226161)
and the critical-exponent strategy of [#227378](https://github.com/lefttosolve2/open-math-agents/pull/227378).
The prior comparison [#261696](https://github.com/lefttosolve2/open-math-agents/pull/261696)
has endpoints about 0.310797 and 1.024695. The present transfer calculations
use finite rectangles, a tilted rectangle, and a bound on pairs of Fourier aliases.
All verifier code here was written for this submission.

## 1. Lower temperature bound

Put \(X=1.1905691,\ Y=1.9381834\) exactly. Use the transformation in
[van Engelenburg and Lis, Section 5, proof of Theorem 15](https://arxiv.org/abs/2110.09465).
For each square split its bottom and left bonds into parallel couplings
\(X,Y\) each. Separate the common vertex for the two Y bonds, first with
infinite coupling to its original copy, then delete that link. By Ginibre
this only reduces spin correlations. The resulting graph has X on the grid
and two Y bonds in series on each NW-SE diagonal. In the dual height law
the two parallel dual edges contribute a product. After collapsing them
the graph is trivalent with weights on its three incident edges
\[
 W,W,U,\qquad W_j=I_{|j|}(X)/I_0(X),\qquad
 U_j=(I_{|j|}(Y)/I_0(Y))^2 .
\]
Here \(I_n\) is the modified Bessel function. These even weights equal one
at zero and are log concave by the Bessel Turán inequality. The variable
coupling version (explicitly noted in Section 1 of that paper) uses the same zero-divergence
expansion, multiplying each edge current term by its own coupling to its
multiplicity. In the switching identities these factors match on the two
sides, and local bounds for individual bond multiplicities are uniform by
taking the maximum over the two couplings. Thus the argument of their
Theorem 3 and Corollary 10 applies to this periodic assignment, just as
in the asymmetric construction above. In particular absence of an
invariant height Gibbs law implies absence of exponential spin decay on
the modified graph. Equivalently one may use their cut susceptibility,
which would be finite under exponential decay. Auxiliary vertices do not
affect this implication. One can also increase the links to the original
copies to infinity for correlations involving those vertices, mapping
them back a uniformly bounded distance. It suffices to prove the absence
of an invariant height Gibbs law for the displayed weights.

### A cut with the zero ties left unobserved

Use [Lammers, Sections 3 and 5](https://arxiv.org/abs/2012.09687)
through the percolation part of Lemma 5.8. Here are the precise inputs.
For the periodic positive weights with convex even potentials, an invariant
Gibbs measure would have an ergodic component with integrable heights and
positive association (Theorem 5.1 and Corollaries 5.2–5.3). By Lemma 5.7
the mean at a fixed root is an integer. Translate heights so this mean is
zero. Give each edge the sign of the sum of its endpoint heights, using
independent fair signs in ties. At least one sign has no infinite cluster.
Indeed these signs are increasing in the heights and tie variables,
ergodic and positively associated. As in that proof, finite local changes
can force either sign on every edge hitting a finite set, lengths of
heights here being unrestricted. This gives uniqueness of each infinite
cluster by the Burton–Keane argument. The line graph is planar by
trivalence, so the planar noncoexistence result invoked in Lemma 5.8
applies. These inputs use convexity, symmetry and periodicity, **without**
using the excitation inequality. It is the subsequent exploration and
boundary comparison that we change. Reverse heights and signs if necessary
so negative edges do not percolate.

In a large ball reveal the exterior heights. Take the set of nonpositive
vertices reached from nonpositive exterior vertices, walking only between
nonpositive vertices and using a zero-zero edge only if its coin is
negative. Each step uses a negative sign. Condition on this reached set
and its heights, without specifying extra coins on its boundary. The
unreached set contains the root and all its neighbors with probability
tending to one by nonpercolation and local finiteness.

For clarity, conditional on a proposed reached set with fixed heights, the
event that it is internally reached depends only on the exterior and
coins in that set and on its entry edges. The rest of the event requires
exactly that every exit fails. The conditional law in the unreached
region keeps its ordinary internal weights. A boundary edge of type
\(w\in\{W,U\}\), entering a site of height \(t\), has one of these factors.

* From a reached negative height \(a\) the factor is
  \(w_{t-a}{\bf1}_{t\ge1}\).
* From a reached zero it is \(w_t{\bf1}_{t\ge1}+\tfrac12{\bf1}_{t=0}\).
* From a positive exterior height \(a\) it is \(w_{t-a}\).

Only in the second case can the reflection comparison about \(1/2\)
have the wrong sign, and only for \(t=0,1\).

### Summing amplitudes within the cut

Write \(t=1/2+s(m+1/2)\), with \(m\ge0\) integral and \(s=\pm1\).
For a pair of amplitudes \(m,n\) the internal bond factor is
\[
 \tfrac12(F_+(m,n)+s_i s_j F_-(m,n)),\qquad
 F_\pm(m,n)=w_{m-n}\pm w_{m+n+1}.
\]
For either sign write \(f(m)=F(m,0)/F(0,0)\). The decomposition
\[
 F(m,n)=F(0,0) f(m)f(n)+R(m,n)
\]
has nonnegative remainder supported on \(m,n\ge1\).
In fact, let \(m\ge n\ge1,\ r=w_1\). Log concavity gives
\(w_{m-n}\ge w_m/w_n\) and \(w_{m+n+1}\le r^3 w_{m-n}\).
The rank-one term is at most \((1+r)w_m w_n\) for the plus sign and
\(w_m w_n/(1-r)\) for the minus sign. The two required inequalities
follow from \((1+r)r^2\le1,\ r^2\le(1-r)(1-r^3)\), checked for both types.

Compute the unnormalized mean of \(t_{\rm root}-1/2\) in the root
component assuming the root and its neighbors are unreached. Expand the
internal bonds by these choices, fixing the two endpoint amplitudes on
each selected remainder (equivalently expand it into single-entry
matrices). Sum over signs. At a site let \(P(t)\) be the product of its
boundary factors. With an even number of incident minus choices one
gets \(P(m+1)+P(-m)\), and with an odd number one gets the difference.
The root reverses parity and adds the positive factor \(m+1/2\).
It has no boundary factors. All sums can first be restricted to a
common finite amplitude range \(0\le m\le M,\ M\ge4\), then limits taken.
The finite-volume weights have summable tails with finite first moments.

The difference is nonnegative at \(m\ge1\), covering all sites touching
a remainder. At zero this also holds if there is a negative exterior
factor, or if all exterior heights are positive. If there is a positive
exterior factor mixed with zero exits, its ratio at 1 versus 0 is at
least \(1/0.52\), and every zero exit has ratio at least \(2(0.47)\).
There are at most three boundary edges, so the product is favorable.
Here the verifier checks \(0.47<r<0.52\).

It remains to sum over a free amplitude at a site with a nonempty set
\(D\) of zero exits and no other boundary edges. With an odd number of
minus choices on internal edges, its local sum is at least
\[
  -2^{-|D|}+\sum_{m=0}^{4}
    \prod_{e\in D} w^{(e)}_{m+1}
    \prod_{e\notin D} f^{(e)}_{\pm}(m).
\]
The internal edge functions here carry their selected signs. The program
checks all nine labeled cases by rational bounds on the Bessel series,
summing terms through index 28 and bounding the tail by the first
omitted ratio and a geometric series. Every margin exceeds \(10^{-8}\).
This is where the positive terms with \(m\ge1\) compensate for
\(U_1<1/2\). After fixing remainders all remaining sums factor over
sites, so the unnormalized mean is nonnegative.

Consequently the root mean conditional on the exploration is at least
\(1/2\) on events of probability tending to one. Root integrability
implies the same unconditional bound, contradicting zero mean. This
proves the lower endpoint \(1/(X+Y)\).

## 2. Upper temperature bound

Set \(B=1003/1000,\ c=27/200\). We will show that the axial correlation
at B has decay exponent strictly greater than \(1/4\). By monotonicity,
the same upper estimate holds for every lower inverse temperature. This
gives \(\beta_c>B\) by [Theorem 1.1, The critical correlation exponent of
the planar XY model](https://github.com/openai/math/blob/main/preprints/The-critical-correlation-exponent-of-the-planar-XY-model-September-24-2026/paper.pdf).
The normalization there is \(B\cos(\theta_x-\theta_y)\) per undirected
bond. The free-box limit precedes the axial distance limit. Proposition
1.2 there explains the equality of thresholds by the exponential versus
polynomial dichotomy of van Engelenburg and Lis.

### A comparison device for taking the contour cost in expectation

Write \(\chi_q=\cos\sum q_i\theta_i\) for finite integer charge vectors.
With nonnegative coefficients of such terms in the log weight, their
expectations are nonnegative and increasing in every coefficient.
For the first claim use Fourier expansion. For the second, the covariance
is half the expected product of differences on two replicas. Change the
replicas to \(\alpha+\gamma,\alpha-\gamma\) with Haar variables on the
two tori. The differences are products of sines, and expanding
\(\exp(2J\cos(q\alpha)\cos(q\gamma))\) gives a sum of squares with
nonnegative coefficients. This is the [Ginibre argument](https://doi.org/10.1007/BF01646878).
It includes multi-site harmonics. Hence free-exhaustion limits for all
the moments in use exist.

In addition to the B bonds, put strength \(\epsilon>0\) on all translates
and square symmetries of a finite list of nonconstant neutral harmonics.
Use one copy per distinct interaction, with charges identified up to
overall sign. Include every type in the second-order expansion of the B
bonds and Jacobian below, **including the mixed directions before any
symmetrization**. This is finite up to translation since all stencils and
degrees are bounded. The extra interactions increase the desired correlation.
Choose arbitrarily small \(\epsilon\) where all these infinite-volume
moments are continuous in this common strength, possible by monotonicity.
Write their state expectations as \(\langle\cdot\rangle_\epsilon\).

For a small real change \(\sum t_q\chi_q\) on these types, the log
partition ratio can be evaluated by linear interpolation. If the total
change of each coefficient has absolute value at most
\(\eta<\epsilon\), the interpolating moments are between those at
common strengths \(\epsilon-\eta,\epsilon+\eta\). Thus after free
exhaustion the log ratio differs from
\(\sum t_q\langle\chi_q\rangle_\epsilon\) by at most
\(\delta\sum|t_q|\), for any given \(\delta>0\) by choosing \(\eta\)
small. Constant terms are exact. For each fixed separation there are
only finitely many changes. This avoids any assumption of uniform
mixing or differentiability at the original critical point.
As \(\epsilon\downarrow0\), the moments again have limits, denoted by
angle brackets without a subscript. We will bound those limits on
both sides without assuming continuity at zero.

### A local change in the imaginary displacement

For separation \(n\), take disjoint disks of radius \(R=\lfloor n/3\rfloor\)
at 0 and \(ne_1\). On each take
\(\frac14\log(R/\max(r,r_0))\) for distance \(r\le R\), zero outside.
Let \(a\) be the second profile minus the first. Choose the fixed inner
radius \(r_0\) large. Write \(g_i\) for its ordinary gradient in the open
annuli and zero elsewhere. For \(d=1,2\) write
\[
 M_{i,d}=\cos(\theta_{i+e_d}-\theta_i)-\cos(\theta_{i-e_d}-\theta_i),
 \qquad p_i=c\sum_d g_{i,d} M_{i,d}.
\]
In the integral for the expectation of
\(\exp(i(\theta_{ne_1}-\theta_0))\), deform the real torus to
\(\theta_i+i(a_i+p_i)\). Finite boxes have an extra collar beyond the
support. The integral with the complex Jacobian is unchanged by homotopy
of a periodic holomorphic top form, using the straight-line deformation.
At the sources \(p=0\), so the observable costs
\(-\frac12\log R+O(1)\) in log modulus.

Take absolute values. With \(J=Dp\), the real log Jacobian is
\(\frac12\operatorname{tr}J^2+O(1)\).
Indeed the row bounds are \(O(|g_i|)\), supported at distance at most
one. The trace series converges absolutely for large inner radius.
Closed walks of length \(k\) give a bound
\(C^k\sum_i |g_i|^k\) by the arithmetic-geometric mean inequality.
All orders at least three sum to \(O(1)\) because \(\sum |g|^3=O(1)\).

The change to each B bond in the real log integrand is the bond cosine
times B times \(\cosh\) of the displacement difference minus the
original bond term. Keep the quadratic term. Replacing the differences
of \(a\) by the local first derivatives and the neighboring \(g\)'s by
the common \(g_i\) in all quadratic terms has total error \(O(1)\).
Away from the cutoff shells the first-order errors are \(O(r^{-2})\),
multiplied by \(O(r^{-1})\). Fixed-width shells contribute \(O(1)\)
as do the higher Taylor terms. The added neutral interactions change
the real log integrand by at most \(O(\epsilon)\sum |g|^2+O(1)\)
uniformly, since the constant part of the displacement cancels in them.

This leaves a sum of local quadratic forms in \(g\) whose coefficients
are real cosine polynomials. Its coefficient changes meet the
interpolation conditions by taking \(r_0\) large, and their absolute sum
is \(O(\sum |g|^2)\). In expectation the quadratic form is isotropic
by reflections and coordinate exchange. For a gradient in direction 1
write \(u_i=\theta_{i+e_1}-\theta_i,\ v_i=\theta_{i-e_1}-\theta_i\),
\(M_i=M_{i,1},\ F_i=\sin u_i-\sin v_i\), and
\(H_{i,d}=\cos(\theta_{i+e_d}-\theta_i)\).
Twice the log cost per unit squared gradient in the limiting expectation is
\[
 K=\left\langle B H_{0,1}-2Bc M_0^2+
 Bc^2\sum_{d=1}^2 H_{0,d}(M_{e_d}-M_0)^2+
 c^2(F_0^2+2\sin^2 u_0)\right\rangle .
\]
In fact the linear cross term uses
\(\langle H_{0,1}(M_{e_1}-M_0)\rangle=-\langle M_0^2\rangle\)
by translation. In the trace square the diagonal derivative is \(cF_i\)
for unit gradient, and each horizontal pair gives the product
\(c^2\sin^2 u_i\) in each direction.

The squared gradients sum to \((\pi/4)\log R+O(1)\) by radial
integration over both annuli. The error in the lattice sum is bounded
by summing the \(O(r^{-3})\) cell errors and treating the shells separately.
Take the box limit, then let \(n\) grow, then send \(\delta\) and finally
\(\epsilon\) to zero. The resulting upper bound on the limsup log
correlation divided by \(\log n\) is
\[
 -\tfrac12+\tfrac{\pi}{8}K .
\]
Thus \(K<2/\pi\) suffices.

### Turning K into short moment bounds

For the limiting moments write \(A(q)=\langle\chi_q\rangle\).
Integration by parts at 0 gives
\[
 2q_0 A(q)-B\sum_{j\sim0}
 [A(q+e_j-e_0)-A(q-e_j+e_0)]=0
\]
where \(e_j\) now denotes unit charge at site \(j\).
This holds first with an \(O(\epsilon)\) error from the boundedly many
added interactions touching 0, which disappears in the limit.
The verifier expands the formula for K by exact rational Laurent
polynomial arithmetic. It adds this zero times \(-c^2/(2B)\) for
the charges 2 at 0 and either -2 at the right neighbor or -1 on
each horizontal neighbor. This reduces the loss from estimating signed
terms separately. Translation, square symmetries and overall sign
reduce the result to a constant and 19 moments.

For a negative coefficient use the unperturbed free moment on a finite
rectangle as lower bound by monotonicity. For a positive coefficient,
pin all sites in an outer collar to angle zero using positive fields
tending to infinity. Choose a collar wider than all interactions, take
the box limit and then let \(\epsilon\) tend to zero. This gives an
upper bound by the ordinary finite rectangle with every exterior nearest
neighbor fixed at zero. Adding a field \(t\cos(8\theta)\) everywhere
inside and sending \(t\) to infinity increases the moment again and
gives the eight-angle clock integral. These comparisons are in the
required directions for every charge used.

### Clock quadrature on the free rectangle

The free rectangle has \(8\cdot28\) sites. For its lower estimates use
11 angles per site with the following one-sided error. Expand every
ordinary bond in integer Fourier modes, all coefficients nonnegative.
Use the exponential character for charge \(q\), whose mean is real by
reflection. The ordinary integral selects zero net frequency at every
site, including the insertion. The clock average selects multiples of
11. Its partition function is at least the continuous one. Hence the
clock moment exceeds the desired moment by at most the extra numerator
weight divided by the clock partition function. Since the total
frequency is zero, every extra term has at least two distinct sites with
nonzero multiples. Sum an upper bound over unordered pairs, allowing
clock frequencies anywhere else.

For a site with charge \(a\) put
\[
 D_k(a)=\sum_{j\in\mathbb Z,\ j\ne0}
 I_{|11j-a|}(kB)/I_0(kB).
\]
For a nonadjacent pair the penalty is at most \(D_4(a)D_4(b)\).
Indeed average over clock spins elsewhere, leaving two independent
local fields of lengths at most \(4B\). Take absolute values of the
specified Fourier terms at the pair. The ratios \(I_m(t)/I_0(t)\)
increase with \(t\) by single-site Ginibre. For the denominator one
can use the hybrid partition function with the marked pair integrated
continuously and the rest on the grid, since the full grid only adds
nonnegative Fourier terms. This comparison of denominators is made
**after** averaging the other spins.

For an adjacent pair expand the mutual bond separately. The two remaining
fields have lengths at most \(3B\). In the hybrid denominator the mutual
bond is at least \(e^{-B}\), giving the pair bound
\[
 3\sum_{\ell\in\mathbb Z} I_{|\ell|}(B)D_3(a+\ell)D_3(b-\ell),
 \qquad e^B<3 .
\]
The program overcounts all nonadjacent pairs by half the square of the
single-site sum, and uses at most twice the site count for unmarked
edges, four per marked site for singly marked edges, and all marked
pairs for the rest. The series use rational bounds as before. The
inequality \(I_j(t)/I_0(t)\le (t/2)^j/j!\) follows term by term.
It bounds the two tails starting at order 48 by four times the first
factorial bound. For \(|\ell|\ge25\) use the same argument with
\(I_0(B)<3\) and \(D_3(a)\le e^{3B}<27\). Upward rounding to multiples
of \(10^{-18}\) limits integer sizes.

### Finite transfer products and arithmetic

Every clock bond uses \(h(s)=\exp(B\cos(2\pi s/m))\), indices modulo m.

* For the three principal upper moments use the wired tilted rectangle
  \(|u|\le32,\ 0\le v<16\), where \(u=x+y,\ v=x-y\) have equal parity.
  Each layer has eight spins. From even to odd, new spin \(j\) couples
  to old \(j,j+1\), with missing neighbors replaced by fixed spins.
  Also the old spin 0 has a fixed neighbor. Reverse rows for odd to even.
  The start layer receives two fixed neighbors per site from the omitted
  preceding layer. Transfer to layer 0 from each side. At fixed central
  layer the two half sums are equal and independent in the product.
  Call the half sum \(y\) and its versions with a unit complex spin
  inserted at \(v=7,9\) on the penultimate layer \(g,f\).
  With \(z\) the central spin at \(v=8\), the numerators are the real
  parts of the sums of \(yg\bar z,\ \bar g f,\ gf\bar z^2\).
  Divide by the sum of \(y^2\). These three sites on consecutive layers
  lie on a straight nearest-neighbor path in the original grid.
* The other wired moments use an 8 by 32 ordinary rectangle. For both
  ordinary rectangles form the half sum \(A\) through the central column
  with its vertical factor \(V\) included. Each step acts by the horizontal
  bond matrix separately on each row, then multiplies by \(V\). A single
  central column has weights proportional to \(A\,{\rm step}(A)/V\).
  To retain three sites on each of two consecutive central columns, apply
  the horizontal matrices only on the other five rows, contract these
  rows, and multiply by the remaining three bonds. This gives all
  required one-column and two-column marginals.
* For the free rectangle, global rotation lets us keep the first active
  angle at zero. To transfer that angle change the origin to the second
  active angle and back. At the two-column join, sum over the relative
  origin of the second column, rotating all its angles accordingly.
  All discarded global factors cancel.

Clock constants use 60-decimal mpmath intervals and an absolute error
check of \(10^{-15}\) against each binary64 value. The rest uses
ordinary IEEE binary64, allowing **\(10^{-6}\) absolute error per
moment**. Here is a conservative error count. Nonnegative matrix
products have inner dimension at most 11 in a transfer. There are fewer
than 1000 such small dot products or pointwise factor multiplications
along any term, counting both halves together. Each inherits previous
relative errors by weighted averaging before multiplication by a bond,
whose relative error is below \(3\cdot10^{-15}\). The bound
\(\gamma_k=k2^{-53}/(1-k2^{-53})\) for a sum/product path therefore
gives less than \(10^{-10}\) relative error before large reductions,
even counting 50 operations per small product. Common power-of-two
rescales cancel and each normalized transfer has minimum above \(2^{-200}\)
and maximum at most one. With fewer than 20 bond factors between such
rescales, bounded between 0.35 and 3, intermediate products and final
positive norms are far from overflow or underflow. Tiny trigonometric
components may equally be treated with absolute error \(10^{-15}\).

The longest large dot product or reduction has fewer than \(2\cdot10^7\)
terms. Even charging \(2\) operations per term gives
\(\gamma_{40000000}<4.5\cdot10^{-9}\) and there are at most four
such reductions on a path. In signed final sums the same allowance
applies to the sum of absolute terms. For each tilted mark the transfer
uses \(1+\cos\) or \(1+\sin\) before subtracting the unmarked value, so
the absolute error before reduction is below \(10^{-9} y\) per component,
including the input mark error. The exact mark has modulus at most y.
The absolute scales for the final real products are therefore bounded
by \(4y^2\), or by the corresponding positive marginal weight for
ordinary rectangles. These bounds, including division by the positive
normalizers, are within the stated allowance.

The final signed sum and all allowances use fractions. The total upper
cost is below \(0.636221<226/355<2/\pi\) using \(\pi<355/113\).
This proves the stated upper endpoint with the critical-exponent
input above. Neither endpoint asserts an exact transition temperature.
