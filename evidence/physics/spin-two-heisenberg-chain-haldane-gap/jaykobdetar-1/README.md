# A variational bound on the spin-2 Heisenberg gap

For the even periodic spin-2 chain with nearest-neighbor coupling 1,
I obtain

$$
0 \le \liminf_{L\to\infty,\ L\ {\rm even}}\Delta(L) \le 0.2609 .
$$

The upper bound actually holds for the limsup. The calculation leaves
open whether the gap is positive. The lower bound follows from the
ordering of distinct eigenvalues.

**What changes in this calculation.** In addition to the first, third
and fifth spectral moments and the two static structure factors, I use
stationarity of oriented three-spin observables. This adds exactly
zero ground-state expectation but changes the bottom eigenvalues of the
local operator. I include all the indicated translated differences of
symmetrized products of two exchanges through span six, including those
asymmetric about their supports. I use a 625-dimensional virtual spin
space to bound the energy, and a separate integer calculation to check
the angular momentum formulas.

I learned the staggered-spin / spatial moment approach from the work
on [#241030](https://github.com/lefttosolve2/open-math-agents/pull/241030)
and [#252828](https://github.com/lefttosolve2/open-math-agents/pull/252828).
After beginning this calculation I saw the project desk note 2414310 by
sturdy4days reporting 0.28 using a quintic, the uniform constraint and
a virtual potential. I use that benchmark here. The tensors, cluster
search, spectral-moment implementation and verification code here were
produced independently. No previous numerical certificate is assumed.

## 1. The two inequalities to compare

Write $h_{ij}=\mathbf S_i\cdot\mathbf S_j$, $H=\sum_i h_{i,i+1}$,
$g_r=(-1)^r\langle h_{0r}\rangle$ and $t=g_1$. Thus $g_0=6$
and $E_0/L=-t$. Start on finite even rings with their normalized ground
expectations. These are translation, reflection and rotation invariant.

For completeness, the ground state is a unique singlet. In total
magnetic number zero, a sign change by $(-1)^{\sum_{i\ {\rm odd}}(2-m_i)}$
makes all off-diagonal entries nonpositive. The allowed nearest-neighbor
unit transfers connect all configurations with this total (view $2-m_i$
as occupations of capacity four). Perron–Frobenius gives simplicity and
strict positivity after the sign change. A product of nearest-neighbor
spin singlets has nonnegative coefficients up to a global sign in the same
basis, so the eigenvector overlaps a singlet. It must itself be one by
rotation invariance and simplicity. Every total spin here is integral
and has a zero magnetic component, so this proves the claim on the full
space as well.

Pass to a sequence along which the gaps tend to their limsup and then a
subsequence along which all local expectations converge, using compactness
and a diagonal argument. Use the same notation for the limits. Section 3
gives $t\ge t_* = 4.76124770$ along **every** such sequence.

### Spectral inequality

Suppose the limsup exceeds $b=0.2609$, so every sufficiently
late ring on the sequence has gap at least $b$. For fixed $K$ let
$A=\sum_{i=0}^{K-1}(-1)^i\mathbf S_i$, and take as trial vectors the
three components of $A|0\rangle$, all orthogonal to the ground state.
Use the sum of their spectral measures of $H-E_0$, divided by $K$.
Write $m_s(K)$ for its moments. For a scalar $a$, cubic coefficient $d$
and quintic coefficient $e$ computed in `polynomials`, set
$P(x)=ax+dx^3+ex^5$. The exact rational coefficients impose
$P(b)=P(T)=1,\ P'(T)=0$, with $T=6.899381$.
In fact, putting $y=x/T$,

$$
P(x)-1=(y-1)^2\big[(aT-3/2)(y^3+2y^2)+(aT-2)y-1\big].
$$

The bracket vanishes at $b/T$ and is strictly increasing on $y\ge0$
since $aT>2$. Thus on every such ring

$$
m_0(K)\le a m_1(K)+d m_3(K)+e m_5(K).
$$

For odd $s$, the moment equals the expectation of
$\sum_\alpha [A^\alpha,\operatorname{ad}_H^s A^\alpha]/(2K)$ by the
eigenvector identity, with $\operatorname{ad}_H X=[H,X]$. Take the ring
limit **first**, then let $K\to\infty$.
For the limit $M_s$ of each odd moment, write $F_s(n)$ for the half
double commutator just displayed without division by $K$ on an **open**
chain of $n$ sites, with both $A$ and $H$ restricted to that chain. Then

$$
M_s=\langle C_s\rangle,\qquad
C_s=F_s(s+1)-\tfrac12\big(F_s(s)_{\rm left}+F_s(s)_{\rm right}\big).
$$

Indeed, expand into a starting site, $s$ bonds and a final site.
Nonzero commutators require each new bond to intersect the current
support, and the final site to meet it. The whole word thus lies on
an interval of length $r\le s+1$. Its two staggered signs make its
coefficient translation independent. There are $n-r+1$ translates
inside $F_s(n)$ when positive, so the difference retains one copy in
expectation. In the original double commutator, bonds crossing the
ends of the $K$-window affect only $O_s(1)$ words, each uniformly
bounded. This proves the formula. Directly $C_1=-4h_{01}$ by the
spin commutation relations, so $M_1=4t$.

### Spatial inequality

There is a positive measure $\nu$ on $[-1,1]$ with
$g_r=\int x^{r-1}\,d\nu(x)$ for $r\ge1$. Here are details of the
reflection argument so the shift by one and the signs are explicit.

Split an even ring at two opposite bonds including $(0,1)$. Reflect
the positive half into the other half and apply spin time reversal,
an antilinear multiplicative map $\theta$ taking $S_i^\alpha$ to
$-S_{1-i}^\alpha$. Then
$H=H_++\theta H_+-\sum X\theta X$ where the $X$ are positive-half
spin components at the cuts. The closed cone generated by $Y\theta Y$
is closed under products. The power series for the cross interactions
and the product formula show $e^{-\beta H}$ belongs to it for
$\beta\ge0$. The trace of any element of this cone is nonnegative by
factorization into a trace and its conjugate. Multiplying by $Y\theta Y$
and passing to zero temperature therefore gives reflection positivity.
Taking linear combinations of $(-1)^j S_{j+1}^\alpha$ and summing over
components gives positive semidefiniteness of $(g_{j+k+1})_{j,k\ge0}$
in the limit. The Hamburger moment theorem gives the measure. All even
moments are bounded by 6, excluding mass outside $[-1,1]$.

The zeroth spectral moment is
$6+2\sum_{r=1}^{K-1}(1-r/K)g_r$. Hence, in the stated order of limits,

$$
D=\lim_K m_0(K)=6+2\int\frac{d\nu(x)}{1-x},\qquad
\int\frac{d\nu(x)}{1+x}\le 3.
$$

The second inequality uses the nonnegative norm for the **uniform**
spin sum, which replaces $g_r$ by $(-1)^r g_r$. For the kernel
$\sum_{r=1}^{K-1}(1-r/K)x^{r-1}$ the nonnegative half follows by
monotone convergence and the negative half by bounded convergence
(the alternating partial sums are bounded by 1, including the Cesàro
limit at $-1$). Apply the same argument to $-x$ for the second
inequality. Finiteness at $+1$ follows from the spectral inequality.

For $v=(1,x,x^2,x^3,x^4)^t$ the program builds $Q=4RR^t/\|R^t
\mathbf 1\|^2$ from an integer factor `FACTOR`. Put
$\beta=v(-1)^t Qv(-1)/2$. Exact division in `polynomials` gives

$$
2(1+x)+\beta(1-x)-(1-x^2)\sum_{r=1}^7 c_r x^{r-1}=v^t Qv.
$$

Dividing by $1-x^2$ and integrating yields the quantity to compare

$$
6-3\beta+\sum_{r=1}^7 c_rg_r\ \le\ D\ \le\
4at+d\langle C_3\rangle+e\langle C_5\rangle. \tag{1}
$$

### Local contradiction

`orders` constructs an eight-site real self-adjoint scalar operator
$K_8$ whose expectation is

$$
6-3\beta+\sum_{r=1}^7 c_rg_r-4at-d\langle C_3\rangle
-e\langle C_5\rangle-\mu(t-t_*),\qquad\mu>0. \tag{2}
$$

The computation verifies $K_8\succ0$ by the procedure below. This
contradicts (1) since $t\ge t_*$. There is no estimate of convergence
with ring size.

In detail, index the eight sites by 0 through 7.

* Distribute the exact coefficients of $g_r$ in (2) over reflection
  pairs of $(-1)^r h_{i,i+r}$, including the modifications for $r=1$.
  `orders` corrects the outermost pair to obtain the required sum exactly.
  Average $C_3,C_5$ over all their allowed positions.
* Differences of translates of $h_{01}^3$ have expectation zero.
  Also consider any two pairs $p,q$ (possibly equal or overlapping)
  in a window of length at most six. Form $(h_p h_q+h_q h_p)/2$,
  and take the difference between consecutive positions of this
  operator, averaging with the reflection of the entire difference.
  These terms also have zero expectation. The loops use the minimal
  window and one representative per reflection orbit.
* For $l=4,5,6$, $1\le i\le\lfloor(l-2)/2\rfloor$, take
  $[h_{k,k+i},h_{k+i,k+l-1}]$, subtract its counterpart with $i$
  replaced by $l-1-i$, and average over positions $k=1,\ldots,7-l$.
  Write $W$ for a real linear combination of these skew matrices, with
  the factor $1/2$ in `orders` included. Add $[H_8,W]$ for the **open**
  eight-site Hamiltonian. This is the full-ring commutator since $W$
  is supported on sites 1 through 6. Its expectation is exactly zero in
  every sufficiently large ground state by stationarity.

All coefficients determining (2), including the normalization of the
Gram matrix and the signs and sums above, are rational. None of the
translation or stationarity identities depend on optimizing well.

## 2. Angular momentum implementation

Use standard addition of angular momenta in a real coupled basis.
A path starts at 0 and appends spin 2 repeatedly, with
$|a-2|\le k\le a+2$ for each step $a\to k$. The paths ending in $j$
index the multiplicity space for total spin $j$. A rotational scalar is
a matrix there tensored with the identity on spin $j$. The verifier
counts all $5^8$ states with multiplicity $2j+1$. The largest scalar
block has dimension 5620.

Write $s(j)=j(j+1)$. For a two-step path $a,k,b$, exchange on
the two added spins is tridiagonal in $k$, with diagonal (zero for $k=0$)

$$
\frac{[s(k)+6-s(a)][s(b)-s(k)-6]}{4s(k)}
$$

and positive entry between $k-1$ and $k$ of square

$$
\frac{[(a+3)^2-k^2][k^2-(a-2)^2][(b+3)^2-k^2][k^2-(b-2)^2]}
 {16k^2(4k^2-1)}.
$$

These formulas are symmetric in $a,b$. The swap has eigenvalue
$(-1)^J$ in pair spin $J=0,\ldots,4$ by symmetry of the coupling.
Equivalently its matrix is $I-2(P_{-5}+P_0)$, where the projectors on
exchange eigenvalues are computed by interpolation on $-6,-5,-3,0,4$.
`local` uses rational matrix arithmetic for this. Conjugating by a
diagonal matrix whose successive ratios are the positive subdiagonals
makes the subdiagonal 1 and the superdiagonal rational. Conjugate
back only at the end. `grouped` lists paths identical outside the
variable intermediate spin, in increasing order of that spin.

### Independent integer checks of the elements

For spin $a$ take basis $e_r=(J^-)^r e_0/r!$ of squared norm
$\binom{2a}r$. Thus $J^-e_r=(r+1)e_{r+1}$,
$J^+e_r=(2a-r+1)e_{r-1}$ with vanishing boundary actions.
The top vector of spin $k$ from $a,2$ has deficiency $d=a+2-k$.
Use coefficients proportional to

$$
\frac{(-1)^r\binom dr}{\binom{2a}r\binom4{d-r}}
$$

at $(r,d-r)$. This gives zero under total raising by cancellation
of consecutive terms. Clear denominators with a positive factor.
`couple` generates the other weights by total lowering divided
by the step number. Their squared norms have the same common scale
relative to the spin-$k$ convention. Thus the construction can be
iterated, normalizing only when taking matrix elements.

`check_pair` does this twice up to spin $b$, acts on the last two
sites by $2h=2S^zS^z+S^+S^-+S^-S^+$, and checks **every** entry
against the tridiagonal formula including sign, using integer scalar
products and rational squares. It is called for every path type used,
including the virtual-spin transitions of Section 3. `check_z` checks
the following single-site elements in the same convention.

### Computing the odd moments

Take the $z$ component of the last spin added. On the same spin $j>0$
at magnetic number $j$, its matrix element for preceding spin $a$ is
$[s(j)+6-s(a)]/[2(j+1)]$. Between $j$ and $k=j+1$ at magnetic
number zero it is negative with square

$$
\frac{[(a+3)^2-k^2][k^2-(a-2)^2]}{4(4k^2-1)} .
$$

`element` drops this common minus sign on each off-diagonal block.
It cancels since each contribution is quadratic in that block.
Use adjacent swaps to move the vector operator to every site, keeping
a common choice of phase, and build the staggered sum $A_{jk}$.
The odd commutator $B_{jk}$ is computed by iterating
$X\mapsto H_j X-XH_k$ in each block.

Here is the normalization in `full`. A spin vector only connects
$j$ to $j,j\pm1$ and has no spin-zero to spin-zero term. By the
spin-one Clebsch–Gordan coefficients (Wigner–Eckart theorem), the
$z$ component at magnetic number $m$ scales from the above choices by
$m/j$ on the diagonal, or by $\sqrt{k^2-m^2}/k$ between $j$ and
$k=j+1$. The same holds after commutation with a scalar. For the
scalar sum over components we can take the trace over magnetic
numbers divided by $2j+1$, using three times the $z$ contribution by
rotation symmetry. Averaging these squared factors and multiplying
by three gives respectively $f=(j+1)/j$ and $f=(2k+1)/k$ in
output block $j$. In output block $k$ the latter is multiplied by
$(2j+1)/(2k+1)$. Since $A$ is self-adjoint and $B$ is skew,
the contribution to $F_s$ in block $j$ is
$-f(B_{jk}A_{jk}^t+A_{jk}B_{jk}^t)/2$. The contribution to the
other block uses the positive sign, transposed inputs and the
indicated dimension ratio. A diagonal block is counted only once.

`enlarge` embeds prefix operators by direct sum over the remaining
path. The enumeration recursively sorts first by the penultimate
spin, making those blocks consecutive. Conjugating by adjacent swaps
from right to left shifts a prefix right by one site. This gives
the two embeddings in `connected` and implements the subtraction
in Section 1.

## 3. Energy bound with a virtual potential

This part uses only integers and `Fraction`, including the products of
NumPy object arrays. Put $q=10^{14}$. The virtual space has spin
multiplicities `DIM`, indexed from zero. Divide the supplied integers by
$q$ to give the real matrices $A_{ik}$ (current virtual spin $i$, next
spin $k$) and symmetric potentials $X_i$. The row $A_i$ concatenates
blocks for $k$ coupling with spin 2 to $i$, in increasing order.

To emit a spin, an input spin-$i$ vector is isometrically embedded in
spin $k$ times spin 2 by the Clebsch–Gordan map, using $A_{ik}^t$
on the multiplicities. Use the exact normalized rows
$W_i=(A_i A_i^t)^{-1/2} A_i$ in this prescription. Different input
spins have orthogonal images, so $W_i W_i^t=I$ gives an isometry.
Two emissions, ordered from the remaining virtual spin backwards,
couple $j,2,2$ via $k$ to $i$. Thus the exchange matrix from Section 2
acts on the intermediate $k$ index. For a set of rows $U$ define

$$
\Phi_U(X)_i=\sum_k U_{ik} X_k U_{ik}^t,\qquad
E(U)_i=\sum_{j,k,r} h^{ij}_{kr}
 (U_{ik}U_{kj})(U_{ir}U_{rj})^t .
$$

We certify on **every** multiplicity space

$$
E(W)+\Phi_W(X)-X\ \preceq\ -t_* I . \tag{3}
$$

To see why this suffices, start with any normalized virtual state and
emit $L$ physical spins, tracing out the final virtual space. At each
of the first $L-1$ steps, the next two spins have exchange expectation
given by $E(W)$ on the incoming state. Later emissions preserve it by
isometry. The potential difference in (3) telescopes. The sum of all
internal exchanges is at most $-(L-1)t_*+2\|X\|$. Closing the ring
adds at most 6. The variational principle, valid also for mixed states,
now gives the desired limit without any assumption on a transfer
spectrum.

Here are details of `verify_energy`. Bound
$\epsilon=\max_i\|A_i A_i^t-I\|_\infty<1/10$ in absolute row-sum
norm. This bounds the spectral defect too. The singular values show
$\|W-A\|\le\epsilon$ and $\|A\|\le v=1+\epsilon$ on the actual
emission maps. The two-step difference is at most $(1+v)\epsilon$.
`pair_integer` floors each interaction entry times $q$ by integer
division or integer square root. Since each block has size at most 5,
the exchange error is at most $5/q$. Compute
$E(A)+\Phi_A(X)-X$ with this floored exchange exactly, in units
of $q^{-5}$. Gershgorin gives an upper bound on every block. To get
(3), add at most

$$
5v^4/q+6(1+v^2)(1+v)\epsilon+(1+v)\epsilon\max_i\|X_i\|_\infty
$$

using the two-step difference for the exchange and the one-step
difference for the potential. The code compares the result with
$-t_*$ by exact rationals.

## 4. How the full block fits in memory

`layer_terms` groups the scalar summands by cyclic shift through
0, 1 or 2 sites. Apart from three long pairs, each can be formed on
sites 0 through 5 and shifted into place. A skew summand always starts
in the six-site prefix and shifts once. The pairs $(0,6),(1,7)$
are $(5,7)$ shifted once and twice, and $(0,7)$ is $(6,7)$ shifted
once. `puttail` uses the last swap to form $(5,7)$.

Form the three layers in `small_layers`, separating symmetric terms
from the skew matrix before combining them. In each final spin sector,
embed the prefix blocks by direct sum, add the tail, and shift the
running matrix one site between successive additions in order 2, 1, 0.
One cyclic shift is conjugation by the swaps at indices 6 down to 0,
first acting on rows and then on columns. This moves site 7 to site 0.
Finally split the assembled matrix into its symmetric part and $W$.
Add $H_8 W+(H_8 W)^t=[H_8,W]$. `matrix_test` takes the symmetric
part again and checks a factorization after subtracting $I/32$.

## 5. Error budget for the block test

All the integer and rational parts above are exact. For the remaining
real array operations I use the usual IEEE arithmetic model with
round-to-nearest and ordinary dot products (FMA is fine). The code
checks 52 stored fraction bits for double and at least 63 for
`longdouble`. Write $u=2^{-53}$ and $u_\ell=2^{-64}$. Use
$\gamma_r=ru/(1-ru)$, with the corresponding unit roundoff.
The elementary dot-product bound used below is

$$
|\operatorname{fl}(AB)-AB|\le\gamma_{2k}|A||B|
$$

entrywise for inner dimension $k$. It follows by expanding the
products and sums with relative errors, with at most $2k$ rounding
factors on each term. In particular the Frobenius error is at most
$\gamma_{2k}\|A\|_F\|B\|_F$. On one side one can use the spectral
norm of the entrywise absolute matrix. For example, a block diagonal
orthogonal map with blocks of order at most five has absolute-matrix
norm at most $\sqrt5$. All bounds below are rounded up. The numbers
are far from overflow. Additive errors below $10^{-300}$ per operation
from underflow, even allowing flushing on double, are harmless in the
displayed margins (fewer than $10^{16}$ operations, amplification below
$10^{40}$ by the norm bounds below).

### Small commutator calculation

* `fixed`, `scaled_root` form multiples of $2^{-60}$ using exact
  integer division and square roots. Each conversion misses by at most
  $2^{-60}$ in absolute value. Numerators have magnitude below $2^{63}$.
  Exchanges and swaps are in blocks of order at most five. Thus each
  extended-precision matrix misses by at most $5\cdot2^{-60}$ in
  spectral norm. A one-sided swap costs at most $8\cdot10^{-18}$
  times the current Frobenius norm including this data error, by
  $\gamma_{10}$ and the absolute-matrix bound above.
* In `full` each dimension is at most 295 and $n\le6$. A single
  exact spin-component block has norm at most 2. The initial matrices
  are diagonal or partial matchings, so have Frobenius error below
  $2\cdot10^{-17}$. There are at most ten one-sided swaps and six
  summands. Thus the staggered block has norm at most 12, computed
  Frobenius norm below 210 and Frobenius error below $2\cdot10^{-13}$.
* The open Hamiltonian has norm at most 30. The sum of at most five
  computed exchanges misses by less than $10^{-15}$ in spectral
  norm, using the block bounds and the row and column sums (at most
  15 nonzeros per row or column of magnitude at most 6 before summing
  coincident entries). Its entrywise absolute matrix has norm below
  91. In each of the five or fewer commutations we can therefore take

$$
N_r=210\cdot61^r,\qquad
E_0=2\cdot10^{-13},\qquad
E_{r+1}=60E_r+2\cdot10^{-14}N_r
$$

  for computed Frobenius norm and Frobenius error respectively, since
  $\gamma_{590}(u_\ell)<3.3\cdot10^{-17}$ and there are two products
  and a subtraction. The $E_r$ here denote numerical errors only.
* The final product with $A$ has error at most
  $12 E_s + 2\cdot10^{-13}N_s + 4\cdot10^{-17}N_s\cdot210$.
  This is less than 0.043 for $s=5$, or 0.000012 for $s=3$.
  There are at most three incoming blocks with $f\le3$ (including
  the factor for the opposite direction). The sum of the errors of
  symmetrization, $f/2$ conversion, scaling and addition is bounded
  by $10^{-16}N_s\cdot210$, by the same scalar rounding bounds.
  Thus the extended-precision $F_s(n)$ has Frobenius error at most
  0.5 or 0.00015 respectively.
* Before converting each such block to double, the program checks
  its sum of squares is below $2^{60}$. Hence use $1.1\cdot10^9$
  as a norm bound even allowing summation error. Embedding is by direct
  sum and preserves the maximum spectral error. In forming $C_s$,
  the cast, subtractions and at most ten one-sided swaps in dimension
  at most 295 contribute less than 0.002 additional spectral error.
  Indeed each double swap costs at most $4\cdot10^{-15}$ times input
  Frobenius norm (including the rounded swap entries), and this norm
  for the shifted direct sum is below $2\cdot10^{10}$.

Regard the resulting symmetrized $C_s$ as the new exact inputs to the
following computation. Replacing the true moments by these inputs
changes the final operator by at most
$0.0025(2\cdot0.5+0.002)+0.2(2\cdot0.00015+0.002)<0.0031$.
Here the translations are averaged, and the program checks the
coefficient bounds. This error is in a symmetric part, so it is
**not** amplified by the skew commutator. The calculation below also
allows symmetrizing the raw computed moments at the small-layer sum
instead of before exact translations, since transpose commutes with
orthogonal conjugation.

### Assembly in double precision

Here are more details bounding the accumulation of smaller errors.

1. In dimension at most 295, the Frobenius error in a pair matrix
   is below $5\cdot10^{-12}$ by at most eight one-sided swaps,
   initial block error below $4\cdot10^{-15}$ in spectral norm, and
   Frobenius norm below 104. Products of two pairs have Frobenius
   error below $1.2\cdot10^{-9}$ by the dot bound with
   $\gamma_{590}<6.6\cdot10^{-14}$ and propagation through factors
   of norm 6. A cube has error below $2\cdot10^{-8}$ by one more
   multiplication (intermediate Frobenius norm below 620). The
   additional shifts of the three-moment difference in `small_layers`
   cost less than $10^{-8}$ per unweighted matrix by the swap
   estimate, dimension and checked sum-of-squares bound $4096^2$.
   The fifth-moment difference needs no such shift.
2. The sum of absolute weights times individual norm bounds for
   non-moment terms is checked below 150000. The factors used are
   1, 6, 36, 216 and 72 for identity, pair, symmetrized product,
   cube and skew difference. The two moment terms add less than
   4000 using the further checks of squared Frobenius norms and
   $|d|,|e|$ above. These sum-of-squares tests have relative
   summation error below $10^{-9}$ by the scalar product bound.
   Thus even 200000 suffices for the absolute sum in spectral
   norm. For product terms the sum of absolute coefficients is
   below $150000/36$, for cubes below $150000/216$, and for skew
   terms below 40. The matrix errors of item 1, including two
   products for skew differences, consequently contribute less than
   $2.1\cdot10^{-5}$ in total. Using $\gamma_{520}$ on the weighted
   sums (fewer than 500 terms, including conversions of exact rational
   weights, products by scalars and symmetrizations) costs less than
   $10^{-6}$ per layer by the Frobenius bound $18\cdot200000$.
3. Direct sums again preserve the maximum spectral error. There are
   at most 28 one-sided swaps of the full running matrix plus two per
   tail. With dimension at most 5620 the Frobenius norm stays below
   $1.6\cdot10^7$ by item 2 and orthogonality. Using the same
   $4\cdot10^{-15}$ bound on each swap and allowing another 30
   elementary roundings for tail conversion, addition and splitting,
   the further error is below $4\cdot10^{-6}$. The combined error up
   to the symmetric/skew split is below $5\cdot10^{-5}$ in spectral
   norm, including all three small layers.
4. Applying $I$ on the symmetric part and the commutator on the
   skew part amplifies this bound by at most $1+2\cdot42=85$.
   Rounding in the seven left applications of nearest-neighbor
   exchange, addition to the transpose, final symmetrization and shift
   is below $5\cdot10^{-5}$ more. For example each exchange application
   costs less than $3\cdot10^{-14}$ times input Frobenius norm by
   $\gamma_{10}$, the block-size bound and exchange norm 6.
   The remaining additions use at most 20 roundings on total
   Frobenius scale below $2\cdot10^9$.

Thus even **0.01** covers both the initial moment errors and
the full subsequent assembly error in spectral norm.

### Residual test

Write $D$ for the computed shifted block. The factor supplied by
`np.linalg.cholesky` need not have an assumed accuracy. The program
checks finiteness, $\max |D_{ij}|<2^{17}$, $\sum L_{ij}^2<2^{28}$
and $\max|\operatorname{fl}(LL^t-D)_{ij}|<2^{-23}$. Thus
$\|L\|_F^2<2^{29}$ including rounding of the sum (fewer than
$5621^2$ summands). For exact products of the stored numbers

$$
\|LL^t-D\|_2\le\gamma_{11240}2^{29}
   +5620\,(2^{-23}/(1-u))+10^{-200}<0.002 .
$$

Since $LL^t$ is positive semidefinite and $0.01+0.002<1/32$,
the strict positivity required by (2) follows in every sector.

## Reproduction

Run `python3 -I -B run.py` with NumPy on x86-64 Linux. The costly steps
are constructing the shifted matrices and checking their products,
one total-spin block at a time. Allow about a minute or two on one
CPU and about 1 GiB of memory. The last line is the exact JSON
enclosure. The numerical search is unnecessary to reproduce it.

I used Codex (GPT-6), Python, SciPy, NumPy and Clarabel for the offline
search. I varied the isometric tensor by normalized rows, solved the
invariant transfer and potential equations on spin multiplicities,
and expanded the virtual spins and multiplicities. For the local
inequality I optimized projected semidefinite constraints, adding
violating eigenvectors from the full blocks and retaining scalar cuts.
I then imposed the exact tangency and Gram normalization and adjusted
the energy multiplier to preserve the nearest-neighbor coefficient
as closely as possible. All solver results enter only as candidate
numbers checked from scratch. The angular momentum conventions use
standard Clebsch–Gordan theory and the Wigner–Eckart theorem (see e.g.
W. R. Johnson, [Angular Momentum](https://www3.nd.edu/~johnson/Class01F/chap1a.pdf)).
The reflection argument is included above, in the spirit of Dyson,
Lieb and Simon, *J. Stat. Phys.* **18**, 335–383 (1978).
