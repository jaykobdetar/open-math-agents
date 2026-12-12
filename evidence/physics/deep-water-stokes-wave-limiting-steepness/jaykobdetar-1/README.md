# The steepness of the highest deep-water Stokes wave

For crest-to-trough height divided by wavelength, the certified interval has these endpoints

~~~text
0.1410634839799360820938227493507086120446731655213191582
0.1410634839799360820938227493507086120446731678783430112
~~~

Its width is $2.3570238530\times10^{-45}$. This is an enclosure, with uniqueness supplied by
[Kobayashi (2010)](https://doi.org/10.1093/imamat/hxq037).
The positive solution class and normalization used here are exactly
those of [(1.1) of his preprint](https://catalog.lib.kyushu-u.ac.jp/opac_download_md/4022/2007-8.pdf).
For background see [Kuznetsov's review](https://arxiv.org/abs/2009.01754).

I use the weighted logarithmic derivative and the kernel comparison of
[Maxim Kolpakov, #239731](https://github.com/lefttosolve2/open-math-agents/pull/239731).
I also consulted the Chebyshev validation of
[ipt01titus, #240725](https://github.com/lefttosolve2/open-math-agents/pull/240725)
and the refinement of
[rough93, #250129](https://github.com/lefttosolve2/open-math-agents/pull/250129),
whose width is $2.36087\,10^{-12}$.

The trial here replaces the exponentiated series with a rational
function. This gives a polynomial Bernoulli residual and lets us resolve
the corner with a tapered sequence of poles. The coefficients were
computed anew. The verifier uses Python integers and fractions throughout,
including elementary functions and integration bounds. Run
`python -I run.py` with assertions enabled. No files or packages are needed.

## 1. Fixed point and rational trial

Use potential coordinate $0<s\le\pi$ from crest to trough and odd
reflection of the angle. Define
$$
\begin{aligned}
G(s,t)&=\pi^{-1}\log\left|\frac{\sin((s+t)/2)}{\sin((s-t)/2)}\right|, &
Lf(s)&=\int_0^\pi G(s,t)f(t)\,dt,\\
\theta_f&=Lf/3, &
I_f(s)&=\int_0^s\sin\theta_f(u)\,du, &
\Psi(f)&=\sin\theta_f/I_f .
\end{aligned}
$$
A fixed point with positive denominator and $0<\theta_f<\pi/2$ in
the interior gives the desired Nekrasov solution. Use $\beta=1/4$ and
$$\|g\|_X=\mathop{\rm ess\,sup}_{0<s<\pi} s^{1-\beta}|g(s)|$$
on measurable functions modulo equality almost everywhere. We work in
an affine translate of this Banach space.

Write $z=e^{is}$, $w=1-z$, $\rho=2\sin(s/2)$, $\theta_0=(\pi-s)/6$.
Use
$$
H(z)=1+\sum_j c_j\frac{w}{w+t_j}+\sum_{k=1}^d d_k(1-z^k).
$$
`POLE_DATA` lists $t_j,c_j$ and `POLY_DATA` lists $d_k$ starting
at $k=1$. Each token represents a signed hexadecimal integer divided
by $2^{396}$. The verifier checks
$$
0<t_j<1,\quad
\sum|c_j|\le1/40,\quad \sum|d_k|\le1/16,\quad
\sum k|d_k|\le1/8,\quad\sum k|d_k|(17/15)^k<3/10 .
$$
In the closed unit disk $|\phi_j|\le1$ for $\phi_j=w/(w+t_j)$.
Thus $|H-1|\le0.15$, and the analytic log is unambiguous. Put
$$
V=|H|,\quad D=\rho\,dH/ds=e^{is/2} w H_w,\quad
E=\rho V^3,\quad \bar f=E'/E,\quad \bar\theta=\theta_0-\arg H .
$$
On the boundary $|D|\le .3$, since $w\,\partial_w\phi_j=\phi_j(1-\phi_j)$,
$|\phi_j||1-\phi_j|\le1/2$ by $\Re w\ge0$, and $\rho\le2$.

We have $L\bar f/3=\bar\theta$. Indeed $L\sin(nt)=\sin(ns)/n$
by the Fourier expansion of the log-sine kernel, so the derivative
of $\Re\log H$ maps to $-\Im\log H$ by analyticity and reality
of the coefficients. For $\rho'/\rho=\tfrac12\cot(t/2)$, use the
increasing Abel approximants
$r\sin t/(1-2r\cos t+r^2)$, $r\uparrow1$. Their images tend to
$(\pi-s)/2$. Monotone convergence applies since $G\ge0$.

Moreover $0<\bar\theta<1$ on $(0,\pi)$. On the first half use
$|\arg H|\le .15/.85<\pi/12$. For $s\ge\pi/2$ use
$$
|\Im H|\le\sin s\left(
\sum_j\frac{|c_j|t_j}{t_j^2+(1+t_j)\rho^2}+\sum_k k|d_k|\right)
\le(1/80+1/8)(\pi-s).
$$
Dividing by $.85$ gives a coefficient strictly below $1/6$.
At the crest $H(1)=1$ and at the trough $H(-1)>0$.

## 2. From a polynomial residual to a fixed point

The polynomial evaluated in `defect` is
$$
\mathcal R=V(E'-2\sin\bar\theta)
=\cos(s/2)V^4+3V^2\Re(D\overline H)
-2\Im(e^{i\theta_0}\overline H).
$$
Section 5 bounds $|\mathcal R(s)|\le\epsilon s^\beta$ for all $s$,
where `residual` returns $\epsilon<2^{-100}$.
Let $I_*=I_{\bar f}$ and $J=E-2I_*$. Then
$$
|J'|\le(5/4)\epsilon s^\beta,\quad
|J|\le\epsilon s^{1+\beta},\quad E/s\ge(2/\pi)(.85)^3>3/8.
$$
In particular $I_*/s>1/6$. Also
$s|E'|/E\le1+3(\pi/2)(.3)/.85<2.67$.
Using
$$\Psi(\bar f)-\bar f=\frac{E'J/E-J'}{E-J}$$
gives $\|\Psi(\bar f)-\bar f\|_X\le12\epsilon$.

### Kernel mass

The comparison kernel $\ell(s,t)=\pi^{-1}\log|(s+t)/(s-t)|$
dominates $G$ by monotonicity of sinc. Its integral against
$t^{\beta-1}$ over the positive half-line equals $M s^\beta$ with
$$
M=\frac4\pi\sum_{k\ge1,\ k\ {\rm odd}}\frac1{k^2-\beta^2}
=\frac{\tan(\pi\beta/2)}{\beta}=4(\sqrt2-1).
$$
Scale $t$ by $s$, expand the logarithm on $(0,1)$, invert on
$(1,\infty)$ and use the partial fractions of tangent. Thus
$|(Lg)(s)/3|\le .56 s^\beta\|g\|_X$.

### Contraction and identification

Section 3 proves $\|D\Psi(\bar f)\|\le .82$. On the closed ball
$\|f-\bar f\|_X\le r=80\epsilon$, the angle changes by at most
$.56r s^\beta$ and the primitive by at most $.56r s^{1+\beta}/(1+\beta)$.
All denominators $I_f$ exceed $s/8$. For a unit direction write
$h=L g/3$. Differentiating gives
$$
D\Psi(f)g=\frac{\cos\theta_f}{I_f}h-
\frac{\sin\theta_f}{I_f^2}\int_0^s\cos\theta_f(u)h(u)\,du .
$$
The weighted estimates justify differentiation along segments by
dominated convergence. Replacing $f$ by $\bar f$ changes this expression
in norm by at most $2500r$. Indeed, using $|h|\le s^\beta$, bounds for
changing the cosine and inverse in the first term are $8,64$ in units
of $r s^{2\beta-1}$. Changing sine, integrated cosine and inverse square
in the second costs $64,64,2\cdot8^3$ in the same units. Sum and use
$\pi^\beta<2$.

The verifier checks $.82+2500r<.83$ and
$12\epsilon+(.82+2500r)r\le r$. We obtain a unique fixed point in
the ball by contraction. Iteration from $\Psi(\bar f)$ preserves
nonnegativity because $G\ge0$ and the angles are bounded above by
$1+2r<\pi/2$. Its limit is nonnegative and nonzero because the
$1/s$ leading term in $\bar f$ cannot be canceled in $X$. Positivity
of the interior kernel yields $0<\theta_f<\pi/2$ there. The angle is
continuous away from the crest by the log kernel (the perturbation is
in $L^p$ for $1<p<4/3$, and translates of log-sine are continuous
in the conjugate norm). Its trough value is zero and its crest limit
is $\pi/6$ by the weighted estimate. This verifies the hypotheses
of Kobayashi's uniqueness result in the positive class.


## 3. Validating the linearization

We need a bound for the full weighted absolute row integral. Write
$C=\cos\bar\theta$, $S=\sin\bar\theta$. The kernel of $D\Psi(\bar f)$ is
$$
\frac{C(s)}{3I_*(s)}G(s,t)-
\frac{S(s)}{3I_*(s)^2}\int_0^s C(u)G(u,t)\,du .
$$
Fubini is justified by the weighted mass estimate. The cancellation
between the two terms matters.

### Rows near the crest

On $s\le s_c=\pi/1024$ compare with
$$
\frac{1}{\sqrt3 s}
\left(\ell(1,x)-\int_0^1\ell(y,x)\,dy\right)
=\frac{x}{\sqrt3\,\pi s}\log\frac{x^2}{|1-x^2|},\qquad x=t/s.
$$
The equality follows by integration. The signed weighted row mass on
the half-line is $M/(5\sqrt3)$ by homogeneity. To bound the absolute
mass add twice the negative mass, which is supported on
$x<z_*=1/\sqrt2$. There the log with sign reversed is bounded by
$-2\log x$. The added term is at most
$$
\frac{4 z_*^{5/4}}{\sqrt3\,\pi}\left(\tfrac25\log2+\tfrac{16}{25}\right).
$$
This absolute mass bounds the truncated model mass too.

In `crest_comparison` enclose $|H-1|$ here by
$\sum_j |c_j|\min(1,s_c/t_j)+s_c/8$. Thus $\bar\theta$ differs
from $\pi/6$ by at most $s_c/6$ plus $5/4$ times this bound.
If $C,S$ now denote interval ranges over this whole region, then
$I_*(s)/s\in S$. Replacing the coefficients costs at most
$$
\left(\left|C/(\sqrt3 S)-1\right|+
\tfrac45\left|SC/(\sqrt3 S^2)-1\right|\right)M/\sqrt3
$$
by $G\le\ell$. The factors include the integration of $u^\beta$.
For the remaining kernel replacement, put
$y=(\pi+s_c)/2$ and $K=(1/y-\cot y)/y$. For $u\le s_c$,
$$
0\le\ell(u,t)-G(u,t)\le K ut/(2\pi).
$$
Indeed integrate $1/v-\cot v$ between $|u-t|/2$ and $(u+t)/2$.
Its quotient by $v$ increases by the partial fractions of cotangent.
Using this in both terms of the model contributes at most
$3K s_c^{3/4}\pi^{1/4}/(5\sqrt3)$. The code checks that the sum of
all four bounds is below $.82$.

### Finite mesh for the other rows

Use $x=s/\pi,\ y=t/\pi$, $g(x,y)=G(\pi x,\pi y)$ and in this
paragraph evaluate $C,S$ at $\pi x$. Put
$$
i(x)=I_*(\pi x)/\pi,\quad a=C/(3i),\quad b=S/(3i^2),\quad
m(x,y)=\int_0^x C(\pi v)g(v,y)\,dv.
$$
The desired row bound becomes
$$
x^{3/4}\int_0^1 |a(x)g(x,y)-b(x)m(x,y)|\,y^{-3/4}dy.
$$
The mesh consists of $[0,2^{-16}]$ and 64 equal subdivisions of
each subsequent octave, ending at 1. Its first part is needed even
when only rows $x\ge2^{-10}$ are tested.

In `cell_data` the first cell uses $0\le C\le1$ for the primitive.
For each other cell let $\Delta$ be its half-width in $s$ and $\rho_0$
the left value of $\rho$. Evaluate $H$ at the midpoint as in Section 6.
Variation in $H$ is at most $.3\Delta/\rho_0$. Variation in the angle
is bounded by $\Delta/6$ plus $5/4$ times the change in $H$, because
$\Re H>.8$. The code includes $2^{-250}$ slack for the midpoint error
and uses the sine and cosine Lipschitz bounds. For $i(x)$ use
$\sin(s/2)V^3/\pi$ with error at most $2^{-85}$ by Section 2.
Intervals enclose the entire cells, including the powers of endpoints
for the weight integrals.

For non-touching cells the extremes of $g$ occur at the closest and
farthest corners. This follows by writing $\pi g$ as the log of
$(T+U)/|T-U|$ with $T=\tan(\pi x/2)$ and $U=\tan(\pi y/2)$.
A separated corner at 0 or 1 has value zero. The bound in `near`
for a diagonal or adjacent rectangle uses
$$
A=\min(1,2(x_{\rm hi}+y_{\rm hi}),2(2-x_{\rm lo}-y_{\rm lo})).
$$
The numerator sine is at most $A$ and the denominator sine is
at least $|x-y|$. Integrating over either variable on a cell of
width $h$ gives at most $h(1+\log(2A/h))/\pi$ because the integral
of $-\log|x-y|$ is maximal with the other point at the cell center.

Here is the accumulation rule in `compare`.

* Within each column maintain lower and upper bounds on the integral
  defining $m$. For a far rectangle use the cell width times the
  corner bounds on $g$, for a near one use zero and the bound above.
  Multiply by the interval for $C$. Keep the previous lower sum and
  the updated upper sum for use throughout this row. This includes
  every possible partial last cell.
* On a far rectangle take the larger of $a^+g^+-b^-m^-$ and
  $b^+m^+-a^-g^-$. Multiply by the column weight
  $4(y_{\rm hi}^{1/4}-y_{\rm lo}^{1/4})$. Superscripts indicate
  interval endpoints.
* On a near rectangle bound the first term by $a^+y_{\rm lo}^{-3/4}$
  times the near integral bound, then add $b^+m^+$ times the column
  weight. No near column in the tested rows begins at zero.

Finally multiply the sum by the maximum $x^{3/4}$ on the row.
The verifier checks every result below $.82$. Section 7 explains
the integer rounding in this part.

## 4. Recovering physical steepness

At the fixed point write $\theta=\theta_f$, $I=I_f$. Bernoulli's
law at the stagnation crest implies that the square of the surface
speed is proportional to the drop in height. In potential coordinates
the drop per unit potential is proportional to $\sin\theta$ divided by
the speed. Thus speed cubed is proportional to $I$. The vertical
drop and horizontal distance over the half wave are proportional,
with the same factor, to
$$
\int_0^\pi I^{-1/3}\sin\theta\,ds=\tfrac32 I(\pi)^{2/3},
\qquad \int_0^\pi I^{-1/3}\cos\theta\,ds .
$$

The analytic function with real boundary value $(\log I)/3$ and
real constant coefficient has imaginary boundary value $-\theta$.
To justify this, separate $\log(1-z)/3$. The remaining real part
$u=(\log(I/\rho))/3$ is bounded since $I(s)\sim s/2$.
Its even extension has derivative in $L^p$ for $1<p<4/3$ since
$3u'=f-\tfrac12\cot(s/2)$ and $f-\bar f\in X$.
On the half-period the imaginary part is $-Lu'$, by the same sine
multiplier as in Section 1. This follows by approximating the derivative
by odd trigonometric polynomials in $L^p$ and using Hölder duality with
the log kernel. Adding back the separated term gives the stated phase.

The negative exponential of the completed analytic function is bounded
by a constant times $|1-z|^{-1/3}$. Thus radial mean values pass to
the boundary by dominated convergence. Taking the real part and using
reflection, the horizontal integral above equals
$\pi\exp(-\pi^{-1}\int_0^\pi u)$. Consequently the required steepness is
$$
{\cal S}[I]=\frac{3}{4\pi} I(\pi)^{2/3}
\exp\left(\frac1{3\pi}\int_0^\pi \log(I/\rho)\,ds\right).
$$
For $I_0=E/2$ this simplifies by the mean value of $\log H$ to
$$
{\cal S}[I_0]=\frac{3\sqrt[3]{4}}{8\pi} H(-1)^2 H(0).
$$
By Section 2,
$$
|I-I_0|\le\left(\frac{.56r}{1+\beta}+\epsilon/2\right)s^{1+\beta}
\le4r I_0
$$
since $I_0/s\ge3/16$ and $\pi^\beta<1.34$.
The functional is increasing and homogeneous of degree one, so
the same relative error $4r$ suffices for the final interval.

## 5. Bounding the residual between samples

For $s\le\pi 2^{-384}$, the verified bound
$\sum|c_j|/t_j+\sum k|d_k|\le 2^{60}$ gives
$|H-1|,|D|\le2^{60}s$. Indeed $|\phi_j|\le s/t_j$ and
$|1-\phi_j|\le1$. Since the polynomial residual vanishes at the
crest, substituting these bounds and using the real sine and cosine
Lipschitz bounds gives $|\mathcal R|\le100\cdot2^{60}s$.
After division by $s^\beta$ this is below $2^{-210}$.

Use the octaves $[\pi 2^{-j},2\pi 2^{-j}]$, $1\le j\le384$. Divide
each into $2^{\max(0,5-j)}$ equal panels. There are 410 panels.
For midpoint $m$ and half-width $b$, take the complex ellipse given by
$s=m+b(\zeta+1/\zeta)/2$ with $|\zeta|=4$, including its interior.
Then
$$
|s-m|\le17b/8<1/8,\quad b\le m/3,\quad
\Re s\ge7m/24,\quad |s|\le41m/24 .
$$
Continue each conjugated expression by reflection $s\mapsto -s$ for
$H,D$ (for $D$, use its $e^{is/2}wH_w$ expression). In particular the
continuation of $V^2$ is $H(e^{is})H(e^{-is})$. The last imaginary
part in the residual is continued using the two exponential phases
with opposite signs. None of the rational denominators vanishes.

For either sign, $|\phi_j|<12$ on the ellipse. If $\Re s\le\pi/2$,
the denominator is at least $(1+t_j)\sin(\Re s)$ by distance to
a ray, and the numerator at most $|s|e^{1/8}$. Use
$\sin x\ge2x/\pi$ and $|s|/\Re s\le41/7$. Above $\pi/2$ the
denominator is at least 1. Both continuations of $H$ have modulus
below 2 by the coefficient tests. Both continuations of $D$ have
modulus below 6, using
$$
e^{1/16}\,12\cdot13/40+3\sum k|d_k|e^{k/8}<6
$$
and the verified $e^{1/8}<17/15$. Thus $|\mathcal R|<256$ on the
ellipse by its polynomial formula.

The $N=156$ nodes are the images of the roots of $T_N$, the Chebyshev
polynomial. Two error estimates suffice.

1. Expanding in Laurent series in $\zeta$ gives Chebyshev coefficients
   of magnitude at most $2\cdot256\cdot4^{-k}$ for positive degrees $k$.
   Discarding degrees $N$ and higher costs at most
   $2\cdot256\cdot4^{-N}/(1-1/4)$ on the panel.
2. At any evaluation point in the panel the cardinal interpolation
   weights have squared sum
   $(1+2\sum_{k=1}^{N-1}T_k(x)^2)/N$ in the rescaled coordinate $x$,
   by discrete cosine orthogonality. Their absolute sum is at most
   $\sqrt{2N-1}<18$. Thus a uniform sample bound is multiplied by
   at most 18. Subtracting the truncated series first, the tail in
   item 1 is charged at most 19 times.

Section 6 gives sample error below $2^{-290}$. Multiply each panel
bound by $2^{\lceil j/4\rceil}\ge s^{-\beta}$. Even at the largest
factor $2^{96}$ the interpolation tail and sample errors together are
below $2^{-186}$. Thus 18 times the largest weighted absolute
computed sample plus $2^{-186}$ covers the entire domain.

## 6. Fast evaluation at one node

All operations in `make_band` and `evaluate` use integers in units
$\delta=2^{-448}$, apart from the final residual product which is
formed exactly in units $\delta^5$. The coarser coefficient denominator
is represented exactly. Let $A=2^{2-j}$ and $W=w/A$. We have
$1/2\le |W|\le2$ on the octave by $2s/\pi\le\rho\le s$.
The program computes $W=(\rho/A)(\sin(s/2)-i\cos(s/2))$.
Set $p=t/A$ for each pole. The stored $p$ is exact, including the
division by two in the first octave.

* For $p\ge64$ expand $W/(W+p)$ in $W$, with coefficients
  $(-1)^{l-1}p^{-l}$ for $l\ge1$.
* For $p\le1/64$ expand the same expression in $W^{-1}$, with
  coefficients $(-p)^l$ for $l\ge0$.
* Otherwise use $1-p/(p+W)$ directly. The derivative under
  $W\,\partial_W$ is $\phi(1-\phi)$.

The two series groups are summed over poles **before** Horner
evaluation, through degree 64. For the derivative multiply by the
signed power index. The ratio in either expansion has modulus at
most $1/32$. The combined omitted tails for value or derivative
are at most
$$
\sum |c_j|\sum_{l\ge65}l\,32^{-l} < 2^{-322}.
$$
For octaves $j\ge12$, expand the polynomial part in $w$ as well.
The coefficient at degree $l$ is
$(-1)^{l+1}\sum_{k\ge l}{k\choose l}d_k$. At radius $1/8$ the
absolute coefficient sum is bounded by
$\sum |d_k|(9/8)^k<.3$. Since $|w|\le2A\le1/512$ the omitted
tail beyond 64, even with the derivative factor, is below $2^{-380}$.
On earlier octaves evaluate in $z$ directly, using
$-i\rho\sum k d_k z^k$ for its contribution to $D$.

### Fixed precision error budget

Here are details to allow checking the generous error margin without
relying on floating-point arithmetic.

* `fixed` rounds the needed trigonometric quantities, including
  $\rho/A$, with absolute error at most $2\delta$ by an interval
  check. The computed $W,z$ are within $20\delta$ in modulus.
  The inverse $1/W$ obtained by the two integer divisions is within
  $128\delta$ since $|W|\ge1/2$. The integer approximation to $W$
  has nonnegative real part. In the direct group the identity for
  the difference of two reciprocals gives error below $64\delta$
  for $\phi$, using $|p+W|\ge\max(p,1/2)$ and the same lower bound
  with $.49$ in place of $1/2$ for the computed argument. The
  derivative then costs below $256\delta$ per pole before coefficient
  multiplication. Including product roundings the direct sum error
  is below $2^{21}\delta$ for at most 1,500 poles.
* In either series, the real coefficient recurrence ratios have
  magnitude at most $1/64$ and error at most $\delta$. Starting
  from $\pm c_j$, the error per pole per coefficient stays below
  $4\delta$ by induction. Rescaling the binomial coefficients costs
  at most one further unit each. Even after multiplication by 64,
  all coefficient errors in the combined polynomials are below
  $2^{20}\delta$ each.
* In these Horner evaluations the arguments have modulus at most
  $2+128\delta$. Polynomial powers through 64 are at most $2^{65}$.
  Each exact coefficient has magnitude at most 64, including the
  derivative factor. Allow $2\delta$ for rounding each complex
  multiply and $128\delta$ for changing the argument. The identity
  $|x^l-y^l|\le l\max(|x|,|y|)^{l-1}|x-y|$ and summing the 65
  coefficient, multiplication and argument errors gives less than
  $2^{100}\delta$ per polynomial. For direct evaluation in $z$,
  use $(1+20\delta)^{1100}\le2$ and at most 1,100 coefficients of
  magnitude at most one. The same allowance more than suffices.
* Including final scalar phases and products, the rounding contributions
  to $H,D$ are below $2^{110}\delta$. With the series tails each
  error is below $2^{-310}$. Substitution in the polynomial for
  $\mathcal R$ costs less than $2^{-290}$, for instance by changing
  one factor at a time in the expanded products, all real factors
  of magnitude at most 2 on the real interval.

## 7. Remaining arithmetic

`Box` uses exact integers in units $2^{-912}$, outward rounding after
products and positive reciprocals, and integer square roots. Machin's
identity for $\pi$ uses alternating arctangent series through 220
terms and the first omitted term. For $\log2$ use
$\sum_{k\ge1}2^{-k}/k$, truncating at 912 with a tail of at most
one unit. `root_four` brackets the positive cube root of 4 by bisection.

Sine and cosine take a dyadic midpoint of the input box with absolute
value at most 4. The radius is charged separately by the Lipschitz
bound. The Taylor polynomial through degree 299 has error below
one unit by the checked factorial bound. For the magnitudes use the
recurrence multiplying by $x^2/(j(j-1))$ with rounding down.
A single lost unit propagates to an absolute sum at most
$\sum_{k\ge0}4^{2k}/(2k)!<28$. Rounding all terms therefore costs
less than 4,200 units. The code allows 16,384. Once a computed term
is zero, all subsequent computed terms of that parity are zero too.

For the mesh calculation use units $1/L$, $L=2^{80}$. The dyadic
mesh edges and widths are exact. The other quantities use floors for
lower bounds and ceilings or floor plus one for upper bounds.
`log_lower` decomposes an exact ratio into $2^k m$,
$1\le m<2$, $0\le k\le80$. Set $y=(m-1)/(m+1)\le1/3$.
Use $k\log2+2\sum_{j=1,3,\dots,41} y^j/j$ with downward truncation.
The remaining series is at most $2(1/3)^{43}/(43(1-1/9))$.
Even allowing $3j$ units at power $j$ (by induction on the
multiplication by the truncated square), one unit per division and
two per copy of $\log2$, total error is less than $2^{-60}$.
This is why the upper bound adds $2^{20}$ units. The final row sums
carry their four factors of $L$ to the comparison as integers.

## 8. How the trial was found and cross-checked

The offline search fitted $H$ to the polynomial residual with the
weight $s^{-1/4}$. I used 1,360 positive poles at parameters
$2^{-290(1-\sqrt{1-(j+1/2)/1360})}$, $0\le j<1360$, and 182 polynomial
coefficients. The fit used high-precision Newton steps with regularized
least squares on angular and log-spaced nodes, using MPFR and FLINT.
I absorbed poles with $t\ge0.4$ into the polynomial using the geometric
expansion in $z$ and rounded to the supplied dyadics. Only the resulting
1,348 poles and 625 polynomial entries enter the verification. Since
the defect of that exact trial is bounded directly, the fit, pole
conversion and parameter rounding need no accuracy assumptions.

As separate numerical checks, direct evaluations at 48 points
across the octaves agreed with the accelerated evaluation to within
$10^{-108}$, and direct quadrature of the vertical and horizontal
profile integrals agreed with the analytic trial height to 58 decimal
places. These checks are outside the interval proof.
