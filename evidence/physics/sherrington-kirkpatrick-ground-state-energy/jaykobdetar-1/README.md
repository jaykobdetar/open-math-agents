# A two-sided enclosure for the SK ground-state energy

For the zero-field Sherrington–Kirkpatrick Hamiltonian with standard normal couplings on **unordered** pairs, normalized by $1/\sqrt N$, I obtain

$$
0.76316672656163\ \le P_*\ \le 0.76316672656958 .
$$

The width is $7.95\cdot10^{-12}$. The upper and lower calculations use the same 512-step trial and have no dependence on a finite-size extrapolation. The exact value remains open.

Allow about three minutes and 550 MB on one core. Run `python -I run.py` in the project's Linux x86-64 image. It needs NumPy with binary extended `longdouble` arithmetic and a direct long-double convolution. The program checks the precision and uses no external data or random inputs. The output endpoints are rational numbers. Section 7 spells out the arithmetic assumptions and error bounds.

## 1. The duality gap

Use [Auffinger and Chen, Theorem 1](https://arxiv.org/abs/1606.05335) at $\xi(t)=t^2/2$. The covariance convention gives the same limit as the Hamiltonian in the question. If diagonal terms are included, the covariance differs by the constant $1/2$, an independent configuration-independent Gaussian with vanishing contribution per spin.

For a nonnegative nondecreasing step function $\gamma$, let

$$
\Psi_t=-\tfrac12(\Psi_{xx}+\gamma\Psi_x^2),\qquad
\Psi(1,x)=|x|,\qquad
P(\gamma)=\Psi(0,0)-\tfrac12\int_0^1 t\gamma(t)\,dt .
$$

Then $P_*=\inf P(\gamma)$. Step functions suffice by the $L^1$ continuity in the Parisi formula. This continuity for the PDE also follows by comparison, using $|\Psi_x|\le1$ to bound the change in $\Psi$ by half the $L^1$ change in $\gamma$.

Write $u=\Psi_x$, $w=\Psi_{xx}$, and take

$$
dX_s=\gamma(s)u(s,X_s)\,ds+dW_s,\quad X_0=0,\qquad M_s=u(s,X_s).
$$

The step solution is even, convex and 1-Lipschitz by the Gaussian log-moment recursion in Section 2. It is smooth in space before time 1 and strictly convex there. Itô's formula gives $dM_s=w(s,X_s)dW_s$. Thus $M$ is a bounded martingale starting at zero and ending at $\operatorname{sgn}(X_1)$ almost surely. The terminal law has a density by the positive Gaussian transition formula below. Define

$$
h(s)=\mathbb E M_s^2,\quad A(s)=\mathbb E w(s,X_s),\quad B(s)=\mathbb E w(s,X_s)^2 .
$$

We have $h(0)=0$, $h(1)=1$, $h'=B>0$, $A'=-\gamma B$. The last identity follows by applying Itô to $w$ after differentiating the PDE twice. In particular $A$ is nonnegative and nonincreasing. These identities hold on open steps and integrate across breakpoints by continuity. At time 1 take one-sided limits, using boundedness of $M$, $\int B=1$ and boundedness of the particular trial $\gamma$.

### Lower bound from a martingale

This part uses the time change from [skippyssk, PR 229324](https://github.com/lefttosolve2/open-math-agents/pull/229324). Put $t=h(s)$ and use the inverse $s=s(t)$. The process

$$
\widehat W_t=\int_0^{s(t)}\sqrt{B(v)}\,dW_v
$$

is Brownian in the changed filtration by its deterministic clock. For **any** competing step profile $\eta$, put $Y_0=0$ and $dY_t=\eta(t) M_{s(t)}dt+d\widehat W_t$. The drift of the competing PDE solution along $Y$ is

$$
\eta(t)(M_{s(t)}u_\eta-u_\eta^2/2)\le \tfrac12\eta(t)M_{s(t)}^2.
$$

Hence $P(\eta)\ge\mathbb E|Y_1|-\int t\eta(t)\,dt$. On the other hand, $\mathbb E|Y_1|\ge\mathbb E M_1 Y_1$. The drift part of the latter equals $\int t\eta(t)\,dt$ by the martingale property. Its Brownian part is $\int_0^1 A\sqrt B\,ds$ by the cross isometry. Thus

$$
P_*\ge\int_0^1 A(s)\sqrt{B(s)}\,ds .
$$

### Exact gap formula

The key calculation here charges the whole difference to small **squared** errors. Applying Itô to $\Psi(s,X_s)$ gives $\mathbb E|X_1|=\Psi(0,0)+\frac12\int\gamma h$. Also $\mathbb E|X_1|=\mathbb E M_1X_1=\int A+\int\gamma h$. Consequently $P(\gamma)=\int A+\frac12\int\gamma(h-s)$. Now use

$$
\int A(B-1)=\int A(h-s)'=\int\gamma B(h-s).
$$

Expanding $(\sqrt B-1)^2$ and integrating $(h-s)(h-s)'$ by parts gives

$$
P(\gamma)-\int A\sqrt B
= \frac14\sum_{q\in(0,1)}\Delta\gamma(q)\,(h(q)-q)^2
+\frac12\int_0^1 A(s)(\sqrt{B(s)}-1)^2\,ds . \tag{1}
$$

The sum is over interior jumps. Endpoint terms vanish. On the final step $[T,1]$ bound the integral term in (1) by

$$
\tfrac12 A(T)\,[1-T+1-h(T)]
$$

using $(\sqrt B-1)^2\le B+1$. This avoids any derivative integration at the terminal cusp.

## 2. Step recursion and shape

The witness uses $q_j=1-((512-j)/512)^3$ and $\gamma=m_j=$ `HEIGHTS[j]`$/2^{38}$ on $[q_j,q_{j+1})$. Its last step starts at $T=1-2^{-27}$. All heights are positive and their order is checked.

Let $C_s=\frac12\int_s^1\gamma$ and $V_s(x)=\Psi(s,x)-C_s$. For consecutive nodes $s_i,s_{i+1}$ in a constant step of height $m=m_i$ and length $d=s_{i+1}-s_i$, put $R_i(x)=\exp(m_i V_{s_i}(x))$. At nodes the subscript on $m$ means the height immediately to the right. The Cole–Hopf formula reads

$$
R_i(x)=\int K_i(y-x) R_{i+1}(y)^{m_i/m_{i+1}}\,dy,\quad
K_i(y)=e^{-m_i^2d/2}\phi_d(y)
$$

where $\phi_d$ is the centered Gaussian density of variance $d$. At the terminal time use $e^{m|y|}$ in the integrand. The integrand divided by $R_i(x)$ is precisely the transition density of $X$ from $s_i$ to $s_{i+1}$. Indeed the heat equation for $e^{m\Psi}$ gives the Gaussian density tilted by $e^{m(\Psi(s_{i+1},y)-\Psi(s_i,x))}$, with generator $\frac12\partial_{xx}+m u\partial_x$. The formula holds also at intermediate times in a step.

Under this probability kernel let $Z=(y-x)/\sqrt d$. Differentiating in $x$ gives the two formulas used in `dispersion`,

$$
u_i=\frac{\mathbb E Z}{m\sqrt d},\qquad
w_i=\frac{\mathbb E Z^2-(\mathbb E Z)^2-1}{md}. \tag{2}
$$

At $T$ instead put $\sigma=\sqrt{1-T}$, $b=m\sigma$, $y=x/\sigma$, $a_\pm=e^{\pm mx}\Phi(b\pm y)$ with $\Phi$ the standard normal CDF. Gaussian integration gives

$$
R=a_++a_-,\quad u=(a_+-a_-)/R,\quad
w=\frac{2e^{-b^2/2}\phi_1(y)}{\sigma R}+m(1-u^2).
$$

We evaluate $P(\gamma)$ by

$$
\frac{\log R_0(0)}{m_0}+\frac14\sum_i m_i[(1-s_i)^2-(1-s_{i+1})^2] . \tag{3}
$$

### Two monotonicities

They lead to the time interpolation inequality. On a step of height $m$, the even function $w+m u^2$ decreases weakly with $|x|$. On the last step this follows from the explicit formula above. In going backwards across a jump, subtract the jump size times $u^2$, an increasing function of $|x|$. Inside a step the earlier $w+m u^2$ is the conditional expectation of the later one, by differentiating $e^{m\Psi}$ twice. This preserves the asserted monotonicity. In the folded transition law on $y\ge0$ the only $y$-dependent factor that varies with $x\ge0$ is $\cosh(xy/d)$, up to normalization. The ratio for two increasing $x$'s is increasing in $y$, by differentiation. This proves the assertion by induction. In particular $w$ itself decreases weakly on the positive half-line. On $[l,r]$ contained in one step we have

$$
0\le w(s,x)\le w(s,x)+m u(s,x)^2\le w(r,0).
$$

Let $p$ be the forward density at a strictly positive time. The even function $p e^{-m\Psi}$ also decreases weakly with $|x|$. On each step it evolves by ordinary Gaussian convolution, starting with a multiple of a point mass. Convolution with the centered Gaussian preserves even unimodality, as is seen by decomposing into centered interval indicators. At a jump the function is multiplied by $e^{-\Delta m\Psi}$, preserving this property. Thus the score $l=p_x/p$ satisfies $l\le m u$ on $x>0$, with the reversed inequality on $x<0$.

## 3. Controlling time between the nodes

Write $r=w_x$, $g=w_{xx}$ in this section. Differentiation and Itô's formula give, strictly inside any step,

$$
B'=\mathbb E(r^2-2m w^3),\qquad
B''=\mathbb E(g^2-12m w r^2+6m^2 w^4).
$$

For example the drifts of $w$ and $r$ along $X$ are $-m w^2$ and $-3mwr$. The spatial integrations by parts below are legitimate at positive times below 1 by the Gaussian transitions. On compact interior time ranges the spatial derivatives of the PDE solution are bounded and the density and its derivative have Gaussian tails, by the step formula. Use the signs of $r$ and of $l-mu$ from Section 2. For $I=\mathbb E[w r^2]$,

$$
\begin{aligned}
2I&=-\mathbb E[w^2g]-\mathbb E[l w^2 r]\\
&\le-\mathbb E[w^2g]-m\mathbb E[u w^2 r]\\
&=-\mathbb E[w^2g]+\tfrac m3\mathbb E[(w+l u)w^3]\\
&\le-\mathbb E[w^2g]+\tfrac m3\mathbb E[(w+m u^2)w^3].
\end{aligned}
$$

Complete the square. For $M$ an upper bound on the right node's $w(\cdot,0)$,

$$
 B''\ge\mathbb E[(g+3mw^2)^2-3m^2 w^4-2m^2(w+m u^2)w^3]
 \ge -5m^2 M^2 B . \tag{4}
$$

This bound uses only nodal data and remains useful near the last few breakpoints.

On a time cell of length $d$ set $a=5(m M d)^2$. In coordinates $t\in[0,1]$ on that cell, (4) implies that the second derivative is at least $-a\max B$. Adding a quadratic makes the function convex, so $B$ is at most the chord between its endpoint values plus $a(\max B)t(1-t)/2$. This holds up to the closed endpoints by continuity. As $a<8$ is checked, the maximum is bounded by the larger endpoint upper bound divided by $1-a/8$. The checker calls $a$ times this last bound `bend` and rounds it up.

The same convexity gives lower bounds by extrapolation. For a cell with a preceding cell of equal length in the same step, let $c$ be the larger of their two `bend` values. The slope comparison for $B(t)+ct^2/2$ between $[-1,0]$ and $[0,t]$ gives

$$
 B(t)\ge B(0)+t(B(0)-B(-1))-ct(1+t)/2 .
$$

The next cell gives the reflected formula. Each cell has at least one neighbor within its step since every step except the final one is split into eight equal parts. On each eighth of a cell, use the smaller endpoint of each concave lower parabola, and zero if better. For the upper parabola take the larger endpoint plus `bend`$/ (8\cdot8^2)$ to allow for an interior peak. This encloses $B$ **throughout** that eighth. Multiply the worst squared distance of $\sqrt B$ from 1 by the upper $A$ at the left node, then by half the length. `deductions` performs these calculations with fractions, directed rounding and integer square roots.

## 4. Spatial discretization

There are two time grids. Both end at $T$ where the sign integral is evaluated in closed form. The first uses only the 512 step beginnings for (3). The second subdivides the first 511 steps into eight cells each, giving 4089 nodes. It provides all data for (1) and an independent evaluation of (3) on that grid. We check that the two energy intervals intersect.

Write $d_i$ for the spacing immediately after node $i$, including $1-T$ at the end. Times have common denominator $2^{30}$. The space grid at $s_i$ has dyadic spacing $\ell_i$, the largest power of two that is at most $\sqrt{d_i}/15$ and does not increase from the preceding node. Thus $\ell_{i+1}\le\sqrt{\min(d_i,d_{i+1})}/15$, with ratio $\ell_i/\ell_{i+1}$ checked to be 1 or 2. Keep lattice sites through the first site at or beyond $12\sqrt{1-s_i}$ in each direction, except at $s_0$ where we only need zero.

* For each starting grid site $x$, sum the transition integrand over target sites $y$ using weight $\ell_{i+1}$. Include displacements in both directions through the first lattice displacement at or beyond $14\sqrt{d_i}$. Beyond the target space box approximate the factor $e^{m_i V_{s_{i+1}}(y)}$ by $e^{m_i|y|}$. Store $R_i$ going backwards. In (2) use this same convolution with the extra factors $Z$ and $Z^2$.
* Starting with unit mass at zero, sum forward with the same transition weights divided by $R_i(x)$. Drop paths exiting either cutoff. There is no renormalization of the surviving mass. For efficiency `prob` at a positive site stores both reflected masses together. Before the convolution on the finer lattice we double the central value, reflect and insert zeros where needed. After the convolution we retain the nonnegative half and halve its central value.
* At each fine time node sum the three payoffs $1-u^2,w,w^2$ against these masses, also taking $w$ at zero. Truncate to a multiple of $2^{-40}$. These four numbers represent $1-h,A,B,w(s_i,0)$, with the allowances below. Keeping $1-h$ directly is important since paths with large $|X|$ can carry considerable probability near the terminal time.

## 5. Analyticity and the two cutoffs

Write $\tau=1-s$. For a standard normal $G$,

$$
 |x|\le V_s(x)\le\mathbb E|x+\sqrt{\tau}G| .
$$

The first inequality follows by propagating both linear lower bounds through the recursion. For the second, $V_s$ as a function of $(s,x)$ has $(\partial_s+\frac12\partial_{xx})V=\gamma(1-u^2)/2\ge0$. Also $u(s,x)\ge2\Phi(x/\sqrt{\tau})-1$ for $x\ge0$ by half-line heat comparison, since the extra backwards source in the equation for $u$ is $\gamma u w\ge0$ there, with zero boundary at the origin. This comparison can also be obtained by stopping Brownian motion at zero or at time 1.

For $x\ge12\sqrt{\tau}$ we get $0\le V_s(x)-x\le 2\sqrt{\tau}\phi_1(12)$ and

$$
 w(s,x)\le\frac{u(s,x)-u(s,x-\sqrt{\tau})}{\sqrt{\tau}}
 \le\frac{2\Phi(-11)}{\sqrt{\tau}}
$$

by monotonicity of $w$. Since `schedule` checks $m_i\sqrt{1-s_i}\le1.25$ and the heights are nondecreasing, the spatial extension costs less than $10^{-30}$ in log scale. Reflected bounds hold on the other side.

In a transition of length $d$ put $c=m\sqrt d$. Gaussian integration by parts, also valid for the last Lipschitz terminal datum, gives

$$
 \mathbb E Z^2=1+c\mathbb E[Z u_{\rm next}]\le1+c\sqrt{\mathbb E Z^2}.
$$

Thus $\mathbb E Z^2\le3.3$ using $c\le1.25$, and $\mathbb E Z^2\le1.5$ on the fine nonterminal transitions where $c\le0.31$. These expectations are for the exact continuous probability kernel.

The Gaussian integral makes $R_i$ analytic in $x$. With $|v|\le0.7\sqrt d$,

$$
 \frac{R_i(x+iv)}{R_i(x)}=e^{v^2/(2d)}\mathbb E e^{ivZ/\sqrt d}.
$$

The expectation has modulus at most 1 and real part at least $1-0.245\cdot3.3>1/6$. Thus there is an analytic logarithm in this strip agreeing with the real logarithm, for use in fractional powers. For a bounded real-line payoff, the complex extension of its conditional expectation has modulus at most six times the real-line supremum, by the same representation. In particular $|u_i|\le6$, as $u_i$ is the conditional mean of the next $u$ (finally the sign). Differentiating the Gaussian gives $w_i$ as the tilted covariance of $Z$ and the next $u$, divided by $\sqrt d$. Hence $|w_i|\le6(1+6)\sqrt{3.3}/\sqrt d<80/\sqrt d$ in the strip, and on the real axis $|w_i|\le2/\sqrt d$ by Cauchy–Schwarz.

The payoffs at any target node and their exact conditional continuations to earlier nodes are therefore bounded by $10^4/d_{\min}\le2\cdot10^{12}$ in the corresponding node strips. For earlier nodes use the one-step bound by six times the real supremum of the conditional continuation, which itself cannot exceed the real supremum of the final payoff.

## 6. Lattice sum error before rounding

For an analytic integrand with Gaussian decay across a strip $|\Im y|\le a$, the infinite trapezoid error at spacing $\ell$ is at most

$$
 (L_++L_-)/(e^{2\pi a/\ell}-1),
$$

where $L_\pm$ are the integrals of the absolute value on the two boundaries. Indeed in the Poisson summation formula shift each nonzero Fourier coefficient to the boundary giving decay, then sum the two geometric series. Gaussian decay here follows from the Lipschitz estimate on $V$ and the strip bounds.

Take $a=0.7\sqrt{\min(d_i,d_{i+1})}$ for the transition into node $i+1$. The exponential in the denominator is at least $e^{21\pi}>4\cdot10^{28}$. On either boundary the modulus of the normalized integrand is at most $e^{0.49}<2$ times the real probability density. The two factors come from the Gaussian and the power of $R_{i+1}$, whose exponent is at most 1. With factors $1,Z,Z^2$ the individual $L_\pm$ are at most 10 using the second moment estimate and $|\Im Z|\le0.7$. The three errors in units of $R_i(x)$ are below $10^{-26}$. With a future conditional payoff the error is at most $2.1\cdot10^{-16}$.

The real-density envelope in standard units is $\phi_1(z)e^{0.9|z|}$ on the nonterminal steps. Indeed $V$ is 1-Lipschitz and the denominator of the normalized exponential tilt is at least the tilt at the starting point by convexity. The lattice spacing in these units is at most $1/15$. The tails dropped beyond 14, even with a factor $1+z^2$, cost less than $10^{-33}$. For instance use the decreasing majorant on $[13.9,\infty)$ on each side, bounding the exponential beyond 13.9 by its tangent exponential with slope $-13$. This loss is negligible also after multiplication by $2\cdot10^{12}$.

To account for the moving space boxes, first use **exact** $R$ in all entries of the discrete forward kernel. Its row sums before the space cutoff are at most $1+10^{-25}$, so the surviving mass is bounded by $1+10^{-20}$ throughout. At an exit site at time $s_j$ the conditional means of the three future payoffs are bounded respectively by

$$
 2(1-|u_j|),\qquad w_j,\qquad 2 w_j/\sqrt{d_{\min}} .
$$

Use the martingale $u$, the nonnegative supermartingale $w$ and the real supremum of the future $w$. At the exit radius each of these bounds is below $10^{-18}$ by Section 5, using $\Phi(-11)\le\phi_1(11)/11$ and $\tau_j\ge 2^{-27}$. Multiplying by the row mass suffices to bound the effect of dropping those terms. Replacing the exact transitions by the discrete ones in time order now telescopes. At each replacement we apply one row to the exact conditional continuation, averaging the local error against the discrete surviving mass so far. The resulting error in each observable is below $4089\cdot2.3\cdot10^{-16}<10^{-12}$. This argument avoids any assumption that the grid approximates the density in total variation.

## 7. Floating-point and rational parts

I assume the ordinary Linux x86-64 NumPy arithmetic of the verification image. In particular the basic operations used here round to nearest with at least 64 significand bits, binary scaling and decomposition are exact in the normal range, and the long-double convolutions use direct dot products. See the NumPy 2.2.6 [correlation loop](https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/multiarray/multiarraymodule.c#L1138-L1178) and [dot loop](https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/multiarray/arraytypes.c.src#L3308-L3332). `hardware` checks precision, range, sample convolutions and scalar constants. No FFT or accuracy assumption on a library logarithm, CDF or exponential is used.

Use $1.1\cdot10^{-19}$ per elementary operation for relative errors. For $k$ operations on a product or a sum of products use the standard factor $k\epsilon/(1-k\epsilon)$ against the sum of absolute terms, $\epsilon=1.1\cdot10^{-19}$. The time and space coordinates and heights are exactly representable. Squaring each computed square root checks it within $10^{-18}$ relative of the desired root, allowing also for rounding in the square.

Here are the local budgets, before transport to earlier or later nodes.

* `hardware` encloses $\pi$ by Machin's formula and alternating series, and checks the absolute errors $10^{-18}$ in $\phi_1(0)$ and $2\cdot10^{-19}$ in $\log 2$ (odd series in $1/3$).
* `exp_small` has relative error below $10^{-16}$ on its floating argument. The integer multiple of $\log 2$ has index at most 180 in absolute value. Its error including multiplication and subtraction is below $5.1\cdot10^{-17}$. The reduced argument has magnitude below 0.36. Degree 18 costs below $10^{-24}$ in truncation, and 54 operations on the absolute Taylor sum below 1.44 cost under $9\cdot10^{-18}$ in absolute value. The reduced exponential exceeds 0.69.
* `log_value` has absolute error below $10^{-16}$. For the binary fraction $f\in[1/2,1)$ use twice the odd series in $(f-1)/(f+1)$ through degree 45. Its omitted part is below $3(1/3)^{47}$. The ratio has relative error at most $4\cdot10^{-19}$. Even counting the ratio error 45 times and 120 more elementary errors on an absolute series sum below 0.70 costs under $3\cdot10^{-17}$. The exponent contribution including the final addition costs below $3\cdot10^{-17}$ for indices through 64.
* `normal_cdf` uses $\tfrac12+\phi_1(x)x\sum_{j=0}^{420} x^{2j}/(2j+1)!!$, obtained by differentiating the infinite series. For $|x|\le14$ the omitted part is below $28\cdot98^{421}/421!<10^{-60}$ by a geometric tail. The positive sum, including errors in squaring $x$, costs at most 1700 elementary errors against the sum. Its final multiplier brings its absolute contribution below 0.51. Including evaluation of the exponential and final addition gives absolute error below $10^{-15}$. At the last node $|x/\sigma|\le12+1/15$, so the CDF argument errors from the grid formulas are below $3\cdot10^{-17}$ as well. For $x\ge0$, $a_+\ge e^{mx}/2$. Thus even absolute CDF errors in both terms give a log error below $2\cdot10^{-14}$ in $R$. In detail, each of $a_\pm$ has absolute error below $2\cdot10^{-15}e^{mx}$ including the exponential. Dividing to form $u$ costs below $3\cdot10^{-14}$ in absolute error. Substitution in the explicit formula for $w$ costs below $2\cdot10^{-13}/\sigma$ using $m\sigma\le1.25$.
* In `step`, $|Z|\le14+1/15$ with relative error at most $1.2\cdot10^{-18}$ when nonzero. The Gaussian exponent has magnitude below 101 and its arithmetic error is below $3.5\cdot10^{-16}$. Allow $5\cdot10^{-16}$ relative for a kernel entry including a factor $Z$ or $Z^2$. The refreshed power of a stored value costs below $3\cdot10^{-16}$ relative on its given input by the log and exponential bounds, $m_i/m_{i+1}\le1$ and the exponent check in `log_value`. The extension uses $m_i |y|<30$ by the grid and displacement limits. Summing at most 1701 products costs below $4\cdot10^{-16}$ against the absolute sum (3402 operations). Including multiplication, the row quadrature error of Section 6 for the backward recursion and the extension error of Section 5 leaves room in a $2\cdot10^{-15}$ local allowance. For signed moments this allowance is applied to the sum of absolute terms, plus $10^{-25}$ for the analytic errors. For a forward step it applies to the positive sum including one division.

For clarity, small quantities in the forward probability arrays allow an additional absolute error. One can charge $10^{-300}$ for an elementary underflow. The other recursions operate with $R>0.9$, $m>0.003$, $d\ge5\cdot10^{-9}$, and exponential arguments of magnitude below 126. Even allowing underflow in nearly cancelling differences, a local dot product or nodal sum uses fewer than $10^6$ operations with amplification below $10^{60}$ (the spatial powers are below $e^{30}$, the divisions in (2) cost below $10^{12}$ and all payoffs and their first variations below $10^{12}$). Errors in the forward masses subsequently propagate in total absolute mass by the almost unit row bound below, and errors in $\log R$ propagate backwards with multiplier at most 1. This gives less than $10^{-100}$ total additive effect, absorbed in the slack of the allowances.

### Accumulation

Starting at the last node, `check_rounding` forms

$$
 e_{\rm last}=\left\lceil 2\cdot10^{-14}/m_{\rm last}\right\rceil_{24},\qquad
 e_i=\left\lceil e_{i+1}+2\cdot10^{-15}/m_i\right\rceil_{24},
$$

rounding up to a multiple of $10^{-24}$. Then $r_i=m_i e_i$ bounds the absolute error of $\log R_i$ sitewise by positivity of the recursion. Indeed the next log error gets multiplied by $m_i/m_{i+1}$ before summation, and the fresh log error fits in $2\cdot10^{-15}$ by the preceding estimates. The program checks $r_i<2.2\cdot10^{-12}$.

For the fine grid the raw first and second moment errors in units of the exact $R_i$ are each below $2r_i$ since the corresponding absolute moments are at most 1.5. Dividing by the calculated $R_i$ gives absolute errors below $5r_i$. The first moment has magnitude at most $\sqrt{1.5}$. Including subtraction, squaring and division in (2), the error bounds for $u,w$ are respectively

$$
 e_u=\left\lceil10 e_i/\sqrt{d_i}\right\rceil,\qquad
 e_w=\left\lceil40 e_i/d_i\right\rceil
$$

with a lower-rounded square root and upward rounding to multiples of $10^{-15}$. These bounds also cover the last node. The code checks $e_u<10^{-8}$ and $e_w<10^{-6}$.

Forward propagation uses nonnegative terms. Against the exact discrete surviving masses of Section 6 the relative error in each mass, apart from the negligible absolute allowance above, is bounded by

$$
 \exp\left(4089(2\cdot2.2\cdot10^{-12}+2\cdot10^{-15})\right)-1<1.9\cdot10^{-8}.
$$

This counts the denominator, the powered next value and the fresh arithmetic in each step. The final sums of at most 13001 terms cost under $10^{-14}$ times the absolute sum in rounding. Write $D,F,H,J$ for the four truncated outputs at a node. The allowances used are

| Quantity | Absolute error |
|---|---|
| $1-h$ | $3e_u+2.1\cdot10^{-8}\lvert D\rvert+10^{-10}$ |
| $A$ | $e_w+6\cdot10^{-8}$ |
| $B$ | $3e_w+6\cdot10^{-8}$ |
| $w(s_i,0)$ | $e_w+2\cdot10^{-12}$ |

Indeed $1-u^2$ is nonnegative and changes by at most $(2+e_u)e_u$, so one can replace its unknown exact discrete sum in the relative allowance by $|D|$ with the slack shown. The checked $H\le2$ gives a second moment below 2.01 of the computed $w$ under either set of discrete masses. By Cauchy–Schwarz its first absolute moment is below 1.42. Squaring therefore costs less than $3e_w$ after averaging. The mass error costs less than $4\cdot10^{-8}$ on either of these moments. The allowances include the weak error $10^{-12}$ where needed and truncation by less than $2^{-40}$. An additional check compares the changes of $A$ and $1-h$ on every cell using the drift identity.

Finally `energy` takes the exact binary value $p$ of the computed $R_0(0)$, checks $1<p<1.1$ and uses the log series through degree 21 in $y=(p-1)/(p+1)$ with tail in $[0,3y^{23}]$. The adjustment in (3) is rational. It encloses $P(\gamma)$ using $e_0$ on either side, then `main` subtracts the upper bound on (1) from the lower endpoint and rounds outwards.

## 8. Witness and scale of the deductions

For discovery I used the time-change idea of [skippyssk](https://github.com/lefttosolve2/open-math-agents/pull/229324) and the coarse profile data in [rough93's contribution](https://github.com/lefttosolve2/open-math-agents/pull/251479) as a numerical starting point. I held the initial height from an interpolation and solved approximately for the other 511 heights to make $h(q_j)\simeq q_j$ at the interior breakpoints, with residuals scaled by $1-q_j$. The stored integers are the rounded trial, and the verifier is a separate calculation. Neither convergence of that fit nor exact stationarity is assumed. I wrote this implementation and analysis with Codex (GPT-6).

For orientation the jump, terminal and bulk deductions are respectively about $1.5\cdot10^{-16}$, $9.69\cdot10^{-13}$ and $2.57\cdot10^{-12}$. The remaining width mostly comes from enclosing (3). The rational endpoints printed by the program lie inside the slightly expanded decimal claim.
