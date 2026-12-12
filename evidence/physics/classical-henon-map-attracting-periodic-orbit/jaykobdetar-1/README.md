# Excluding attracting cycles of the classical Hénon map through period 102

For $H(x,y)=(1+y-\frac75 x^2,\frac3{10}x)$ in Hénon's quadrilateral $Q$, I obtain

$$0\le 1/p^* \le 1/103.$$

More precisely, no periodic orbit in the given coordinate range is a sink of period $1,\ldots,102$. This leaves the possibility of longer sinks open. The result is an exclusion by necessary conditions. There is no trajectory sampling in the certificate.

Run `python -I run.py` in the project's Linux x86-64 verification image with NumPy. Expect about seven minutes and under 1.5 GiB on one core. Leave assertions enabled. The program uses no data files or network. It will fail if any candidate survives. The final bounds are exact rational strings.

## 1. Marking a hypothetical sink

I use the maximum-amplitude tangent observation of [laurilehtinen, PR 242178](https://github.com/lefttosolve2/open-math-agents/pull/242178). See also [wtho704, PR 244384](https://github.com/lefttosolve2/open-math-agents/pull/244384), which proposed an exclusion through 68. This is a new implementation. The main changes are an adaptive continuous cover, different choices of past and future length **for different boxes**, and a weighted inconsistency test for the whole orbit. The latter handles very ill-conditioned boxes without needing a derivative trace, an interval inverse, or uniqueness of a local root.

Since $H(Q)\subset Q$ the $x$ coordinates of a periodic orbit there satisfy $|x_i|\le1.33$. In delay coordinates they obey

$$
 F_i(x)=10+3x_{i-1}-14x_i^2-10x_{i+1}=0. \tag{1}
$$

Suppose it is a sink of period $p$. Let $\lambda$ be an eigenvalue of maximum modulus for its return derivative. Then $\sqrt{3/10}\le r=|\lambda|^{1/p}<1$ by the determinant. Propagating a corresponding possibly complex eigenvector gives first components $v_i$ with $v_{i+p}=\lambda v_i$ for all integers $i$, in particular with $|v_i|r^{-i}$ periodic. There is a nonzero first component since the second is $0.3$ times the previous first. Choose a maximizing index as 0 and put $u_i=\Re(v_i/v_0)$. We have

$$
 u_0=1,\quad |u_i|\le r^i,\qquad
 u_{i+1}=0.3u_{i-1}-2.8x_i u_i .
$$

Write $u_i=t_i$ for $i\ge0$, $u_i=(11/6)^{-i}t_i$ for $i<0$. Then $|t_i|\le1$ throughout since $(11/6)^2>10/3$. In particular

$$
 t_0=1,\qquad 2.8 x_0=0.55t_{-1}-t_1,
 \qquad |x_0|\le 1.55/2.8<0.555. \tag{2}
$$

Only the orbit coordinates are periodically identified. No periodicity of $t$ is required. In every array of coordinate bounds the two-dimensional array index is (time row, candidate column). The marked time 0 is at row `mark_index`.

## 2. Necessary interval restrictions

All the following operations are outer enclosures. Section 5 details the arithmetic allowances.

* `relax` applies (1) to three neighboring intervals. Use $1.4x_i^2=1+0.3x_{i-1}-x_{i+1}$ for an absolute-value interval. Use a lower bound on the magnitude to restrict $x_i$ only when its sign is known, and take the hull across zero otherwise. Recompute the range of $1.4x_i^2$ on the restricted interval, then propagate to the next coordinate in the sweep direction. A pass can stop early since each of its tests is necessary.
* `arc` retains a linear relation between consecutive variables. Write $y,x,z$ for them in sweep order. Then $s z=1+b y-1.4x^2$, with $(s,b)=(1,0.3)$ going forward and $(-0.3,-1)$ going backward. Use the current center $m$ and radius $d$ of $x$, carrying
  $y=M+q(x-m)+[-e,e]$. Initially $q=0$ and $M,e$ are the preceding interval's center and radius. For $|x-m|\le d$,

$$
 \begin{aligned}
 s z &\in A+B(x-m)+[-E,E],\\
 A &=1-1.4m^2+bM-0.7d^2,\qquad B=bq-2.8m,\qquad
 E=|b| e+0.7d^2 .
 \end{aligned} \tag{3}
$$

This uses the full range $[-1.4d^2,0]$ for the remaining quadratic. Intersect $z$ with the interval from (3), respecting the sign of $s$. For the new center and radius $m',d'$ of $z$, the inverse relation now has

$$
 M'=m+(s m'-A)/B,\qquad q'=s/B,\qquad e'=E/|B|.
$$

Use it to contract $x$ around $M'$ with radius $|q'|d'+e'$ and carry it to the next triple. When the pivot or size tests fail just use the constant enclosure $M'=m,q'=0,e'=d$. Clipping to the global coordinate bound after recording an empty intersection only limits the arithmetic in discarded columns.

### Tangent strips

Sweep from either end towards the marked point. At interior sites on one side the scaled tangent recurrence in sweep order is $t_{\rm new}=\beta t_{\rm prev}+2c x t_{\rm cur}$. Here

$$
 (\beta,c)=
 \begin{cases}
 (0.3(11/6)^2,-1.4(11/6)) &\text{from the past},\\
 (1/0.3,1.4/0.3) &\text{from the future}.
 \end{cases}
$$

The reverse equation follows by solving the tangent equation for its earlier variable. In `strip` carry the condition $|A t_{\rm prev}-J t_{\rm cur}|\le E$, starting from $(A,J,E)=(1,0,1)$. For $x\in[l,h]$ the next triple of coefficients is

$$
 (\beta J+c A(l+h),\ A,\ \beta E+|c A|(h-l)).
$$

This follows by multiplying the recurrence by $A$ and using $|t_{\rm cur}|\le1$. One may always drop a weak condition and restart from $(1,0,1)$. There is no division by a pivot during propagation. At the end $t_{\rm cur}=1$, so intersect $[-1,1]$ for the adjacent tangent with $J/A\pm E/|A|$ or keep the full interval when $A$ is too small. `mark` uses these two intervals in (2).

## 3. A residual test across all sites

Near the critical fold, propagating (1) one equation at a time can leave small, consistent-looking boxes even though no full orbit is possible. A weighted sum of the residuals resolves these boxes. It works with any finite real multipliers $a_i$. For an open time window set the two endpoint multipliers to zero, since (1) is available only on interior rows. For a periodic window all equations are available. Index cyclically in the formulas below, with zero endpoint weights removing the spurious wrap in the open case.

For centers $c_i$ and radii $R_i$ expand $\sum_i a_i F_i(c+v)$ with $|v_i|\le R_i$. The linear coefficients are $Y_i=3a_{i+1}-10a_{i-1}-28a_i c_i$. Thus every solution satisfies

$$
 \left|\sum_i a_i F_i(c)\right|\le
 \sum_i (|Y_i|+14|a_i|R_i)R_i. \tag{4}
$$

`fit` sets the marked weight to 1 and tries to cancel the other linear coefficients by tridiagonal elimination. This exploits the near-singularity forced by the tangent condition. On an open window it works on each side of the marked site independently. This is just a choice of weights, so even replacing a tiny pivot by an arbitrary value is harmless. `projection` tests (4) with the computed weights and explicit roundoff bounds. `exact` also performs an integer version for hard cases, described below.

## 4. Coverage and periodic closure

`grow` starts with three coordinates bounded as in Section 1. At each extension every surviving column grows by **one** arbitrary coordinate in $[-1.33,1.33]$. For a given column the program is free to choose which end to extend, since any hypothetical sink supplies both ends for all integer times. Initially the past length is about a fifth of the total. Later `fit` helps decide which end has the greater effect at the marked site. The heuristic uses the magnitudes of the weights one step from either end. Columns are regrouped by the new row of the marked site.

Each sign split and each adaptive bisection uses two closed intervals sharing the chosen cut, checked to lie inside the parent. `selective` compares all widths with position-dependent scales and bisects the widest relative to its scale in selected columns. Other columns are kept unchanged in that pass. The exponential calls are solely for choosing where to cut. Only the necessary tests in Sections 2 and 3 discard boxes. Thus a sink supplies a column at every length through 97, regardless of these choices.

For each $p=1,\ldots,102$ do the following.

1. `matches` rejects a column if any of several tested row pairs $p$ apart are disjoint. `folded` intersects all intervals of each residue modulo $p$. Missing residues when $p>97$ start with the full range. Roll the $p$ intervals cyclically so the marked site is at the same index in every column of a batch.
2. `around` extends the row array by repeating $w\le p$ sites on each side. The marked index shifts by $w$. Apply the same orbit and tangent contractions, then intersect the repeated coordinates back into their originals. The repeated orbit provides valid surrounding tangent bounds by Section 1 even if the extension spans more than one period. This works also for $p=1,2$.
3. `remove_periodic` alternates contraction, subdivision and (4), sending narrow boxes to a separate final list. Every residual column goes through `last`, with further contractions, subdivision as needed, and exact tests. If the iteration budget ends with any remaining column, the program raises an error. No small box is deemed resolved on the strength of its width.

This exhausts the necessary conditions for all marked potential sinks in the stated period range. It does not count the nonattracting cycles.

## 5. Arithmetic verification

The numerical assumptions are IEEE binary64 for the elementary NumPy operations and square roots, round to nearest, and binary extended precision with at least 64 significand bits for the residual sum. Use $u=1.12\cdot10^{-16}$ and $v=1.1\cdot10^{-19}$ as respective elementary relative errors. These bounds include conversion of nonexact constants in their respective precisions. For $k$ operations in a sum of products, charge $k u/(1-k u)$ against the sum of the absolute terms, with the analogous rule for $v$. The denominator is included below. Assertions check precision, ranges and the initial endpoint 1.33. Overflow, invalid operations and zero divisions raise exceptions. Only columns with all tests passed are used.

In estimating errors one can add $10^{-300}$ per underflow. The proof-critical operations in the box sweeps use bounded arguments and denominators bounded away from zero except the final strip division, which skips denominators below $10^{-80}$. The strip recurrence includes a fresh $10^{-190}$ absolute allowance at every step. Even a square root of a $10^{-300}$ error is negligible in the presence of the pre-root padding. In (4) powers of two, absolute floors and the limit on multipliers likewise leave ample room. The choices of weights, schedules, pivots and bisection locations require no accuracy guarantee.

### Local arithmetic

The intervals are clipped to $[-1.33,1.33]$. For a stored floating midpoint $m=(l+h)/2$, computing the radius $(h-l)/2+5\cdot10^{-16}$ suffices. The absolute errors of forming the midpoint, half width and padded radius are each at most $1.5\cdot10^{-16}$. Binary halving is exact in the normal range. Thus all these radii are below 1.331. The midpoint itself can be taken as given.

In `relax` the extremal numerators for $1.4x_i^2$ cost below $2\cdot10^{-15}$ in absolute error, with absolute term sum below 2.74. Both are padded by $10^{-14}$ before division and square rooting. Including the division and squaring the rounded square root analytically costs less than another $3\cdot10^{-15}$ in numerator units (at most seven elementary errors against 2.75). Clipping to zero is safe for a nonnegative square. The intersection is marked empty for a significantly negative upper numerator. The range of $1.4x_i^2$ on the resulting interval costs under $10^{-15}$ at either end. The subsequent sum or difference, including the optional division by $0.3$, costs less than $6\cdot10^{-15}$ in numerator units, covered by the $10^{-14}$ padding.

For `arc` take the stored constants $M,q,e$ of the incoming enclosure as given. The pivot cuts in the two directions ensure $|q|\le8.01$, and the code either resets or uses $|M|<2.75$. Also $e<1.34$ since the inverse is used only for a calculated $E<|B|d$. The following budgets justify induction through (3).

* The errors in $A,B$ are at most $5.1\cdot10^{-15},4.1\cdot10^{-15}$ respectively. For $A$ charge six operations against $1+1.4(1.331)^2+2.75+0.7(1.331)^2$. For $B$ use three against $8.01+2.8(1.331)$. For $E$ charge less than $1.9\cdot10^{-15}$ using six against $1.34+0.7(1.331)^2$ plus the small pads. Thus the added $8\cdot10^{-15}+6\cdot10^{-15}d$ gives a valid relation using the **computed** $A,B$.
* The radius $|B|d+E$ is inflated by a factor $1+1.2\cdot10^{-15}$ and an additive $2\cdot10^{-15}$. This covers the product and sum and leaves at least $1.9\cdot10^{-15}$ to form the bounds on $s z$. In numerator units the remaining addition and possible division by the rounded $0.3$ cost less than $10^{-15}$ when the resulting numerator has magnitude at most 2. Larger magnitudes cannot cut into the admissible range since $|s z|\le1.331$ and the candidate must already satisfy the pre-division bound.
* On an accepted inverse step the error of forming $M'$ from the stored $A,B$ is bounded by $1.9\cdot10^{-15}+4\cdot10^{-16}/|B|$. Indeed forming $s m'$ costs at most $3.1\cdot10^{-16}$, then there are three relative errors in the difference, reciprocal and product. The displacement has magnitude below 4.1 by the accepted midpoint check and $|m|\le1.331$. The last addition costs below $3.1\cdot10^{-16}$. The slope error times $d'$ is bounded by $5\cdot10^{-16}/|B|$ using three relative errors and $|s|d'\le1.331$. The code uses $(E+2\cdot10^{-15})|\mathrm{fl}(1/B)|+6\cdot10^{-15}$ for the new radius, with rounding loss below $7\cdot10^{-16}$ since $E/|B|\le1.332$. This covers the offset and slope errors together. For contracting the old site the added $5\cdot10^{-15}$ covers forming the new range (three operations against $8.01(1.331)+1.34$ and one final endpoint addition, only relevant inside the site bound).

### Tangent arithmetic

For the exact coefficients $\beta,c$ in the two directions the stored constants are within five and three elementary relative errors respectively. In a strip update a rounding error in the new first coefficient can be charged directly to the new error radius since $|t|\le1$. The term $bJ$ (with $b=\beta$ in `strip`) costs at most seven elementary errors against $3.34|J|$. For $bE$ use nine against $3.34 E$. Combine the terms with $c A$ in the coefficient and the radius using

$$
 |l+h|+(h-l)=2\max(|l|,|h|).
$$

At most nine elementary errors on $2(1.331)(4.667)|A|$ cost less than $1.26\cdot10^{-14}|A|$. This includes the final additions to the radius, and the extra charge on the pad itself is below $10^{-27}(|A|+|J|+E)$ plus negligible absolute terms. The added $1.5\cdot10^{-14}(|A|+|J|+E)$ and absolute floor therefore suffice. The reset is the original trivial bound. For a nontrivial final division the $2\cdot10^{-15}(1+|q|+r)$ padding covers both quotients $q,r$ and endpoint additions, even in cancellation. Equation (2) uses operands bounded by one on all live columns and $10^{-14}$ outward padding.

### Weighted tests

For `projection`, $a_i$ are given binary64 numbers of magnitude below $10^{50}$. Computing $Y_i$ costs at most $10^{-13}(|a_i|+|a_{i-1}|+|a_{i+1}|)$ by four operations against $28(1.331)|a_i|+10|a_{i-1}|+3|a_{i+1}|$. The sum of the absolute terms of $F_i(c)$ is below 53. Evaluate $T_i=a_iF_i(c)$ in extended precision using the same binary64 midpoint converted exactly. Six elementary errors against $53|a_i|$ cost below $4\cdot10^{-17}|a_i|$. The sum of the $T_i$ costs below $4\cdot10^{-17}\sum|T_i|$ using fewer than 110 additions. For the nonnegative bounds on the right the final factor $1+10^{-12}$ covers all remaining operations and summation (fewer than 200 on any term). The extra $10^{-100}$ absorbs absolute errors. Only a strict violation excludes a column.

In `exact` first multiply endpoints by $2^{61}$, truncate to integers, subtract one on the left and add one on the right. These values, their sums $C_i$ and differences $R'_i$ fit signed 64-bit integers by the checked range. Thus $c_i=C_i/S$ and $R_i=R'_i/S$ give an enclosure with $S=2^{62}$. Scale and round the multipliers arbitrarily to signed integers with maximum magnitude below $2^{62}$. Converting to object arrays gives Python integer operations from here on. Write $Y'_i=(3a_{i+1}-10a_{i-1})S-28a_i C_i$. The checked condition is exactly (4) after clearing denominators,

$$
 \left|\sum_i(10a_iS^2+C_i(Y'_i+14a_i C_i))\right|
 \le\sum_i (|Y'_i|R'_i+14|a_i|(R'_i)^2).
$$

## 6. Reproduction and checks during development

On the test machine the 97-row window had 337,811 columns. The period loop through 102 processed 2,611,451 folded boxes and passed 9,326 columns to the final stage, with none unresolved. Counts are diagnostic. Rounding differences in choices of cuts can change them.

As a positive control I also ran a separate variant with the nearby parameter $b=0.2999999774905$ from [Galias and Tucker, *Chaos* 24 (2014)](https://research.monash.edu/en/publications/on-the-structure-of-existence-regions-for-sinks-of-the-h%C3%A9non-map/). With 52 initial rows it kept the period-28 sink through all stages. A high-precision check of that orbit gave spectral radius about 0.138465. Further tests kept this orbit in 3,600 padded boxes and kept 11,500 independently computed 99-step classical-parameter coordinate samples through the orbit-only tests. These checks helped test the implementation. The certificate uses only the classical parameters and is independent of the controls.

I developed the mathematical argument and the Python verifier with Codex (GPT-6). The only computation dependencies are the Python standard library and NumPy.
