# A weighted variation bound for the Lorenz flow

I obtain the following enclosure for the largest physical Lyapunov exponent at $(10,28,8/3)$, using natural logarithms per unit flow time.

$$
 0.905219\le \lambda_1\le 0.906064.
$$

The claimed width is 0.000845. The endpoints are finite decimals interpreted as rationals. Run `python3 -I run.py` with the project dependencies and assertions enabled. The last JSON line gives the recomputed interval. The program needs no data files.

The main idea is to propagate smooth probability densities on **separate** expanding arcs. A single mass potential and an array of prices for their variation give a telescoping inequality. This works uniformly over the possible arcs, so there is no need to bound the mixing time or identify a particular one-dimensional quotient. To resolve the log derivative, use a separate integration by parts to remove its linear fluctuation about a verified chord, and concavity comparisons near the singularity. The averaging grid has 19,200 cells with 96 finer strips per cell.

### Provenance

This is a modification of the Apache-2.0 Lorenz flow code by **skippyssk**, [PR 239302](https://github.com/lefttosolve2/open-math-agents/pull/239302), `skippyssk-1/run.py`, Git blob `e6757618e46ae52a707bf95eae8d08655d756dec`. The interval Taylor and Lohner routines, the section and cone design, saddle strategy, box subdivisions and numerical inverse search are adapted from that work. I also compared [PR 257248](https://github.com/lefttosolve2/open-math-agents/pull/257248). The proof here does not assume either claimed interval. All flow bounds used here are computed in this file. Changes include fixing the ribbon polynomials as dyadics, checking intervening crossings and fold orientations, guarding the exit $V$ bound for long transits, tightening and auditing frame and fiber enclosures, propagating gradients of the return time, testing the expansion at finer resolution, and replacing the original Ulam argument. The rationale below is for this version.

## A local inequality for a whole sequence of returns

Use the tilted coordinate $u$ specified below, scaled to $[0,1]$. A **leaf** is one of the smooth arcs obtained by advancing a short initial curve in the expanding cone, cutting at the separatrix and keeping the branches separate. Give it density $h$ with respect to $du$, extended by zero at and beyond the ends of the arc. Initially take a nonnegative smooth bump vanishing at both ends, of integral one. On return the projected map along the arc is denoted by $f$ and the new density at $f(u)$ is $h(u)g(u)$ with $g=1/|f'|$. The two images keep their own densities, even if their projections overlap. Since $g$ tends to zero at a cut, no endpoint jump is created.

Use equal source cells $I_i$ of length $1/N$. The flow calculations give

* an upper bound $g_i$ on $g$ throughout the cell, over all admissible leaves,
* an upper bound $d_i$ on $|g'|$ on its part outside the central strip, including mixed cells,
* a bound $g_*$ on $g$ in the strip, where $g$ is monotone on either side of the cut,
* a set of possible target cells $S_i(u)$ containing the true target, for almost every $u\in I_i$ and every such leaf.

Take $V=\sum_h\int|h'|$ at a given generation. The density on each arc has supremum at most half its variation. On either side of the cut $g$ has variation at most $g_*$ in the central strip, so summing $\int h\,|g'|$ there costs at most $g_* V$. All the densities are absolutely continuous, including at cut endpoints by the integrable derivative bound. Consequently
$$
 V_{\rm next}\le(\max_i g_i+g_*)V+\max_i d_i .
$$
The coefficient is checked strictly below 1. This simple estimate suffices for bounded variation uniformly in the number of returns.

### A weight for variation and a potential for mass

We want an upper bound on the long-time mean of a signed observable $W$. Suppose a step function $w$ dominates $W$ up to an integrated excess at most $e V$ at any generation. For a piecewise constant function $q$ let
$$
 \bar q_i=N\int_{I_i}q,\qquad
 A_i(q)=\sup_{s\in I_i}\left|\int_{i/N}^s(q(x)-\bar q_i)\,dx\right|.
$$
An integration by parts on each cell gives
$$
 \int_{I_i}h q\le \bar q_i\int_{I_i}h + A_i(q)\int_{I_i}|h'|.
$$
The primitive vanishes at both cell boundaries. No hypothesis that a leaf covers the full cell is needed.

Choose real numbers $v_i$ and nonnegative numbers $b_i$. Use
$$
 U(u)\ge\max_{j\in S_i(u)}v_j + d_i\max_{j\in S_i(u)} b_j,\quad
 M_i=\max_{u\in I_i,\ j\in S_i(u)} b_j,\qquad
 M_*=\max_{i\text{ meeting the central strip}} M_i .
$$
We choose the right side with the second term rounded up. In particular $v(f(u))+d_i b(f(u))\le U(u)$. The derivative of the new density, integrated with weight $b$, is bounded by
$$
 \sum_{h,i}\left(M_i g_i\int_{I_i}|h'|+d_i\int_{I_i} b(f(u))h(u)\,du\right)+g_*M_*V.
$$
This follows by the product rule for $hg$, with change of variable cancelling the output derivative factor. Define
$$
 H=\sum_{h,i}\left(v_i\int_{I_i} h + b_i\int_{I_i}|h'|\right).
$$
If the following inequalities hold componentwise,
$$
 b_i\ge A_i(w)+ A_i(U)+e+g_* M_*+g_i M_i ,
$$
the expected observable plus $H_{\rm next}-H$ is at most
$$
 L=\max_i\big(\bar w_i+\bar U_i-v_i\big).
$$
All coefficients of the input variation have cancelled or become nonpositive. Summing in time and using $H\ge\min v_i$ proves the upper bound $L$ on the limsup of the expected averages. This direct inequality avoids both stationary-vector error and a mixing-rate estimate.

`Envelope.bound` finds trial values by relative value iteration and an iteration on the $b_i$. Only the final inequalities are used. A residual correction is proposed, then checked again with outward rounding. Lack of convergence can worsen the bound but cannot invalidate a successful verification.


## Section and coordinates

Use the downward section $z=27$ and orthonormal coordinates
$$
 (x,y)=s(44,117)/125+t(117,-44)/125 .
$$
Fold the left return by the symmetry $(x,y,z)\mapsto(-x,-y,z)$. Use the ribbon
$-9.75\le s\le 9.45$, $|a|\le0.003$, $a=t-t_0(s)$. In this description the code's binary64 endpoints are taken as exact. The three polynomials $t_0,p,m_s$ are given explicitly in `design_candidate_ribbon`. They and the trial center $s_\Gamma$ were obtained by rounding numerical fits. The proof makes no accuracy assumption about the fits. The tilted coordinate is
$$
 \hat s=s-p(s)a,\qquad u=(\hat s-\hat s_{\min})/L,\qquad
 L=\hat s_{\max}-\hat s_{\min}.
$$
The program bounds $p,p'$ on a covering mesh, takes the padded limits of $\hat s$, and checks the two symmetry copies are disjoint by $t_0(s)+t_0(-s)>2$. It also checks the sign and expansion of the return in this projected coordinate. Here $f'$ denotes the derivative on each individual curve, which can depend on both point and slope.

The tangent cone is within $4.5$ degrees of $(1,t_0'(s))$. Its slopes are bounded by tangent addition. For a folded derivative $J$ and slope $m$, take the image slope to be $(J_{21}+J_{22}m)/(J_{11}+J_{12}m)$. Both the forward cone and strict trapping in the ribbon are checked, either directly or using the intermediate exit wall. The section is transverse, as verified using $xy-72$. The explicit expanding coordinate is increasing along positively oriented cone vectors and the projected map has one decreasing branch and one increasing branch. Use the observable
$$
 \phi=\log |f'|=\log\left|
 \frac{\nabla\hat s(s_1,t_1) J(1,m)^T}{\nabla\hat s(s,t)(1,m)^T}\right|,
 \qquad \nabla\hat s=(1-p'a+pt_0',-p).
$$
The auxiliary polynomial $m_s$ and associated covector expansion are used to guide subdivisions. The denominator is bounded away from zero. The other observable $\tau$ is elapsed time. The orientation for the fold is the one that lands in the ribbon, identified in the independent fiber calculation by the residual being within 1 of its graph. Since the reflected graph is separated by more than 2, a successful test cannot select the opposite fold.

### Flow enclosure outside the central strip

The main components inherited from [the original certificate](https://github.com/lefttosolve2/open-math-agents/pull/239302) are the interval integration routines and the analytic saddle comparison. All required enclosures are recomputed. The outer region starts at distance $0.30$ from $s_\Gamma$. In the collar between distances $0.0005$ and $0.30$ the first leg reaches a wall of the saddle cylinder described below. After reflection if necessary, the last leg uses a common table of wall rectangles. `_verify_rect_covered` checks whole rectangles by slicing at tile endpoints. The derivatives compose via
$$
 D^2(B\circ A)[v,w]=D^2 B[DAv,DAw]+DB\,D^2A[v,w].
$$
Time gradients compose by addition with the second gradient pulled back through the first derivative. The lists of input rectangles start with adjacent shared boundaries. Bisection retains both children and every covering pass must finish with no unproved rectangle.

Here are details for auditing the integrator. For the vector field $F$, the variational equations used with the state $X$ are
$$
 \dot M=DF(X)M,\qquad
 \dot H_{ab}=DF(X)H_{ab}+D^2F[M_a,M_b].
$$
Taylor coefficients follow by ordinary convolution of the two quadratic products of the field, with division by $j+1$ at step $j$. Computing the remainder coefficient over a whole-step enclosure bounds the Lagrange remainder. The preliminary enclosure uses the integral equation with a strict box inclusion, with linear bounds for the variations. The Lohner representation keeps the state and derivative remainders in moving linear frames. A proposed frame $Q$ is just a matrix of exact floats. If $\epsilon=\|Q^TQ-I\|_\infty<1$, then
$Q^{-1}=(I+Q^TQ-I)^{-1}Q^T$, so the correction to $Q^T$ is bounded columnwise by $\epsilon/(1-\epsilon)$ times the maximum modulus in that column. The mean-value improvement for a derivative uses a center derivative plus the second derivative enclosure times the initial displacement.

The optional change of initial variations by $c_a F$ amounts to flowing the initial point an additional linear time $\sum c_a \xi_a$ in the input coordinates. The corresponding second initial variation is $c_a DF\,B_b+c_b DF\,B_a+c_ac_b DF\,F$, with $B$ the trial input basis. It leaves the projected return and its derivatives unchanged, and one adds $c$ back to the return-time gradient. For mean value tightening at fixed time the derivative of $M_a$ with respect to the unshifted input coordinate $b$ is $H_{ab}-c_b DF\,M_a$. All basis changes use the actual input matrices, with their inverses enclosed.

For a section with normal $n$ at exit, the first time derivative is $T_a=-n^TM_a/(n^TF)$ and the projection is $P=I-Fn^T/(n^TF)$. The two return derivatives are $PM$ and
$$
 P(H_{ab}+DF\,M_a T_b+DF\,M_b T_a+DF\,F T_aT_b).
$$
The crossing interval has opposite endpoint signs and a one-signed normal derivative, and is narrowed using interval Newton steps. The state projection uses the mean value theorem along the flow, with ratios of the other field components to the normal component over the crossing tube. To exclude an earlier downward section hit, `no_return` checks every advancing enclosure. It must miss the section, cross only upwards, or start at or below the section and have strictly negative normal velocity at that level. For the wall center test it can also end strictly above with strictly negative normal velocity at that level. A downward crossing would then require a later upward one inside the same step. On the initial descent to the lid or wall only the cases keeping the orbit below the section are used. The saddle and the final bracket of the wall leg stay below it. Failed candidate data never supply a flow bound.


## The central strip

These are details of the saddle comparison used in `certify_saddle_cylinder`, `certify_core_and_collar` and `certify_core_lid_hessian_and_monotonicity`. Write $\alpha,\delta=(-11\pm\sqrt{1201})/2$, $c_1=1+\alpha/10$, $c_2=1+\delta/10$, $\gamma=10/\sqrt{1201}$. With $x=U+V,\ y=c_1 U+c_2 V$, the vector field becomes
$$
 F_U=\alpha U-\gamma z(U+V),\quad F_V=\delta V+\gamma z(U+V),\quad
 F_z=q-\beta z,\qquad q=(U+V)(c_1U+c_2V),\quad\beta=8/3.
$$
The core consists of the physical $s$ interval from $s_\Gamma-0.0005$ to $s_\Gamma+0.0005$ with the same rounded endpoints used to start the collar. The interval solver takes the core to $z=5$. Work in $|U|\le 0.5$, $|V|\le 0.08$, $V^2/10\le z\le 5$. The $V$ sides and top point inwards. On the lower face $\dot z-V\dot V/5$ is positive except at the origin. Indeed there it is at least $2.18U^2-0.91|UV|+3.00V^2$ by substitution, since $z\le0.00064$. The only possible exits are the two $U$ walls.

### Stable graph and times

For each $(V,z)$ in this base there is a unique staying point $U=\psi(V,z)$. For $V\ne0$, put $R=U/V$. It satisfies
$$
 R'=(\alpha-\delta-2\gamma z)R-\gamma z(1+R^2).
$$
Use the cubic $\eta_s(z)$ with coefficients `a1,a2,a3`. On $R=\eta_s(z)\pm0.005$ the derivative of $R-\eta_s(z)$ points strictly out of the strip, by `waz_margin`. The residual at $\eta_s$ uses the bound for $q$ on the entire strip. Inside, $V$ decays exponentially with fixed sign. The two sets of initial ratios escaping through the respective sides are relatively open and contain the two endpoints. Connectedness gives a staying solution, which converges to zero by the equation for $z$. For $V=0$ take $U=0$.

Here are the uniqueness and regularity details. In the whole cylinder the tangent cone
$|\xi_V|\le0.12|\xi_U|,\ |\xi_z|\le0.28|\xi_U|$ is strictly invariant and $|\xi_U|$ expands at logarithmic rate at least `nu_lo`. These are the differential inequalities on the two faces in `mv_margin,mz_margin`. The difference of two trajectories satisfies the variational equation at their midpoint because $F$ is quadratic. Initial differences along $U$ therefore cannot stay bounded unless zero. The local stable manifold theorem gives a smooth stable sheet at the origin. Its pullback along a staying orbit is transverse to the $U$ direction by this same expansion. It gives the graph locally, including one-sided limits on the base boundary. To see the continuity used here, take limits of staying points and use uniqueness. All the constructed staying orbits converge uniformly into a local stable neighborhood by the exponential estimate above.

The slope bounds $|\psi_V|\le S_V=0.08$, $|\psi_z|\le S_z=0.006$ follow by propagating back from near zero. For $A=(F_V,F_z)$ and $P=D\psi$, differentiate $F_U=P A$ along the graph to get
$\dot P=D_{V,z}F_U+(\partial_UF_U)P-P(D_{V,z}A+A_U P)$.
The tests `sv_check,sz_check` give strictly outward flow for this equation on each face in forward time. The tangent plane is horizontal in these graph coordinates at the origin.

With $w=U-\psi(V,z)$, subtraction of the graph equation gives $\dot w=\mu w$, where
$$
 \mu=\alpha-\gamma z-\psi_V\gamma z-
 \psi_z[c_1(U+\psi)+(c_1+c_2)V].
$$
The bounds `mu_lo,mu_hi` are positive. The lid coordinate $w_0$ changes sign across the core and is strictly increasing along the cone, with $dw_0/d\hat s\ge D>0$ (`dw_dshat_lo`). Thus there is a single cut if the arc spans the core. Off the cut the transit time satisfies
$$
 \frac{\log((0.5-\|\psi\|_\infty)/|w_0|)}{\mu_+}
 \le T\le \frac{\log((0.5+\|\psi\|_\infty)/|w_0|)}{\mu_-}.
$$
The lower bound evaluated at the maximum possible $|w_0|$ gives `T_min_core`. Scalar comparison gives the exit ranges for $z,V$. In particular for $c=-\delta-5\gamma>0$ take $v_e=5\gamma(0.5)/c$ and use
$|V(T)|\le v_e+(\max(v_e,\sup|V(0)|)-v_e)e^{-cT_{\min}}$.
Taking this maximum is important when the lid bound is smaller than $v_e$.

### Expansion, curvature and monotonicity

Parametrize an input arc by $s$. At the lid start $\xi=\partial_s X$ with $\xi_z=0$, and set $\Omega=F\wedge\xi$ in component order $(Uz,UV,Vz)$. Along the flow at fixed time,
$$
 \dot\Omega=
 \begin{pmatrix}
 J_{UU}+J_{zz} & J_{zV} & J_{UV}\\
 J_{Vz} & J_{UU}+J_{VV} & -J_{Uz}\\
 J_{VU} & -J_{zU} & J_{VV}+J_{zz}
 \end{pmatrix}\Omega=B\Omega,\qquad J=DF .
$$
The code checks the initial tangent cone above and the wedge cone $|\Omega_2|\le0.35|\Omega_1|$, $|\Omega_3|\le0.25|\Omega_1|$. Face inequalities `cone_v_margin,cone_vz_margin` give invariance. The logarithmic rates of $|\xi_U|,|\Omega_1|$ are denoted by $\nu,\omega$ with the respective bounds in `sad`. At the positive wall $z_w'=\Omega_1/F_U$, and $dV_w/dz_w=\Omega_2/\Omega_1$. For the negative wall reflect first and reverse the input parameter. We work from the cut outwards. Let $k=d\hat s_1/dz_w$ for the last leg on the exit curve. The wall table verifies $k>0$, hence
$$
 |f'|=\frac{k|\Omega_1(T)|}{F_U(T)|\hat s'|},\quad
 C_-e^{\omega_-T}\le |f'|\le C_+e^{\omega_+T}.
$$
Here `pref_1d_lo,pref_1d_hi` use $|\Omega_1(0)|=|F_z(0)\xi_U(0)|$. In particular $g\to0$ at the cut.

To bound second derivatives, the surface swept by the arc is locally $V=H(U,z)$ since $\Omega_1\ne0$. Its gradient is $P=(-\Omega_3,\Omega_2)/\Omega_1$. Set $A=(F_U,F_z)$, $C=F_V$, $D_*A=D_{U,z}A+A_VP$. Write $\widetilde D^2$ for the ambient Hessian evaluated on the two graph tangent vectors. Differentiating $C=P A$ twice gives for $K=D^2H$ along the characteristic
$$
 \dot K=(C_V-P A_V)K-K D_*A-(D_*A)^tK+\widetilde D^2C-P\widetilde D^2A .
$$
Initially $H_{UU}$ comes from differentiating the lid curve twice using $U$ as parameter. The two remaining entries are obtained from the first derivative of $C=P A$, dividing by $F_z$. For the vector of absolute entries $(|H_{zz}|,|H_{Uz}|,|H_{UU}|)$ the upper differential inequality has diagonal `da_hi,db_hi,dc_hi`, nonnegative off-diagonals `ab_hi,ba_hi,bc_hi,cb_hi`, and forcing `fa_hi,fb_hi,fc_hi`. The code checks the resulting strict inward inequalities at bounds $(2.5,2,1.5)$, then uses scalar comparison on the first components of the wedge ratios and Hessian to reduce the bounds at exit. This supplies both the curvature of the next arc and a bound on the positive part of $d\log k/dz_w$.

Finally set $Z=\|\partial_s\Omega\|_\infty/(|\xi_U\Omega_1|)$ with the derivative taken at fixed time. Differentiating the wedge equation gives forcing $(DB[\xi])\Omega$. After normalization its three bounds are `f1,f2,f3`. The maximum diagonal plus absolute off-diagonal row sum of $B$ is bounded by `muA_inf`. Thus $D^+Z\le f_{\max}-(\nu_-+\omega_- -\mathrm{muA\_inf})Z$. The lid data `z0_1,z0_2,z0_3` bound the differentiated wedge initially. Scalar comparison gives `Z_T`. Differentiate the expression for $\log |f'|$ along the arc and divide by $|\xi_U(T)|$. The term from the variation of exit time is $-\omega/F_U$ by $T'=-\xi_U(T)/F_U$ in the outward parametrization. The remaining terms are bounded above by

* `Z_T` from the fixed-time wedge derivative,
* `wall_term` from $\log k-\log F_U$ along the wall, using $|\Omega_1(T)/\xi_U(T)|\le\sup|F_z(0)|\exp((\omega-\nu)_+ T_{\min})$. Here $(\omega-\nu)_+$ denotes the **upper bound**, strictly negative, after cancelling $J_{UU}$,
* `shat_term` from $\log|\hat s'|$, using the input curvature bound and the growth of $|\xi_U|$.

Their sum is strictly less than $\omega_-/\sup F_U$ by `mono_margin_full`. Hence $g$ is increasing away from the cut on each side throughout the physical core.


## From the flow boxes to the one-step inequality

### Curvature, inverse Jacobian and inverse thresholds

For tangent $(1,m)$ with $t''=\kappa$, let $(S,T)$ denote the output in $(s,t)$ coordinates, with derivatives taken along this curve. Its outgoing curvature is $(S'T''-T'S'')/(S')^3$. The coefficient of $\kappa$ in the numerator is $\det J$ for the section map. In addition to direct bounds one can use
$|\det J|=\exp(-(11+\beta)\tau)|F_z({\rm in})/F_z({\rm out})|$
by the volume equation and transverse projection. A 2000-cell array of local curvature bounds is proposed by iteration. `distortion_bounds` explicitly checks that the initial graphs are included and that every contributing input box propagates into the allowed curvature range at every possible output. The central calculation checks the graph Hessian conditions using the resulting input bound.

Write $X=\hat s$ along the input, $Y=\hat s$ along the output. Then $g=|X'/Y'|$ and
$$
 |dg/du|=L\frac{|Y''X'-X''Y'|}{|Y'|^2 X'}.
$$
To avoid loss in this bound, combine the terms containing $\kappa$ before enclosing them. The resulting arrays bound $g$ and $|g'|$ as required above. Every possible target cell is also bounded from the direct two-dimensional images.

For each fixed $a\in[-0.003,0.003]$, $s\mapsto\hat s$ is increasing. The interval $[s_{\min}+0.001,s_{\max}-0.001]$ of $\hat s$ lies in the common domain since $\sup|p|\,0.003<0.001$. On each side of the cut consider the inverse threshold for the output level $j/n$, $n=9600$. If the level is beyond the range on a branch, clip the inverse to the corresponding branch endpoint. For the decreasing branch these thresholds decrease with $j$ and for the increasing branch they increase. Arrays $[A_j,B_j]$ and $[C_j,D_j]$ enclose the two thresholds uniformly in $a$. In particular the sources possibly landing in target cell $j$ belong to
$$
 [A_{j+1},B_j]\ \cup\ [C_j,D_{j+1}].
$$
This inclusion holds for an arbitrary leaf by choosing the residual $a$ separately at each point.

Here is the verification in `cover_preimages`. A numerical RK4 calculation only proposes a location. On a fiber $\hat s=x_*$ the displacement from a chosen center obeys
$$
 (1-p'(\zeta)a+p(s_c)t_0'(\theta))(s-s_c)
 = x_*-\hat s_c+p(s_c)(t-t_c).
$$
This is a finite difference identity with intermediate arguments between $s_c$ and $s$. The initial bracket comes from $\sup|p|\,0.003$, then the local polynomial range. `_fiber_to_lohner` bounds the constant and slope on the right after division. Using $|t-t_c|\le |a-a_c|+\sup |t_0'|\,|s-s_c|$ gives the thin parallelogram in that routine. Here $a_c=t_c-t_0(s_c)$ includes the explicitly bounded center residual. Intervals in $a$ cover the full width even when subdivided. Every successful fiber integration verifies both the output interval and fold. Two such tests put the cut within $0.000011$ of $s_\Gamma$ in the $\hat s$ coordinate for **all** residuals, so the branch of a successful candidate is fixed.

In normalized coordinates let the candidate return lie in $[l,h]$. On an increasing branch the inverse is between the candidate minus $(h-j/n)_+/m$ and the candidate plus $(j/n-l)_+/m$, with $m$ a lower expansion bound throughout this displacement. On a decreasing branch interchange the two displacements. This follows by comparison up to the given threshold or the end of the branch, including the clipping convention. The code intersects with the known bound on the cut and checks the region supplying $m$ contains both the start and the resulting interval. Gaps left by unsuccessful candidates are enclosed by monotonicity and the outer bounds. All levels used for proof are the exact $j/n$.

We double the number of cells to $N=19200$. Intervening inverse levels can always be enclosed by the hull of their neighbors. When this hull is in the common domain and strictly outside the possible core on the correct side, both neighboring levels are actually attained on each constant-$a$ curve. The inverse on this segment has absolute second derivative $|g'|g$. The midpoint interpolation error is at most $\max_i(d_i g_i)/(8n^2)$, with the maximum over cells meeting the hull. This is `twice`. Other estimates are inherited from the corresponding parent cell, with both children of every possible target included.

### Enclosing the observables

The two signed tests use $W=\phi-\eta\tau$ and $-W$ at a fixed binary64 $\eta$ near $0.90566$. The third uses $-\tau$ with a coarse lower bound on $\tau$. For the first two, `centers` certifies a state return, first derivative and time for the center of each noncentral input rectangle in $(s,a)$. In `global_refine` and `refine` the Hessian and time gradient enclose increments from this anchor. For a point in an intersecting strip, write
$$
 \Delta s=\Delta\hat s+a_c p'(\xi)\Delta s+p(s)\Delta a,
 \qquad \Delta t=t_0'(\zeta)\Delta s+\Delta a .
$$
Substitute the first identity before enclosing the two changes of basis. These mean value estimates use the convex enclosing parallelogram on which the respective flow derivatives were computed. Compute the expansion with the gradient of $\hat s$ on both ends and the enclosed derivative. For a fixed matrix and point, the quotient is fractional linear in the input slope with positive denominator so its endpoints suffice. `refine` additionally intersects the allowed source residual with the hull of incoming residuals from every box that can reach the parent cell, using full width for the core image. This applies from the second generation onward. We can drop the first finite return in the telescoping argument. Outside the possible support the step function can have arbitrary values.

For the core we use the time and expansion estimates above. With lid and wall times jointly in $[t_-,t_+]$, put
$$
 a_0=\log C_+-\eta t_-,\quad K=(\omega_+-\eta)/\mu_-,\quad
 R=0.5+\|\psi\|_\infty .
$$
Then
$$
 W\le a_0+K\log(R/|w_0|),\qquad
 -W\le\eta t_+-\log C_--(\omega_--\eta)T_{\min}.
$$
Use a cap $M=9.5$ for the first bound. On each leaf $|w_0|<r$ has length at most $2r/(LD)$. Integrating over all levels above the cap and using $\sum\|h\|_\infty\le V/2$ bounds the total excess by $eV$ with
$$
 e=\frac{K R}{LD}\exp((a_0-M)/K).
$$
Because $M>a_0$, using the upper bound on $K>0$ is safe. For mixed strips take the larger of the respective bounds.

`secants` reduces the need for the cap. On $|s-s_\Gamma|\le0.003$ the incoming boxes give $|a|\le0.0002$ and slopes between $0.24$ and $0.27$. No core image reaches this neighborhood. The polynomial slope lies in the same interval there and $|p|\le0.014$. The tested strips have $|\hat s-s_\Gamma|<0.001$, so even the global tilt bound puts their actual points in this neighborhood. A tangent straight line at any such point extends across the core in the ribbon with $|a|<0.0004$. It stays in the cone and has zero curvature. Thus distances in $\hat s$ below $0.00049$ along this line are in the physical core. Actual points at distances above $0.000504$ cannot be in the core.

Use the normalized coordinate increasing **away** from the cut on either branch. Between distances $0.000011$ and $0.00049$ the output on the extended line is increasing and concave by core monotonicity. A threshold interval strictly inside this region brackets an attained level on the extension. Indeed at coordinates on opposite sides of the interval, the constant-residual implications force opposite inequalities for the output, even as the residual varies. Two such levels closer to the cut than a given strip give an upper bound on its derivative by their secant. Two farther out give a lower bound. The level differences are exact multiples of $1/n$ and the distance differences are enclosed by the threshold intervals. The tangent at the original point gives precisely the required derivative. The cut on the extension is bracketed as above, so in the same test $|w_0|\ge D(\mathrm{distance}-0.000011)$ using unnormalized distance, giving an upper transit time. Where both secants are available the program uses these direct intervals in place of the capped bound. We keep the entire excess allowance.

### Integrating the main log term before enclosing it

The crucial gain away from the cut comes from `primitives`. Let $x_i=i/N$. Use the unthinned derivative intervals in a cell in the common domain, entirely away from the possible core. If a target threshold is strictly inside, enclose $f(x_i)$ and $f(x_{i+1})$ by integrating the derivative bounds from the threshold. Intersect all such bounds, using the full $[0,1]$ when none are available. This gives centers $y_i$ and radii $\epsilon_i$ valid for **all** constant residuals at an endpoint. Let $F_0$ be the piecewise linear interpolant through the centers. On selected cells $a_i=|F_0'|>0$, and $F_0'$ has the branch sign. Set $\beta_i=1/F_0'$ there and zero elsewhere. Write $r=|f'|/a_i$. The identity
$$
 \log|f'|=\log a_i+[\beta_i(f-F_0)]'-(r-1-\log r)
$$
holds along the actual arc on selected cells. Bound the last parenthesis between zero and the larger endpoint value on the enclosed range of $r$, by convexity. The derivative term can be treated in the integral. For $Q=\beta_i(f-F_0)$,
$$
 |Q|\le P_i=|\beta_i|\max(\epsilon_i,\epsilon_{i+1})+
 \frac{1}{2N}\sup |r-1| .
$$
Indeed pass through the given point on a constant-residual curve and integrate from the nearer endpoint. The same unthinned derivative bounds apply there. Take $P_i=0$ on unused cells, where we keep the pointwise log bounds. At a grid boundary the jump is at most $E_i=|\beta_i-\beta_{i-1}|\epsilon_i$ by continuity, with no outer boundary terms. The cut is in an unused region. The density vanishes at leaf ends. Integrating by parts and bounding $h(x_i)$ by $N\int_{I_i}h+\int_{I_i}|h'|$ gives, for either sign, an extra mass coefficient $NE_i$ and variation coefficient $P_i+E_i$ in cell $i$. These are exactly the additions to $\bar w_i$ and $A_i(w)$ in `joint`.

### Arithmetic and final bound

`coarse` sums the fine step function in each cell with outward rounding and uses $A_i(w)\le\frac12\int_{I_i}|w-\bar w_i|$ since the centered step has zero integral. In `Envelope` round each allowed inverse interval outwards to multiples of $1/(N2^{26})$ and intersect with the direct target range. The resulting events divide every cell into pieces, each with a finite list of target options. For an empty list the code allows all the targets of the direct bound. The potential is dyadic with denominator $S=2^{25}$. The variation contribution to $U$ is rounded up to the same scale. With $D_0=2^{26}$ integer length units per cell, the verified magnitude of $S U$ is below $2^{33}$. All weighted sums in one cell have absolute value below $2^{59}$. For a prefix, subtract the floor of the scaled cell mean before summing. Each full cell then contributes a remainder in $[0,D_0)$, and an incomplete cell contributes less than $2^{60}$ in absolute value. Thus signed 64-bit integers suffice throughout. An additional $D_0$ in the absolute prefix bound covers rounding the scaled mean down. The extreme of the actual primitive on a linear piece is at an endpoint. Division by $NSD_0$ gives the variation charge.

The interval operations assume IEEE binary64 round to nearest with gradual underflow. The absolute padding $2^{-51}|x|+2^{-1000}$ is itself rounded and applied on both sides. This exceeds the rounding errors for a basic operation and the padding step, and covers short products or sums of like-signed magnitudes with up to three rounding steps. The elementary functions used for bounds use convergent series with explicit tails and interval range reduction. Integer square roots used for constants are bracketed by rational squaring. Approximate polynomial fits, inverse guesses, basis proposals and the potential iteration do not have to be accurate for the proof to go through. The code tests its domain and enclosure conditions and requires assertions enabled.

Let $L_+,L_-,L_t$ be the three resulting upper bounds for $W,-W,-\tau$. We check $t_*=-L_t>0$. Combining with the physical-measure limit below gives the interval
$$
 \left[\eta-\frac{\max(0,L_-)}{t_*},\quad
 \eta+\frac{\max(0,L_+)}{t_*}\right].
$$
The last line of `run.py` is rounded outward using exact rational conversions.


## Why this controls the physical flow exponent

We use the classical Lorenz attractor with the origin as one of its points and the almost-everywhere basin property of the largest exponent in the problem statement. See Tucker, *A rigorous ODE solver and Smale's 14th problem* (2002), and Araújo, Pacífico, Pujals and Viana, [Singular-hyperbolic attractors are chaotic](https://arxiv.org/abs/math/0511352), in particular Theorem B on physical measures. We need neither a differentiable stable holonomy nor a dimension formula.

The ribbon contains interior points on the stable manifold of the origin. Indeed its lid coordinate relative to the stable graph changes sign along the central curve. Such a point is in the topological basin, which is open. Thus some open patch of the ribbon is in the basin. By the flow-box theorem the almost-everywhere property transfers to area on this transverse section. The largest norm exponent is invariant under any fixed finite shift of starting time, since the finite-time derivative is invertible. In the patch, foliate by the curves $t=t_0(s)+\mathrm{constant}$. Fubini gives one short arc on which almost every initial point has the required exponent. Use a smooth initial density as above on that arc. Its slopes are strictly inside the cone and the curvature check includes these initial graphs. All the iterated cuts give a null set of starting points.

Let $T_n$ be elapsed flow time after $n$ returns and let $P_n$ be the sum of the log projected expansions $\phi$ on the propagated arc. The instantaneous covector $\nabla\hat s$ is uniformly comparable to Euclidean length on the cone. Its quotient telescopes, so $\exp(P_n)$ is comparable to the norm of the iterated return derivative applied to the initial tangent. The signs from folding cancel in norm. The operator norm of that derivative is comparable to the same quantity, uniformly in $n$. In fact the image of the cone's oriented half lies in a single oriented half of the target cone, up to a common sign. A fixed small multiple of either unit coordinate vector may be added to or subtracted from the initial tangent while staying inside the cone. Applying the signed target covector gives the required operator bound. Expansion of $u$ at each step also gives $P_j\le P_n+O(1)$ for $j\le n$.

For clarity, return projection does not introduce a hidden exponential factor. On the section the projection along the flow is bounded by compactness and strict transversality. Thus
$$
 \exp(P_n)\le C\|D\Phi_{T_n}\|.
$$
For the reverse estimate, the one-return time derivative has norm at most $C\exp(C\tau)$ by the variational equation on the compact flow region and implicit differentiation at transverse return. For fixed initial point the derivative of $T_n$ along the section is therefore at most $C n\exp(P_n+C\max_{j<n}\tau_j)$. Differentiating the return as a variable-time flow map shows
$$
 \|D\Phi_{T_n}\|\le C(1+n)\exp(P_n+C\max_{j<n}\tau_j).
$$
Here the flow direction is carried to the bounded vector field at return, and together with the section it gives a uniformly conditioned splitting. Reflection is an isometry commuting with the flow.

The logarithmic saddle estimate below gives an exponentially decreasing upper bound for the probability that a return takes more than $t$, uniformly in the generation. Indeed on each arc the length of the set with $|w_{\rm lid}|<\epsilon$ is at most a constant times $\epsilon$, and the sum of density suprema is bounded by $V/2$. Away from the central strip return time is bounded. Hence $\max_{j<n}\tau_j=o(n)$ almost surely by summability and $T_n/n$ has uniformly bounded second moment. Return times are bounded below by a positive constant. It follows that $P_n/T_n\to\lambda_1$ almost surely. Since $|\phi|\le C(1+\tau)$, uniform integrability gives
$$
 \frac1n\mathbb E[P_n-\lambda_1 T_n]\to0 .
$$
This argument uses only finite generations of separately tracked densities. It does not require a statement about the conditional density of the limiting SRB measure on an arbitrary projected fiber.

