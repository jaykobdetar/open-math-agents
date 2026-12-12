# A two-sided word estimate for the dimension of the classical Lorenz attractor

Proposed enclosure **[2.0627129, 2.0627179]** for $\dim_H\overline{W^u(0)}$, at $(\sigma,\rho,\beta)=(10,28,8/3)$. This is a computer-assisted bound for review. It concerns the set itself. In particular neither a formula based on typical Lyapunov exponents nor an assumed dimension of a physical measure enters.

The main idea is to compute two directed graphs on the **same** 22-letter words. One covers every possible history. The other certifies complete crossings on regular branches. Both use the same cost
$$
 c = (41/3)\tau+\log |f'|.
$$
Here $\tau$ is the first return time, and $f'$ is the projected derivative on a curve in an expanding cone. For the upper bound, a change of variable on these curves charges **area** to the negative exponential of the cost, while just two short boundary curves and some points suffice to control perimeter. For the lower bound, $e^c$ controls the derivative in reverse time. This gives separated pasts on **every** slice through an interval of present positions. The two signs of a strict finite matrix inequality supply the bounds after adding two dimensions for the expanding and flow directions.

The only global dynamical input is the attractor identification and attraction in the question, from W. Tucker, *A rigorous ODE solver and Smale's 14th problem*, [Found. Comput. Math. **2** (2002), 53–117](https://doi.org/10.1007/s002080010018). I use that $\Lambda$ contains zero, is invariant, is the closure of the unstable manifold, and attracts a neighborhood (uniformly on compact subsets). I give below the link between this particular attractor and the section being computed. No assumption that an arbitrary trapping ribbon isolates exactly $\Lambda$ is needed.

### Provenance and scope of changes

I used the return verifier in [my exponent submission, PR 266324](https://github.com/lefttosolve2/open-math-agents/pull/266324), adapted from the Apache-2.0 program by **skippyssk**, [PR 239302](https://github.com/lefttosolve2/open-math-agents/pull/239302), `skippyssk-1/run.py`, blob `e6757618e46ae52a707bf95eae8d08655d756dec`. This includes the interval Taylor and Lohner methods, section, cones, saddle comparison, subdivision and inverse candidate design. The sections on those methods below adapt the corresponding explanation in PR 266324. The present verifier tightens the trapping tests, includes the outgoing unstable orbit in the exit bounds, sharpens the observable bounds with twelve anchors per input box, interpolates inverse thresholds, and replaces the averaging computation with distinct covering and crossing arguments and two finite inequalities. Some stronger flow checks, including a core monotonicity check, remain for consistency.

For comparison I consulted [PR 250515](https://github.com/lefttosolve2/open-math-agents/pull/250515), based on [marchonmarchon's PR 220047](https://github.com/lefttosolve2/open-math-agents/pull/220047), and the lower bound in [PR 225127](https://github.com/lefttosolve2/open-math-agents/pull/225127). These motivated using pressure and past coding. No enclosures or databases from other submissions are taken as inputs here. The standalone computation generates all needed bounds. The manuscript and code were prepared with Codex (GPT-6).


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
Here `pref_1d_lo,pref_1d_hi` use $|\Omega_1(0)|=|F_z(0)\xi_U(0)|$. In particular $g=1/|f'|\to0$ at the cut.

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


## From the flow boxes to a finite graph

### Curvature, inverse Jacobian and inverse thresholds

For tangent $(1,m)$ with $t''=\kappa$, let $(S,T)$ denote the output in $(s,t)$ coordinates, with derivatives taken along this curve. Its outgoing curvature is $(S'T''-T'S'')/(S')^3$. The coefficient of $\kappa$ in the numerator is $\det J$ for the section map. In addition to direct bounds one can use
$|\det J|=\exp(-(11+\beta)\tau)|F_z({\rm in})/F_z({\rm out})|$
by the volume equation and transverse projection. A 2000-cell array of local curvature bounds is proposed by iteration. `distortion_bounds` explicitly checks that the initial graphs are included and that every contributing input box propagates into the allowed curvature range at every possible output. The central calculation checks the graph Hessian conditions using the resulting input bound.

Write $X=\hat s$ along the input, $Y=\hat s$ along the output. Then $g=|X'/Y'|$ and
$$
 |dg/du|=L\frac{|Y''X'-X''Y'|}{|Y'|^2 X'}.
$$
To avoid loss in this bound, combine the terms containing $\kappa$ before enclosing them. The resulting arrays bound $g$ and $|g'|$ away from the projected core. Every possible target cell is also bounded from the direct two-dimensional images.

For each fixed $a\in[-0.003,0.003]$, $s\mapsto\hat s$ is increasing. The interval $[s_{\min}+0.001,s_{\max}-0.001]$ of $\hat s$ lies in the common domain since $\sup|p|\,0.003<0.001$. On each side of the cut consider the inverse threshold for the output level $j/n$, $n=2400$. If the level is beyond the range on a branch, clip the inverse to the corresponding branch endpoint. For the decreasing branch these thresholds decrease with $j$ and for the increasing branch they increase. Arrays $[A_j,B_j]$ and $[C_j,D_j]$ enclose the two thresholds uniformly in $a$. In particular the sources possibly landing in target cell $j$ belong to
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

### Thresholds at arbitrary levels and words

`Backward` extends the four bounds $A,B,C,D$ to arbitrary output levels $y$. On a panel $[j/n,(j+1)/n]$ use monotonicity to take the hull of the two end enclosures. When the hull lies in the common domain and strictly beyond the possible core on the correct side, neither end can be clipped. On every constant-$a$ curve, the inverse there has absolute second derivative $|g'|g$. Intersect the hull with linear interpolation of the endpoint enclosures, padded by $\max_i \sup_i|g'|\,\sup_i g/(8n^2)$ over cells meeting the hull. This is the usual two-point interpolation remainder. In other panels use the hull alone. If rounding of $ny$ might change the panel, the code also admits the adjacent hull.

Let $G$ be `[f_lo_glob,f_hi_glob]`, containing the output $u$ of every return including one-sided limits. The code checks $G$ lies inside the common domain. Form intervals $I_w$ starting with $I_\emptyset=G$. For $I_w=[a_w,b_w]$ put
$$
 J_{0,w}=[A(b_w),B(a_w)],\qquad J_{1,w}=[C(a_w),D(b_w)],
 \qquad I_{iw}=G\cap J_{i,w}.
$$
Here 0 is the decreasing branch and 1 the increasing branch. All intervals through depth $d_0=22$ must have positive length. By induction a point already returned at least once which has branch word $w$ must have $u\in I_w$. The induction only uses the uniform inverse inclusions on constant-residual curves, one point at a time.

Use the words of length $d_0$ as vertices. For the upper estimate include **both** successors obtained by dropping the first bit and appending a new bit. For the lower estimate use the following additional tests.

* A good vertex lies entirely to the correct side of the forbidden interval $|\hat s-s_\Gamma|\le0.0000112$. Both vertices must be good.
* From $v$ starting with bit $i$ to $w$ require $J_{i,w}\subset I_v$, with **no** prior intersection of $J_{i,w}$ with $G$ in this test.

Every cone arc crossing $I_v$ then has a subarc mapping across $I_w$. In fact the thresholds for its two required output levels lie in $I_v$ for every residual. Clipping is impossible since a clipped endpoint would be outside this closed interval. Thus at the two ends of the input crossing one gets opposite weak inequalities for the required levels, even if the residual differs between ends. Continuity, monotonicity and cone invariance give the claim and allow it to be iterated. The intervals need not be disjoint.

### Bounding the cost on each word

In the noncentral boxes `refine_anchors` subdivides each $s$ interval into twelve pieces with common endpoints, retaining the derivative enclosures on the original box. `centers` computes a return, first derivative and elapsed time at each new center $(s_c,a_c)$ with a separate interval integration. `refine` uses the enclosed Hessian and time gradient to bound the increments on each intersecting strip of width $1/1728000$ in $u$, using
$$
 \Delta s=\Delta\hat s+a_c p'(\xi)\Delta s+p(s)\Delta a,\qquad
 \Delta t=t_0'(\zeta)\Delta s+\Delta a.
$$
The first identity is substituted before enclosing the two changes of basis. The original convex parallelogram for the flow derivatives contains each relevant segment from the center. Compute the projected derivative using the gradients of $\hat s$ at the two ends and the enclosed derivative. For a fixed matrix and point the quotient is fractional linear in the input slope with positive denominator, so the two extreme slopes suffice.

In this step alone narrow the source residual by the hull of the incoming residuals of **all** boxes that could reach its parent cell of width $1/n$. The full width is allowed for the core image. Consequently these costs are used only after at least one return. A strip disjoint from all possible points can be assigned arbitrary finite costs.

In a strip meeting the projected core, also include the central estimate
$$
 (41/3)(t_-+T_{\min})+\log C_-+\omega_-T_{\min}
 \ \le c \le\
 (41/3)(t_++T_{\max})+\log C_++\omega_+T_{\max},
$$
where $[t_-,t_+]$ encloses the sum of the initial and final legs. The **right** inequality is used only for good vertices. There $|w_0|\ge D\,10^{-7}$ by the cut bracket of radius $0.000011$, integrating the derivative lower bound on the constant-residual graph from the cut to the point if the point is in the physical core. Use this lower bound in the upper transit time formula. The left inequality applies without any avoidance condition.

`costs` and `query` take minima and maxima over the closed strips meeting each $I_v$. The range query includes exposed end entries and then pairs the remaining ones recursively. Denote the results by $c_v^-,c_v^+$. They apply to **any** cone direction at a returned point in the interval, subject to the good-vertex restriction for $c_v^+$. The upper graph uses the smaller costs and the lower graph the larger.

### Two finite matrix inequalities

For a graph and cost vector $b$ put
$$
 (M(q)h)_v=e^{-q b_v}\sum_{v\to w} h_w.
$$
`witness` proposes vectors by ordinary power iteration, which is not part of the proof. `weighted` checks the following statements afresh with outward interval operations for positive rational offsets $q_\pm$ on a grid with denominator $10^8$.

1. On the full graph with $b=c^-$ a strictly positive vector satisfies $M(q_+)h<h$ in every row.
2. On the crossing graph with $b=c^+$ a nonnegative vector with nonempty positive support $S$ satisfies $M(q_-)h>h$ on $S$. All of $S$ consists of good vertices.

In each case the strict ratio is uniform because the graph is finite. In (1) this bounds sums of products along all paths of length $m$ by $C\theta^m$, $\theta<1$, by comparison with the positive vector. In (2) restrict to $S$. From any starting vertex there is a reachable strongly connected component with spectral radius $\rho>1$. Indeed the set reachable within $S$ is closed there under successors, and iteration on it grows at least geometrically. In block triangular form at least one diagonal component has spectral radius greater than one. By Perron–Frobenius, at a vertex $v_*$ of such a component, along multiples of its period,
$$
 \sum_{\substack{\text{loops }\ell:v_*\to v_*\\|\ell|=m}}
       e^{-q_- B_\ell}\longrightarrow\infty,\qquad
 B_\ell=\sum_{j=0}^{m-1} c_{v_j}^+.
$$
It suffices to count loops staying in this component.

## Which points must be covered?

Denote the folded first return by $P$. It is a smooth local diffeomorphism off the cut with the section determinant given above. It is injective there. To compare two preimages of the same point, reflect the orbits if necessary to end at the same actual section point. The previous downward hit must be the same by uniqueness of solutions and the first-return property. The disjoint copies of the ribbon then specify the same representative. This argument applies to all finite regular histories.

The following observations deal with unbounded return times and with the use of the actual attractor.

* Both unstable separatrices enter the saddle cylinder in negative time. Indeed locally $V=O(U^2)$ and $z=c_1 U^2/(2\alpha+\beta)+o(U^2)$ by the smooth unstable manifold and its invariance equation. They have nonzero $w$ and so leave through the walls. On either exit $|V|\le v_e$, $z\le\sup q/\beta$, by comparison from arbitrarily far back. The code explicitly checks these limits fit the table for core exits. Thus the first downward hits are strictly inside the ribbon after folding, as are the subsequent hits as long as they occur. If a cut is reached the orbit tends to zero without any further return.
* A full past in the closed cylinder must approach zero. Indeed $w$ decays exponentially backwards. In forward time
$$
 \dot V=[\delta+\gamma z(1+\psi/V)]V+\gamma z w
$$
with the quotient extended at zero and the coefficient bounded above by a strictly negative constant by the stable graph bounds. Variation of constants from $-\infty$ shows $V\to0$ in the past, hence also $U\to0$ and, by the scalar $z$ equation, $z\to0$. Such a point is in $W^u(0)$.
* Approaching the cut from one side forces the transit time to tend to infinity. By compactness any limit exit has a full past in the cylinder. It is the unique first exit of the corresponding separatrix, since each local branch is one orbit and the wall is outward transverse. The final, regular leg therefore gives a **single limit point** for $P$ on that side of the cut, independent of where the cut is approached. For further applications of $P$, one can continue taking limits recursively with prescribed sides, if such an itinerary occurs.

Let $K$ be the closure of the folded downward hits of the two separatrices. Every point of $\Lambda$ on the downward section belongs to $K$ or its reflection by transversality and approximation by separatrix points. Conversely those two compact sets belong to $\Lambda$ by symmetry and closure. In fact the entire attractor is covered by $W^u(0)$ and the images of these two sets under flow times $[0,j]$, $j=1,2,\ldots$. To see this, pass to limits of separatrix points. Bounded times from the preceding hit are covered directly. Before the first hit the only extra limit is zero. For unbounded times since a hit, the outer returns and initial legs take bounded time. Inside the saddle the limit must have a full past there, and on the bounded last leg it is a finite-time image of such a limit. The same argument works in a final nonreturning passage. This proves the covering assertion without a bound on the longest near-singular transit.

## The upper estimate

The first hits and all returned points are contained in a compact subset of the ribbon interior by the strict tests on finitely many boxes, including the wall boxes. Cover this subset by the interiors of finitely many small closed lenses in the ribbon. Each boundary is two cone graphs meeting at their ends. For example, in $(s,a)$ take small opposite tents with slopes of modulus below $0.02$ around a constant residual. Corners are harmless since the graphs are piecewise smooth. Throughout, positively oriented cone vectors have $du$ uniformly comparable to their norm, so graphs of this kind have bounded length, including their images when these remain graphs.

Fix a lens and a word $\sigma$ of length $N>d_0$. Use the open subset of its interior following the prescribed regular branches, and write $E_\sigma$ for its $P^N$ image. On each initial cone graph the set following these branches is an interval, possibly empty, up to choices at the ends. Indeed each graph crosses the cut at most once by the sign change and the strict derivative of $w_0$ in the core. Its image on one side is again a cone graph, possibly with reversed orientation. This proves the assertion by induction. The frontier of $E_\sigma$ lies in the closures of the images of the two corresponding boundary intervals and at most $N$ additional points. For a convergent sequence of images, take convergent initial points in the closed lens. A regular limit from the interior gives an interior image by local invertibility. A regular limit on the lens boundary gives one of the graphs. If the limit first meets the cut at step $k<N$, the remaining image limit is a single point for that $k$ and prescribed word by the one-sided extension above. This includes limit points starting on a corner or on the cut.

For this word put
$$
 r_\sigma=\exp\left(-\sum_{j=1}^{N-d_0} c^-_{\sigma_j\ldots\sigma_{j+d_0-1}}\right),
$$
numbering letters from 0. Thus step 0 is omitted and $P^j$ has already returned whenever a cost is used. In $(u,a)$ coordinates both the coordinate Jacobian factors and the two end normal velocities in the $N$-return determinant are bounded above and away from zero. With $T$ the total time,
$$
 |\det DP^N|\le C e^{-(41/3)T}
 = C\,\exp(-\textstyle\sum_{j=0}^{N-1} c_j)
       \left|\frac{du_N}{du_0}\right|
 \le C r_\sigma\left|\frac{du_N}{du_0}\right|,
$$
where the derivative follows the image of the original constant-$a$ graph. The omitted true costs are positive by expansion and positive return time. On a full constant-$a$ graph the word selects just one interval, and the integral of the absolute derivative there is at most 1 by monotonicity. Restricting to the lens can only reduce this integral. Integrating also in $a$ gives $\operatorname{area}(E_\sigma)\le C' r_\sigma$.

On a square mesh of side $r_\sigma$ the squares contained in this open set number $O(1/r_\sigma)$. All other squares needed for its closure meet the frontier, which takes $O(1/r_\sigma+N)$ squares by the two bounded-length graphs and the isolated points. These estimates are uniform in the word. By the first matrix test
$$
 \sum_{|\sigma|=N} r_\sigma^{q_+}\le C''\theta^{N-d_0}
$$
since the exponent follows a path of consecutive windows with only bounded initial and terminal factors. In particular the largest required mesh tends to zero. At dimension $1+q_+$ the total cost tends to zero, even with the factor $1+N$. All hits with at least $N$ preceding hits belong to these images, so the finite closed covers also cover their limit points. The $O(N)$ earlier hits can be covered separately at exponentially small scale. This proves $\dim_H K\le 1+q_+$. A bounded-time flow image adds at most one by the Lipschitz map on the product with a compact interval (subdivide the time interval at each covering scale). The countable covering above and the one-dimensional unstable manifold give $\dim_H\Lambda\le2+q_+$.

## The lower estimate

### Reaching the crossing system from the basin

The cut at residual zero is in the basin of $\Lambda$ since it tends to zero. Take a short compact cone graph through this point inside the open basin. We can obtain a compact arc of projected length at least $h_0=0.06$ by finitely many returns and restrictions to subarcs, staying in the basin. The final checks in `certify` verify expansion greater than $1.01$ globally and greater than $2.05$ within $h_0$ of the possible cut interval. If a shorter arc hits the cut, the longer input piece has at least half the length, all within the latter region. Trim a sufficiently small part to stay off the cut and the returned length still grows by a factor greater than $1.01$. Arcs missing the cut grow directly. This proves the finite assertion. Here $h_0$ can be taken as the exact binary64 constant used in the tests.

Every interval of length $h_0$ in $[0,1]$ contains some whole $I_v$ with $v\in S$. To check this, sort these intervals by right end, put 0 before the list and 1 after it, and test each right end minus the largest preceding left end (initialized to zero). All gaps are strictly less than $h_0$. Indeed if an interval $[x,x+h_0]$ contained none, at the first right end beyond $x+h_0$ (or terminal sentinel), every preceding left end would be at most $x$, contradicting the test. We can therefore reach the selected component of the second matrix test, and then a fixed $v_*$, by finite crossings. This supplies a fixed compact arc spanning $I_{v_*}$ whose points converge uniformly to $\Lambda$ under the flow. Reflection preserves $\Lambda$ and distances to it.

### An invariant subset and separated histories

Choose a common loop length $m$ in that component, to be fixed below. Use the finite alphabet of length-$m$ loops based at $v_*$. For every infinite sequence of past loops (most recent first) and **every** $u\in I_{v_*}$ there exists a point of $\Lambda$ at this coordinate realizing that past, with each visit in its prescribed interval. For a finite suffix start with the arc just obtained and use complete crossings in chronological order, ending exactly at $u$. Take a diagonal limit over longer and longer suffixes. Every fixed finite history lies in compact regular strips strictly off the cut, where the return is continuous. Every fixed visit of the limit belongs to $\Lambda$ since return times have a positive uniform lower bound and the initial arc is compact in the basin. This uses neither an invariant foliation nor a claim that all points of the ribbon are attracted.

Let $E$ consist of such present points with a compatible infinite past in $\Lambda$. It is compact by the same diagonal argument. The closure of the union of the complete flow orbits of $E$ and its reflection is a compact invariant subset of $\Lambda$. We estimate its dimension via $E$. The present point specifies its past symbols uniquely by injectivity. Indeed any two different loops ending at the same vertex have different sequences of first bits of the source vertices. Given those bits and the last vertex one can reconstruct every preceding vertex by the shift relation. Sets of points in $E$ for distinct last loops are therefore disjoint compact sets and have positive mutual separation.

For a realized loop $\ell$, at its terminal point the inverse branch satisfies
$$
 \|D(P^m)^{-1}\|\le C_* e^{B_\ell}
$$
with $C_*\ge1$ independent of $m$. To see this, choose two unit vectors in the initial cone making a fixed positive angle, uniformly spanning the plane. For each, the final norm is at most a fixed factor times the product of projected expansions, because the endpoint projected components are uniformly comparable to norms. For either choice this product times $e^{(41/3)T}$ is bounded by $e^{B_\ell}$ by the cost enclosures at the realized visits. In the Euclidean section plane the inverse norm is the forward norm divided by the absolute determinant. The transverse velocity ratio contributes just another fixed factor. All these visits have incoming returns, as required for the narrowed residual bounds.

For fixed $m$ this yields a Lipschitz bound $2C_*e^{B_\ell}$ for the inverse on sufficiently close pairs sharing their last loop. In detail, the inverse is smooth on open neighborhoods by transversality and injectivity. Around each coded point take a small ball where the same branch has derivative bounded by the doubled bound, and pass to a finite subcover by half-radius balls. This gives a common positive closeness scale for the finitely many loops. For nontrivial alphabets take $\epsilon>0$ smaller than both this scale and the separation between distinct last-loop sets.

Put $r_\ell=(2C_*e^{B_\ell})^{-1}$. Choose $m$ so large along multiples of the period that $\sum_\ell r_\ell^{q_-}>1$, possible by the second matrix inequality. In particular at least two loops occur. Give the space of past sequences the ultrametric in which the distance is the product of the $r_\ell$ over the common recent prefix. For two different histories the distance of the present section points is at least $\epsilon$ times this product. Undo the common loops one at a time, applying the local Lipschitz bounds until the last symbols differ or separation has already reached $\epsilon$. At each completed inverse loop the points still lie in $E$. It follows that the past coding is a Lipschitz surjection onto this metric space on every fixed-$u$ slice.

Give the letters independent probabilities $r_\ell^{q_-}/\sum_j r_j^{q_-}$. Each cylinder has mass at most its diameter to the power $q_-$. A closed ball of radius below one is the cylinder at the first prefix whose product is no greater than that radius. Thus the shift has Hausdorff dimension at least $q_-$ by the mass distribution principle. Every slice considered above has dimension at least $q_-$. This yields $\dim_H E\ge1+q_-$ by slicing. Explicitly, if its $(1+s)$-measure were zero for $0<s<q_-$, integrate sums of diameters to power $s$ for balls of a fine cover meeting each slice. Each ball contributes on a coordinate interval of length at most a constant times its diameter. A sequence of covers of mesh tending to zero and summable $(1+s)$-cost would give zero $s$-measure on almost every slice, a contradiction. A transverse smooth flow box now adds one more dimension by the same argument, using a finite local cover of $E$. This proves $\dim_H\Lambda\ge2+q_-$.

## Numerical safeguards and replay

The interval operations assume IEEE binary64 round to nearest with gradual underflow. The padding $2^{-51}|x|+2^{-1000}$ on each side exceeds the errors for a basic operation and the padding itself and covers short products or sums of like-signed magnitudes with up to three rounding steps. The elementary functions for proof use convergent series with explicit tails and interval range reduction. Square roots for constants are bracketed by rational squaring. Polynomial fits, inverse guesses, proposed frames and power iterations may use ordinary floating point. Their results enter the proof only as choices subject to interval tests. Assertions must be enabled. In particular `np.exp` in the iteration does not decide a pressure sign. `weighted` re-encloses each exponential by `iv_exp`, rounds the sum and product in the adverse direction, and compares directly with the proposed vector interpreted as dyadics. The printed endpoints add the verified integer offsets divided by $10^8$ to 2 by decimal formatting.

`run.py` needs Python and NumPy, with no network, saved enclosures or external data. The diagnostic lines identify subdivision counts, elapsed times, graph sizes, positive rows, gap and final integer offsets. The last line is the JSON result. The asserted interval allows a little outward slack around the verified output.


In a development replay the output was $[2.06271297,2.06271787]$. There were 4,194,304 vertices, 8,388,608 full transitions, 8,388,594 retained crossings and 4,194,299 positive lower rows. The largest gap test gave less than 0.026. For an independent diagnostic I also followed the unfolded flow and two variations with fixed-step RK4, locating downward hits by Newton iteration. Among 120,000 transitions I checked 119,979 complete 22-letter windows (116,904 distinct codes). At all applicable indices the observed initial coordinate and projected costs lay within the predicted enclosures. This empirical check has no role in the proof.
