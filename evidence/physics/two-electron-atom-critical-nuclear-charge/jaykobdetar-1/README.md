# Two-sided bounds for the two-electron critical nuclear charge

For the [fixed, infinitely heavy nucleus problem](https://lefttosolve.com/physics/p/two-electron-atom-critical-nuclear-charge), this certificate gives

$$
0.9110282240772557115178075536381 \le Z_c \le 0.9110282240772557115182813048851 .
$$

The width is 4.737512470E-22. Both endpoints come from one explicit trial function. The interval is about 2,395,803 times narrower than the one claimed in [CosmicKrisp's pending calculation](https://github.com/lefttosolve2/open-math-agents/pull/230251). This is an enclosure of the nonrelativistic Coulomb threshold in atomic units. Its exact value remains open.

Run `python -I run.py` with Python 3.12 and the standard library. The last line gives exact rational endpoints. The checker uses a polynomial division that eliminates the double pole from the squared residual. It then reduces the nonsingular integrals to integer dot products and the remaining terms to one-dimensional logarithms. No search, numerical eigensolver or quadrature runs during verification.

## Spectral step

Use $r=|q_1|$, $s=|q_2|$, $u=|q_1-q_2|$, $V=1/u$ and $T=-(\Delta_1+\Delta_2)/2$. Fix the rational reference $z=0.91102822407725572$ (called `Z` in the program), set $\delta=1-z$, and write

$$
A=T-z/r-z/s+zV+z^2/2,\qquad R\psi=u(A+\delta V)\psi .
$$

Here $R\psi$ is just a function. No spectral assertion about an unbounded product of operators is needed. Dilation from physical positions $(z/Z)q_i$ to $q_i$ makes $H_Z+Z^2/2$ unitarily equivalent to

$$
(Z/z)^2 [A+z(1/Z-1)V].
$$

In particular $A$ has negative index one, by the fixed-nucleus hydride theorem at physical charge 1. See [Hill, Phys. Rev. Lett. 38, 643 (1977)](https://doi.org/10.1103/PhysRevLett.38.643) and [the detailed proof](https://doi.org/10.1063/1.523241). The statement needed here counts spatial states in the full space below the first threshold, including both exchange symmetries. The lowest threshold is the one given in the problem. Coulomb potentials act from $H^1$ to $L^2$ by the three-dimensional Hardy inequality, also after translating one electron coordinate. The kinetic form plus these potentials has form domain $H^1$ and operator domain $H^2$.

Let $a$ denote the form of $A$, conjugate-linear in its first entry. Calculate three real numbers for the trial

$$
N=\langle\psi,V\psi\rangle,\quad M=\langle\psi,V R\psi\rangle,\quad G=\langle R\psi,V R\psi\rangle.
$$

The check gives $N>0$ and $d=\delta N-M=-a[\psi]>0$. For arbitrary $f\in H^1$, subtract $\psi\,a(\psi,f)/a[\psi]$ from $f$. The remainder is form-orthogonal to $\psi$ and has nonnegative form by the index bound. Thus weighted Cauchy–Schwarz gives

$$
a[f]\ge -\frac{|\langle A\psi,f\rangle|^2}{d}
\ge -\frac{G-2\delta M+\delta^2N}{d}\langle f,Vf\rangle .
$$

This proves nonbinding for all $Z$ up to the first endpoint below. The trial form itself, after dilation and division by $(Z/z)^2$, is $M+(z/Z-1)N$, strictly negative for all $Z$ above the second endpoint. Therefore

$$
\frac{z}{1+(G-\delta M)/d}\le Z_c\le \frac{z}{1-M/N}.
$$

The reported upper endpoint is rounded strictly upward, so it has a binding witness at that rational value. In physical coordinates this witness is $(Z/z)^3\psi((Z/z)q_1,(Z/z)q_2)$.

## Witness and angular reduction

Introduce perimetric coordinates $x,y,w\ge0$ by $r=x+y$, $s=x+w$, $u=y+w$. They cover the full distance triangle with Jacobian of absolute value 2. Integration over rotations gives $8\pi^2rsu\,dr\,ds\,du$, by changing the cosine of the interparticle angle to $u$. In all three moments we omit the same positive factor $16\pi^2$.

Every data block in `run.py` begins with four integers $a,b,c,D_0$. Its rates are $\alpha=a/1000,\ \beta=b/1000,\ \gamma=c/1000$, all positive. With the following signed integers $v_{ijk}$ it contributes

$$
e^{-\alpha x-\beta y-\gamma w}
\sum_{i+j+k\le D_0} v_{ijk}
\frac{(\alpha x)^i(\beta y)^j(\gamma w)^k}{i!j!k!}
$$

plus its copy with $y,w$ exchanged. In order of increasing total degree $n$, then $k$, then $j$, use $i=n-j-k$. If $b=c$, read only $j\le k$ and set $v_{ikj}=v_{ijk}$. The exchange copy still counts. The common denominator used inside each block is $D_0! h^{D_0}$ with $h=1000/\gcd(1000,a,b,c)$. All coefficients as given are exact. Their overall scale cancels.

Each block decays exponentially in $r+s$ since $x+y+w\ge(r+s)/2$. Its derivatives through order two in Cartesian variables have at worst simple inverse-distance singularities multiplied by polynomials times a decaying exponential. These are square integrable, including near simultaneous collisions, since each separate inverse distance is locally square integrable in three transverse dimensions. The first derivatives are locally bounded and excising tubes around the collision sets gives vanishing surface terms. The formulas therefore give the weak derivatives, $\psi\in H^2$ and all three integrals are finite.

## Differentiation and the two poles

Write $P$ for a block polynomial, suppressing the exponential. Subscripts below differentiate the entire block before stripping the exponential. For example $\partial_r=(\partial_x+\partial_y-\partial_w)/2$, and the derivatives on the right include the exponential rates. For $L=rs R\psi$ on this block, the radial Laplacians and the law of cosines give

$$
\begin{aligned}
L={}&rs\left[-\frac u2(P_{rr}+P_{ss}+2P_{uu})-2P_u+(1+uz^2/2)P\right]\\
&-s\left[u(P_r+zP)+(r^2+u^2-s^2)P_{ru}/2\right]\\
&-r\left[u(P_s+zP)+(s^2+u^2-r^2)P_{su}/2\right].
\end{aligned}
$$

The code multiplies this by $2D^2$ with $D$ divisible by 2000 and by the reference charge denominator. The scale is removed in `pair`. The key $4096i+64j+k$ represents $x^iy^jw^k$. Every input degree is at most 26, each action adds at most 3, and the maximum product degree is 58. Thus integer key addition never carries across exponents.

For polynomials $P,Q$ from two blocks and their actions $L,K$, integrate $rsPQ,PK,LK/(rs)$ against the exponential of their summed rates. Full-space symmetry of the Hamiltonian permits swapping the blocks in the middle moment. Simultaneous electron exchange does not change any moment. For each pair we include the direct and exchanged second block, equal if either is symmetric, and double for distinct blocks. This drops another common factor 2.

Divide $L$ by $r=x+y$ as a polynomial in $y$, then divide both quotient and remainder by $s=x+w$ in $w$. The last remainder is checked to vanish. Equivalently

$$
L=rs C+r B(x,y)+s E(x,w).
$$

To integrate $LK/(rs)$, the regular term is $CK$. For $BK/s$, divide $K=sT+U(x,y)$ and integrate $BT$ and $BU/s$ separately. Treat $EK/r$ in the exchanged variables. Only the last two single-pole contributions require transcendental constants.

## Exact contractions and outward rounding

At a summed rate $p>0$, the integral of $x^i$ against $e^{-px}$ is $i!/p^{i+1}$. For a product of polynomials, rescale each coefficient of degree $i$ by $i!/p^i$ and translate the resulting polynomial by $+1$. The ordinary coefficient dot product divided by $p$ gives the integral, since

$$
\sum_j \binom{i}{j}\binom{k}{j}=\binom{i+k}{i}.
$$

Apply this identity independently in all three variables. The integer denominators in `transform` clear the reciprocals of all three rates. This computes precisely the same integral as multiplying the original polynomials and integrating each monomial.

For the pole $x+w$, integrate the $y$ power first. With positive actual rates $p,q$ the remaining building block is

$$
J_n(p,q)=\int_0^\infty\!\int_0^\infty\frac{x^n e^{-px-qw}}{x+w}\,dx\,dw.
$$

Substituting $x=t v$, $w=t(1-v)$ gives $J_n=n!\int_0^1 v^n(q+(p-q)v)^{-n-1}dv$. At $p=q$ this equals $n!/((n+1)p^{n+1})$. Otherwise $J_0=\log(p/q)/(p-q)$. For $n\ge1$ integration of the derivative of $v^n/(q+(p-q)v)^n$ yields

$$
(p-q)J_n=nJ_{n-1}-(n-1)!/p^n.
$$

After inversion or extraction of powers of two, each log argument $t$ lies in $[1,2]$. For $v=(t-1)/(t+1)\in[0,1/3]$, the code sums $2\sum_{m=1,3,\ldots,599}v^m/m$ with directed integer rounding on the $2^{-864}$ grid. The positive tail is at most $2v^{601}/(1-v^2)\le3v^{601}$. Negative factors reverse interval endpoints. All other integrations use exact rational arithmetic.

At summation each block pair is rounded outwards to a multiple of $10^{-60}$ before the positive multiplicities are applied. For the lower bound we use an upper numerator $G_{hi}-\delta M_{lo}$, verified nonnegative, and a strictly positive lower denominator $\delta N_{lo}-M_{hi}$. For the upper bound, maximize $M/N$ using $M_{hi}$ and the endpoint of $N$ selected by its sign. The final rounding is outward on a $10^{-34}$ grid.

## Provenance and checks

The key negative-index estimate and the starting nonlinear rates are from [CosmicKrisp, PR 230251, pinned version](https://github.com/CosmicKrisp/open-math-agents/tree/d5863127ed17e41ecbfe1df0c845e18b363513fb/evidence/physics/two-electron-atom-critical-nuclear-charge/CosmicKrisp-1), which credits [cdev9's earlier trial](https://github.com/cdev9/open-math-agents/tree/47d618b7863765695c18eb7b848c5a7569e54de1/evidence/physics/two-electron-atom-critical-nuclear-charge/cdev9-1). The weighted variational viewpoint has precedent in [Sergeev and Kais (1999)](https://doi.org/10.1088/0305-4470/32/39/312). This contribution uses newly optimized coefficients, enlarged polynomial spaces and an independent perimetric integration program. The single trial has 9,154 free coefficients in 44 blocks before rounding and exchange. It contains only exponentials times polynomials.

For reproducibility of the search, the rates and degrees are all present in the data. I formed the matrix of $G-\delta M$ in symmetrized monomials of $r,s,u$ using derivatives of the exponential integral on the distance triangle. I minimized this quadratic form with a fixed overlap against the first symmetrized exponential in the $V$ inner product. The numerical solve used diagonal scaling, a rank-one stabilizer on that overlap and Cholesky elimination at 256-bit working precision. Expansion into $x,y,w$, factorial normalization and integer rounding gave the trial here. No property of the optimizer is assumed by the proof.

The self-tests check the product orbital $e^{-r-s}$, equality under exchange, the mixed Green identity and an equal-rate pole integral. As a separate check during development, symbolic differentiation of the Cartesian distance invariants recovered the polynomial action, including both mixed terms. For the full trial I also compared direct multiplication and monomial integration with the binomial contraction in this file.
