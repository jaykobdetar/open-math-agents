# Cubic ice from the middle flux of a 33-bond cut

I obtain $w\le 1.51024$ for the configuration constant **per oxygen** on the diamond lattice. I use the allowed lower endpoint $3/2$. This also follows immediately from the positive expansion below. The entropy in units of $k_B$ is $\log w$.

The helical quotient and deferred arrow choice develop the ideas in [SimonkingCat, #240850](https://github.com/lefttosolve2/open-math-agents/pull/240850) and [rough93, #250873](https://github.com/lefttosolve2/open-math-agents/pull/250873), which gave a proposed upper endpoint $1.510455826$. Here a real-rooted boundary polynomial reduces the problem to one flux sector. This lets us move from offsets $0,4,5,30$ to $0,4,5,32$. The new certificate works directly on 866,262,915 states and uses a nine-step inequality. It requires no empirical input data.

## From a torus to a strip

Take the periodic diamond lattice with vertices $A_x,B_x$, $x\in(\mathbb Z/n)^3$, and bonds from $A_x$ to the four $B$ sites with displacement $0,e_1,e_2,e_3$. Let $E$ count balanced orientations. For a graph double cover $\widetilde G$ one has
$$E(\widetilde G)\le E(G)^2$$
by [Csikvári and Imolay (2020), Theorem 7](https://doi.org/10.37236/8767) with the prescribed in-degrees equal to half the degrees.

Fix $M=2^r>32$. For $n=2^s$, $s\ge r$, the map
$$x\longmapsto 4x_1+5x_2+32x_3\pmod M$$
is a surjection onto the cyclic group since $5-4=1$. Its kernel is a finite abelian 2-group and has a chain of subgroups from the identity to the whole kernel with each successive index two. Quotient the graph by the corresponding translations in order. These maps preserve the two vertex types and each vertex's four differently labelled bonds, so are double covers. The final graph $H_M$ consists of $M$ pairs with the four offsets above. The cover inequality and the assumed periodic limit first give, for each fixed $M$,
$$w\le E(H_M)^{1/(2M)}.$$

Use cells $(A_t,B'_t)$, where $B'_t=B_{t+4}$. Besides the internal edge there is a bond from $B'_t$ to $A_{t+4}$ and bonds from $A_t$ to $B'_{t+1},B'_{t+28}$, here described without orienting them. Cut open one period, replacing each crossing bond by two free half-edges. Each end now has $4+1+28=33$ dangling bonds. Orientations of the cyclic graph inject into orientations of this strip with in-degree two at every cell vertex. The free ends have no constraints.

## Why a single sector suffices

Let $F_M(k)$ count strip orientations with $k$ incoming arrows at the left boundary. The same $k$ must be outgoing at the right by balance. Reverse every arrow to obtain $F_M(k)=F_M(33-k)$. More importantly,
$$P(z)=\sum_k F_M(k)z^{33-k}$$
has only real nonpositive roots. To see this, give each internal vertex $v$ a variable $s_v$. Multiply a factor $s_u+s_v$ for every internal bond, $s_v+z$ for every left half-edge, and $s_v+1$ for every right half-edge. Choosing one term selects the head of the arrow. Extract the coefficient of $\prod_v s_v^2$ to get $P(z)$.

All factors are nonzero when all variables have positive imaginary parts. Their product is real stable. Taking two derivatives in each $s_v$, setting each $s_v$ to zero and dividing by the factorials preserves stability or gives zero by [Wagner, Lemma 2.4](https://arxiv.org/pdf/0911.3569#page=3). There is a configuration with all intercell edges forward and the internal arrow from $B'_t$ to $A_t$, so the polynomial is nonzero. Conjugation then forces real roots and the positive coefficients exclude positive roots. Newton's inequalities give log-concavity, with no internal zero since the polynomial factors into linear terms with nonnegative coefficients. Thus the middle coefficients are maximal. Cutting the period gives
$$E(H_M)\le \sum_k F_M(k)\le 34 F_M(16).$$

This argument concerns the **open strip**. It needs no unimodality assertion about periodic counts.

## Transfer in sector 16

Encode forward arrows by one. At the cut before $t$ store the four waiting bits from earlier $B'$ vertices in queue $i$, and a trit $z$ counting the two forward bits on the bonds from $A_{t-1}$ of delays 1 and 28. The remaining 27 long bonds have a bit queue $J$. Both queues are in arrival order, head at the high bit. Write $x,y$ for their heads. Choose the bit $e$ indicating $B'_t\to A_t$ and resolve the trit into a long bit $Y$ and a short bit $z-Y$. The output trit and new short-queue bit are
$$Z=x+e,\qquad X=y+z-Y-e.$$
Indeed $A_t$ has $x+e+2-Z$ arrivals and $B'_t$ has $y+z-Y+2-X-e$. Keep the choice exactly when $z-Y,X\in\{0,1\}$. Append $X,Y$ to the respective queues after removing the heads. Since $X+Y+Z=x+y+z$, population plus trit is conserved.

Let $T$ be this nonnegative transfer in flux 16, adding each permitted choice once in the row of the input. Sum over all starting words. Both resolutions of an initial trit 1 are counted by the first step, and the same holds later whenever a new pair comes due. Only the final trit has yet to be resolved, so
$$F_M(16)=\mathbf 1^T T^M b,\qquad b(i,z,J)=1+\mathbf 1_{\{z=1\}}.$$
The 27 remaining long bits are already fully specified at either end.

The code finds a strictly positive integer vector $q$ and checks
$$T^9 q\ \le\ c q,\qquad c\le (1.51024)^{18}.$$
Write $M=9m+r$, $0\le r<9$. For all nine choices one fixed constant $D$ satisfies $T^r b\le Dq$. Thus $E(H_M)\le34D(\mathbf 1^Tq)c^m$. Letting $M$ go to infinity through powers of two proves the stated upper bound. The exponent 18 counts two oxygens per step.

## Verifying all rows without forming the full matrix

Write the long queue, in order, as three 9-bit words. Group states by their populations. A grid array for populations $p,i,j$ has four axes:

1. The four-bit short queue and trit, of combined weight $16-p-i-j$.
2. A 9-bit word of weight $p$.
3. A 9-bit word of weight $i$.
4. A 9-bit word of weight $j$.

`short` and `words` list all possibilities in increasing order. The sizes sum to $\sum_{z=0}^2 \binom{31}{16-z}=866262915$.

For nine steps starting with long queue $(W,U,V)$ only bits from $W$ can reach the head. At the end the queue is $(U,V,W')$, where $W'$ contains the nine new long bits in order. Fix $U,V$ of weights $i,j$. The short queue, trit and active 9-bit word have combined weight $16-i-j$ throughout. The small matrix on just these three variables has exactly the same step rule `adj`. Consequently **nine multiplications by this small matrix** compute the full $T^9$ action from the values at $(U,V,W')$ to the rows at $(W,U,V)$. All possible intermediate steps are included.

`Local` uses a consecutive slice for each active population, short state first and word second. It sorts the rows by number of legal choices, permuting the columns by the same bijection. Every row has one to three choices, checked in the construction. In this order the first summand occurs everywhere and the second and third each occupy a suffix of the rows. The three indexed reads in `multiply` use those suffixes and preserve multiplicities. All indices come from a dictionary of the complete list. The inverse permutation restores the original order.

The read-only test `certify` uses `batches(2,...)`. Its transpose presents axes in short, active, $U,V$ order. Each batch consists of an interval of $U$ ranks and all $V$ ranks for each active row. `gather` puts the pairs of spectator words into columns. After multiplication the denominator codes are read directly from the original grid in short, $W,U,V$ order. Varying $i,j$ and the intervals covers every row once, with a separate check of the total size.

## Exact arithmetic

The preliminary sweeps use floating point to suggest a vector stored as 16-bit indices and a table of integers. The final test treats those integers as the vector, regardless of how they were obtained. Every entry is checked to lie in $[2^{11},2^{43})$. For $u=(T^9 q)_s$ and $t=q_s$, the code takes the maximum over rows of
$$2^{15}\lfloor u/t\rfloor+\left\lfloor\frac{2^{15}(u\bmod t)+t-1}{t}\right\rfloor.$$
Dividing the maximum by $2^{15}$ gives the rational $c$. Each partial sum in the nine steps is at most $3^9 2^{43}<2^{58}$. The scaled quotient is below $2^{62}$, the remainder numerator below $2^{59}$ and the sum below $2^{63}$. All fit unsigned 64-bit integers. The final power comparison uses `Fraction`.

## Lower endpoint

Assign a sign to each bond relative to its $A$-to-$B$ direction. At either type of vertex the indicator of balance is
$$\frac38\left(1-\frac13\sum_{i<j}s_i s_j+s_1s_2s_3s_4\right).$$
In the product over vertices, summing over all sign assignments retains only edge sets of even degree at each vertex. Their sizes are even by bipartiteness, so their numbers of degree-two vertices are even as well. All surviving terms are nonnegative. The constant term alone gives $2^{2N}(3/8)^N=(3/2)^N$ on $N$ sites.
