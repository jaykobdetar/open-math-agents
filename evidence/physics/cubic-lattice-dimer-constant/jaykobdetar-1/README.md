# Cubic-lattice dimer entropy

The certificate gives the interval $[0.4456684,0.4576]$ for the entropy per vertex with natural logarithms. The upper endpoint is the rounded Lundow bound permitted by the problem brief. The lower endpoint extends Lavi's plaquette proof by including 36 six-cycles and 32 eight-cycles through a fixed edge. The previous plaquette-only submission gives a lower endpoint of $0.4448448$. [Lavi (2026)](https://hexagonmath.org/pdf/2611.00227v1) · [PR #226353](https://github.com/lefttosolve2/open-math-agents/pull/226353)

The new step is a conditional upper bound on the extra dimer needed to extend a six-cycle to a reflected block. It strengthens the lower bound on the inner six-cycle probability even when the conditional probability is high. The remainder of the prior cycle and integration method is credited to [PR #227564](https://github.com/lefttosolve2/open-math-agents/pull/227564), which gave 0.4449846, and to [Lavi's proof](https://hexagonmath.org/pdf/2611.00227v1).

A previous exact certificate by minimumnz gives a lower endpoint of $0.444965686$ using reflected blocks. The present bound combines that block estimate with a separate six-cycle insertion inequality and strengthens the cube estimate by using all four blockers at the reflection plane. [Previous certificate](https://github.com/minimumnz/open-math-agents/commit/b7d64b4bfa946cf01ca110c735fe62cb95847788)

## Entropy and the path sum

Work on an even cubic torus $F$ of side at least 12. In the monomer–dimer measure let $t>0$ be the dimer activity, $p$ the mean density of covered sites, and $q=p/6$ the occupancy of any fixed edge. Put $Q=q(1-q)$ and $r=Q-t(1-p)^2$. The formulas below are Lavi's equations (8) and (13), using the bipartite matching identity of Csikvári. [Lavi (2026)](https://hexagonmath.org/pdf/2611.00227v1) · [Csikvári (2016)](https://doi.org/10.1007/s11856-016-1375-9)

$$
r=\sum_{\substack{P:u\leadsto v\\P\ne(uv)}} t^{|V(P)|}
    \left(\frac{Z_{F-V(P)}}{Z_F}\right)^2,
\qquad
\ell_F=\frac12\log\frac{3125}{1296}
         +\int_0^1-\frac12\log(1-r/Q)\,dp.
$$

Here $uv$ is a fixed edge, the paths are simple, $Z_H$ is the matching partition function of $H$ at $t$, and $\ell_F$ is the log number of perfect matchings divided by the number of vertices. Inside the integral $t$ is determined by $p$. In the first formula the term for a path is the square of the probability of occupying any alternating matching on the cycle obtained by closing the path with $uv$. Inserting those $|V(P)|/2$ edges in a matching of $F-V(P)$ multiplies its weight by $t^{|V(P)|/2}$.

## Cycle probabilities

Write $a$ for the joint occupancy of an opposite pair of edges of a coordinate plaquette. Every such pair has the same probability by symmetry. Conditioning on the occupied crossing edges of a bond-plane reflection makes the remaining matchings in the two halves independent and identical after reflection. The two plaquette edges lie in opposite halves. Their conditional occupancy is zero whenever either crossing edge at their endpoints is occupied. Those two crossing edges have joint occupancy $a$, so Cauchy–Schwarz gives $a(1-2q+a)\ge q^2$ as in Lavi's Lemma 2.1. This yields the bound

$$
a\ge a_*(q)=\frac{2q^2}{1-2q+\sqrt{(1-2q)^2+4q^2}}.
$$

There are four four-cycles through $uv$, each contributing $a^2$.

For each counted six-cycle, one alternating matching includes an opposite plaquette pair and a third edge whose two endpoints each neighbor a vertex of that plaquette. After conditioning on the occupied pair, remove its four endpoints. Both endpoints of the third edge now have at most four other neighbors. In any residual graph $H$ with an edge $xy$ of that form, partition the matchings by the edges meeting $x,y$. If $xy$ is used, the total weight is $tZ_{H-x-y}$. Otherwise each endpoint has at most four edge choices or can be uncovered. For each feasible pair of choices the residual partition function is at most $Z_{H-x-y}$, since it is obtained by further vertex deletions. The sum of the weights of choices is at most $(1+4t)^2$. The third edge therefore has conditional occupancy at least

$$
h(t)=\frac{t}{(1+4t)^2+t}.
$$

Each selected six-cycle contributes at least $(a h(t))^2$.

## Reflected blocks

A unit cube and a $4\times2$ rectangle of vertices each split into two plaquettes along a bond plane. For the rectangle, cut between the two middle columns. Pick an opposite pair of edges in the first plaquette and its reflection in the second. After conditioning on crossing-edge occupancies, the two pairs are independent with the same probability $f$. In particular $\mathbb E f=a$. Two crossing edges at adjacent endpoints of the first pair have joint occupancy $a$, and $f$ vanishes if either is occupied. Let $S=1-2q+a$. Cauchy–Schwarz on the remaining probability mass gives a lower bound $a^2/S$ on the joint occupancy of the four edges.

For the cube, all four plaquette sites are next to the cut, so there are four blocking edges $b_1,\dots,b_4$. Take $b_1,b_2$ at adjacent sites as above. To bound the probability of avoiding all blockers, subtract the disjoint events
$b_3\in M,\ b_1,b_2\notin M$ and $b_4\in M,\ b_1,b_2,b_3\notin M$ from the mass $S$. In any matching measure on a residual graph, deletion of a specified occupied edge injects its matchings into matchings avoiding that edge, dividing the weights by $t$. Consequently each specified edge is absent with probability at least $1/(1+t)$, also after conditioning on other edges being absent or on a compatible edge being occupied. The two subtracted events have probabilities at least $q/(1+t)^2$ and $q/(1+t)^3$, by conditioning on the occupied edge first. The joint occupancy of the four cube edges is thus at least
$$
B_C=\frac{a^2}{S-q/(1+t)^2-q/(1+t)^3}.
$$
Write $B_R=a^2/S$ for the rectangle bound.

The four edges covering a block have the same occupancy probability as any other perfect matching of that block, since deleting the block gives the same partition function. A six-cycle filling a $3\times2$ rectangle extends to a matching of a $4\times2$ rectangle by adding an adjacent column and matching its two sites. A six-cycle in a unit cube extends when its two omitted sites are adjacent. Thus each of these six-cycles gives three-edge occupancy at least $\max(a h(t), B_R)$ or $\max(a h(t), B_C)$, respectively. Each eight-cycle filling a reflected block gives four-edge occupancy at least $B_R$ or $B_C$.

### Conditional competition for the extension dimer

Let H be the remaining torus graph after the six-cycle's alternating matching is fixed, xy the edge joining the two sites completing the reflected block, and R=H−x−y. The endpoints x and y each have d other neighbors in H: d=4 for extending a 3×2 rectangle by an endpoint column, and d=3 for a unit cube minus an adjacent pair. This follows by counting the torus degree six and, respectively, the one or two already-removed neighbors besides the complement edge itself.

If a vertex z has degree at most 5 in any graph K, splitting configurations by the edge incident to z gives Z_K ≤ (1+5t)Z_{K−z}. Each neighbor of x or y in R has lost at least one edge and hence has degree at most 5. For any disjoint selected neighbors of x and y, iterating this bound after the first deletion gives Z_{R−u−v}/Z_R ≥ (1+5t)^−2. The neighbor sets have opposite parity in the bipartite torus, so every such pair consists of distinct vertices. Weight the cases where x and y are unmatched, one uses a neighbor, both use neighbors, and xy itself is chosen. These are disjoint and comprise all possibilities. Then
$$
  Z_H/Z_R\ge 1+t+\frac{2dt}{1+5t}+\frac{d^2t^2}{(1+5t)^2}.
$$
The probability of the added edge conditional on the three occupied cycle edges is t Z_R/Z_H. Multiplying the previous block bounds by the reciprocal-probability lower bound
$$
  F_d(t)=1+1/t+\frac{2d}{1+5t}+\frac{d^2t}{(1+5t)^2}
$$
therefore strengthens the six-cycle terms. Perfect matchings of a fixed covered set have exactly the same occupation probability, so this comparison is between the actual cycle and the actual reflected-block event, even if the selected alternating matching does not itself follow the reflection.

The function F_d decreases on (0,∞). For t≥1/5 all three nonconstant terms are nonincreasing. For t<1/5, the possible positive derivative of the last term is at most d²≤25, while the derivative of 1/t is −1/t²<−25. Consequently the verified upper activity of a cell can be substituted into the complete F_d. At the final cell with no finite upper activity, its limiting value 1 is used. The four terms are separately rounded downward after multiplication by the block bound.

### Sharper two-step vacancy estimates

The preceding extension bound can be tightened without changing its geometry. Write \(m_H(v)=Z_{H-v}/Z_H\) for vacancy. Conditioning on the edge at \(v\) yields \(m_H(v)=(1+t\sum_{w\sim v}m_{H-v}(w))^{-1}\). If \(v\) has at most five neighbors, and each surviving neighbor has degree at least \(k\) after deleting \(v\), applying the elementary degree-five lower bound to the next layer gives
\[
 m_H(v)\ge \frac{K_k(t)}{1+5t},
 \qquad K_k(t)=1+\frac{5k t^2}{1+(10+k)t+25t^2}.
\]
Indeed each such neighbor has vacancy at most \((1+5t)/(1+(5+k)t)\): its own neighbors have degree at most five after it is removed. Substitution gives the stated ratio. \(K_k\) is increasing and \(1\le K_k\le 1+k/5\).

In the graph remaining after removing the filled rectangular or cubical block, an outside vertex loses at most one neighbor to the block, since it is an axis-aligned box of side lengths much smaller than the torus. Thus a competing endpoint neighbor has degree at most five and every surviving neighbor of it has degree at least four after its removal. For the two-neighbor case, the second vacancy belongs to the graph with the first neighbor already removed. Its own surviving neighbors have degree at least three. Hence the two terms \(2d/(1+5t)\) and \(d^2t/(1+5t)^2\) in \(F_d\) can respectively be multiplied by \(K_4(t)\) and \(K_4(t)K_3(t)\).

For a lower bound uniform on a cell, fix these multipliers at lower estimates computed at the lower activity and then substitute the upper activity into the rest of the formula. The resulting function is again decreasing. To see it, put \(x=5t\). The only possibly positive derivative term is \(P(1-x)/(1+x)^3\), where \(P=d^2 K_4 K_3\le72\). For \(0<x<1\), \(x^2(1-x)/(1+x)^3\le1/27\); the derivative \(-1/t^2=-25/x^2\) dominates it. For \(x\ge1\) all derivatives are nonpositive. The value \(F_d\) used in the later support calculation means this strengthened, outward-rounded bound on each cell.

For the lower activity, if \(u,v\) are adjacent, \(q/t=(1-p)m_{F-u}(v)\). The vertex \(v\) has five remaining neighbors, and the two-step bound \(K_3(t)/(1+5t)\) applies to their vacancies after removing \(v\): the neighbors in their next layer lost at most \(u,v\) and one more vertex. Thus \(t\ge q(1+5tK_3(t)/(1+5t))/(1-p)\). The right-hand side is increasing in \(t\) for fixed \(p\); beginning with \(q/(1-p)\) at the left density endpoint, three substitutions produce lower bounds. Multipliers and probabilities are rounded downward. No such refinement is needed on the final infinite-activity cell.

### Tighter support for the cube from a perpendicular reflection

Let \(b\) be the probability of occupying all four parallel cube blockers, \(c\) the probability of any specified triple of them, and \(D\) the probability of a specified diagonal pair among them. Adjacent pairs have probability \(a\). All triples have the same probability, by cube symmetries.

Reflect through a bond plane perpendicular to one of the two displacement directions of a diagonal pair. The two diagonal blockers are now inside opposite halves. If \(f,g\) are the conditional probabilities of the two corresponding edges inside the first half given this new cut, then \(D=\mathbb E(fg)\) and \(\mathbb E f^2=\mathbb E g^2=a\). Consequently \(D\le a\).

In fact, let \(U\) be the event that the two new cut edges incident to the endpoints of the \(f\) edge are occupied. Then \(f=0\) on \(U\), \(\Pr(U)=a\) and \(\mathbb E[g1_U]=c\): those two edges and the \(g\) edge form a perfect matching of a cube with the endpoints of one edge omitted. The proof of the block argument shows that its probability is \(c\), independent of precisely which perfect matching covers those six vertices. Similarly exchanging \(f,g\) gives an event \(V\) with \(\Pr(V)=a\) and \(\mathbb E[f1_V]=c\). On the overlap both variables vanish. Cauchy–Schwarz on the two events therefore gives \(\mathbb E(f-g)^2\ge2c^2/a\), i.e. \(D\le a-c^2/a\).

By inclusion–exclusion the support for the reflected cube event is at most \(1-4q+6a-2c^2/a-4c+b\). The local-competition correction above yields \(c\ge F_3(t)b\), so this last pair of terms is at most \(-(4F_3(t)-1)b\). Start from the previous cube lower bound and the new simpler bound \(b\ge a^2/(1-4q+6a)\). In each refinement step take a lower bound \(b_0\) already verified for \(b\) and a lower bound \(f_0\) for \(F_3\) on the cell. Set \(c_0=f_0 b_0\) and \(K_0=4f_0-1\). Then
\[
 b\ge \frac{a^2}{C+6a-2c_0^2/a},\qquad C=1-4q-K_0 b_0 .
\]
Use the left endpoint for \(q\) in this upper denominator. The code uses the outward-rounded upper \(C\); when it is nonnegative the displayed ratio is nondecreasing in \(a\ge c_0\), because its derivative has sign \(2aC+6a^2-6c_0^2\). The actual \(a\) is at least \(c\), since a triple includes an adjacent pair, so \(a\) can be safely replaced by the larger of its old lower bound and \(c_0\). All subtracted terms are rounded downward to make the denominator an upper bound. Five such refinements preserve the inequality independently of convergence.

The program enumerates simple paths from the origin to its neighbor $(1,0,0)$ of lengths three, five and seven. It retains twelve rectangular and twenty-four cubic six-cycles, and sixteen eight-cycles of each type. The insertion test checks both alternating matchings of each retained six-cycle for an opposite plaquette pair and checks that each remaining endpoint neighbors that plaquette. The counted paths stay distinct and have the same adjacencies on every even torus of side at least 12. The resulting lower bound for the path sum is

$$
r\ge 4a^2+12\max(a h(t),F_4(t) B_R)^2+24\max(a h(t),F_3(t) B_C)^2+16B_R^2+16B_C^2.
$$

## Local path-tree refinement for the extension edge

For an extension event, the graph \(R\) is the original torus minus the entire filled rectangular or cubical block. The exact partition expansion gives
\[
F(t)\ge 1+\frac1t+\sum_{u \sim x,\,u\in R}m_R(u)+\sum_{v \sim y,\,v\in R}m_R(v)
+t\sum_{u,v}m_R(u)m_{R-u}(v).
\]
The product is the joint vacancy of two competitors and also equals \(m_R(v)m_{R-v}(u)\). The code constructs the rooted vacancy recursion for these one- and two-site terms, through depth 10, from cubic-lattice neighbor geometry. At every step the current vertex is marked deleted before expanding descendants. The leaves use the elementary interval \([1/(1+\deg t),1]\); internal intervals then use the exact vacancy recurrence, which is decreasing in each child's message. Merging identical child-multiset recursion shapes changes no bound. For these finite neighborhoods take even tori of side at least 64 so that all tested local coordinates have the correct incidences; this does not affect the limit.

The parameter \(t/(1+t)\) is split into 4096 equal intervals. For each finite endpoint \(t=n/d\), a scaled vacancy enclosure is computed with \(M=2^{24}\). If the scaled upper child sum is \(U\), the new scaled lower endpoint is \(\lfloor dM^2/(dM+nU)\rfloor\), and the analogous upper endpoint uses the scaled lower sum and rounds up. An explicit arithmetic guard keeps all terms below the signed 64-bit limit.

Vacancy is decreasing in \(t\), and \(t\) times vacancy is increasing. These facts follow by induction from the two forms \(m_H=1/(1+\sum t\,m_{H-v})\) and \(t m_H=1/(1/t+\sum m_{H-v})\) of the recursion. Thus on a local activity slab \([s,t]\), the single-site terms are bounded below at the right endpoint; a joint term at any activity in the slab is bounded below by the product of the lower bounds on \(s m_R(u;s)\) and \(m_{R-u}(v;t)\), or vice versa using the symmetric vacancy factorization. All products and sums are rounded down. The last, unbounded activity slab uses \(F\ge1\). Then the exact range-minimum table over all activity bins intersecting a density cell gives a uniformly lower \(F\) for that cell. The earlier analytic lower bound is also retained in case it is larger.

## Extra cycles from conditional insertions

The 8 omitted six-cycles, 520 omitted eight-cycles, and 8040 ten-cycles each contribute a nonnegative square in the same path identity. The code enumerates them with the marked edge and groups them by translation and signed coordinate permutation to reuse probability bounds. Grouping keeps the number of distinct paths, even when two have exactly the same vertices. We do not count the 6- and 8-vertex blocks already included in the initial sum.

For any tileable covered set \(V\), the probability of a specified perfect matching on \(V\) is \(t^{|V|/2}Z_{F-V}/Z_F\), independent of which matching covers it. Thus a lower bound for \(V\) can be built by starting with a recognized subset (one edge, a plaquette, the certified six-vertex shapes, or an eight-vertex block), and adjoining disjoint dimers in any order. The program deterministically chooses a valid covering order by geometric heuristics. The heuristics select which plan to check but never determine a probability bound. It is enough to certify the selected order; other matchings on \(V\) have the same probability.

For each insertion \(xy\) after a previously covered set \(V_0\), set \(R=F-V_0-x-y\). The inverse of its conditional probability is exactly the partition expansion in the preceding section (not merely the lower bound used there), since the possibilities that x and y match their competitors are disjoint and every pair of competitors is allowed by bipartite parity. This time use upper bounds from a depth-5 local vacancy tree. On an activity slab \([s,t]\), the single vacancies may be bounded above at \(s\); the joint terms multiplying the activity may be bounded above by the product of upper bounds on \(t m_R(u;t)\) and \(m_{R-u}(v;s)\), or in the other order. All sums and products for this inverse are rounded up. Its inverse is a lower conditional probability, rounded down. The first and last activity slabs use a lower bound of zero for these insertions. The binwise minimum is again taken across the full feasible activity range.

The extra path terms are kept at the scale \(M^2\). Each insertion multiplies its lower interval probability into the preceding event, floors back to scale \(M\), and the number of verified paths in that orbit multiplies its squared weight. An arithmetic guard guarantees that the total extra square sum fits signed 64 bits. When converting to the main integration's scale, the extra contribution is rounded downward in Python integers. All of these arguments hold for the same sufficiently large even tori.

## Further activity and plaquette refinement

The same depth-eight recursion independently encloses the unrestricted torus vertex vacancy at every activity endpoint. Vacancy is decreasing: a lower vacancy bound strictly above the maximum allowed vacancy on a density cell excludes that activity and all lower activities; an upper vacancy bound strictly below the minimum allowed vacancy excludes that activity and all larger activities. Suffix maxima of lower vacancy bounds and prefix minima of upper vacancy bounds are valid before searching this table. Each resulting endpoint is used only if it tightens the already-proven interval. Updating the activity upper endpoint with \(Q_{\mathrm{hi}}-r_{\mathrm{lo}}\), divided by the squared lower value of \(1-p\), is also valid by the path identity. Three finite updates suffice for the tested bound; convergence is not assumed.

A further conditional-variance inequality can tighten \(a\). In the reflection giving \(\mathbb E f^2=a\), take the two crossing blockers of a neighboring parallel edge. Let \(U\) be the event that both of these blockers are occupied but neither direct blocker of \(f\) is occupied. If \(A\) is the actual plaquette probability, then \(\Pr(U)=A-2c+b\), \(\mathbb E[f1_U]=c\), and \(b\le c\). Thus if \(u\) is a lower bound on \(c\), the mass of \(U\) is at most \(A-u\). The full nonblocked support of \(f\) has mass at most \(1-2q_{\rm lo}+A\). Put \(q_0=q_{\rm lo}\), and suppose \(0<u<q_0\). The case \(A\le u\) is impossible because \(c>0\) requires positive support on \(U\).

For any \(\beta\ge\alpha\ge0\), expanding a square on each part of the support gives
\[
 A\ge 2\alpha q_0+2(\beta-\alpha)u-\alpha^2(1-2q_0+A)
     -(\beta^2-\alpha^2)(A-u).
\]
If \(A\le u+u(1-2q_0+u)/(q_0-u)\) then the choices \(\beta=u/(A-u)\), \(\alpha=(q_0-u)/(1-2q_0+u)\) meet the required order. Substituting yields \(A\ge u^2/(A-u)+(q_0-u)^2/(1-2q_0+u)\). Therefore in all cases \(A\) is at least the smaller of the positive quadratic root from this inequality and the separator for the cases. For simplicity the implementation may use the smaller separator \(\lfloor u(1-2q_0+u)/(q_0-u)\rfloor\) in the scaled units, which still gives a lower bound in both cases. The other terms and square root are rounded downward. Iterating this and the cube support refinement preserves every claimed lower probability at each step.


## Longer cycles and the exact implementation

The enumeration also includes all 127,016 marked-edge twelve-cycles (701 orbits). For these, split the odd path between the endpoints of the fixed, omitted edge at a fixed interior step. Enumerate both halves as self-avoiding walks and join only at the same endpoint when their vertex sets intersect at exactly that endpoint. Reversing the second half and appending it gives a bijection with the full paths; grouping by their covered set preserves multiplicities. Bitmasks encode only finite lattice coordinates, not probabilities.

For local vacancy evaluations, translate to make the current vertex the origin and keep the positions of previously deleted vertices within Manhattan distance one more than the remaining depth. By triangle inequality a farther deletion cannot be reached or appear as a leaf neighbor in the remaining recursion. Signed coordinate permutations send the latest edge to the same axis and preserve every relevant neighbor relation. Identical recursion shapes are interned and their endpoint tables are evaluated in topological batches, only by the same exact integer sums and quotients. This is a reorganization of the uncompressed tree, not an additional approximation. The activity-grid resolution for extension factors is 4096; for conditional insertions, the code may use the coarser grid given by the integer stride, always taking the minimum over a set of slabs containing the full allowed activity interval.

The monomer part of the graph also gives a direct independent lower estimate \(r/Q\ge 1-t_{\rm hi}(1-p_{\rm lo})^2/Q_{\rm lo}\) when \(Q_{\rm lo}>0\) and the activity upper endpoint is finite. It can replace, but is never added to, the covered-cycle estimate. In the plaquette refinement the separator includes the extra \(u\) term; it may be rounded down. The remaining inequalities of the previous sections are unchanged.

The joint vacancy refinements also use the bipartite Heilmann–Lieb identity for two opposite-parity competitor sites \(u,v\) of the residual graph \(R\). All joining paths give nonnegative terms, so \(m_R(u,v)\ge m_R(u)m_R(v)\). When \(u,v\) are adjacent, the single-edge path gives the sharper \(m_R(u,v)\ge m_R(u)m_R(v)+t\,m_R(u,v)^2\). Multiplying by \(t\), a certified lower bound on each factor \(t\,m_R(u)\) at the left endpoint and \(m_R(v)\) at the right bounds the first term; iterating the resulting bound on \(t\,m_R(u,v)\) is valid regardless of convergence. The conditional-insertion upper bound on this term also enumerates the two-site alternatives at \(u,v\): if they have \(d_0,d_1\) other neighbors and adjacency indicator \(I\), then
\[
\frac{Z_R}{t\,Z_{R-u-v}}\ge I+1/t+\frac{d_0+d_1}{1+5t}+\frac{d_0d_1 t}{(1+5t)^2}.
\]
This is decreasing (use \(d_0d_1\le36\) and \(x^2(1-x)/(1+x)^3\le1/27\) for \(x=5t\in(0,1)\)). Its reciprocal at the upper endpoint is therefore an independently valid upper bound on the joint term on the slab.

For fourteen-cycles the code retains a finite subset of compact shapes: start at either filled eight-site block and extend by the opposite side of a unit plaquette along an existing edge. Each such extension adds a disjoint dimer. Canonical coordinate symmetries remove duplicate shapes. In each retained induced graph count Hamiltonian cycles exactly by a vertex-mask recursion; fix the first vertex and divide by two to discard traversal direction. If a shape has \(h\) undirected Hamiltonian cycles and \(o\) distinct normalized oriented shapes under the signed coordinate permutations, the number of paths corresponding to cycles through the fixed lattice edge is \(o h\,|V|/3\). Across the orientations there are equally many cycle edges aligned in each coordinate direction, and a given first-coordinate edge translates to the marked edge in exactly one way. Only these checked cycles are added; other length-fourteen paths are dropped as nonnegative.

For some extra shapes the algorithm also finds an embedding in a reflected or otherwise bounded block. The half is a known six- or eight-vertex shape. Reflection and conditional independence give its squared probability divided by the nonblocked support; this support is at most \(1-q\), or at most \(1-2q+a\) if there is an adjacent pair of blockers, or at most \(1-4q+6a\) if there is a full square of blockers. For the last two bounds, any dependence of the denominator on the unknown actual \(a\) is handled by anchoring the numerator to \(a^4\) via the earlier analytic half bound: the denominator is a product of at most three positive affine factors in \(a\), so the ratio is increasing. Use \(\Phi(V)=t^{|V|/2}Z_{F-V}/Z_F\) even for a balanced set without a perfect matching. For an opposite-parity pair \(x,y\) in the complement of \(V\), \(\Phi(V+x+y)/\Phi(V)=t Z_R/Z_H\), with \(H=F-V\) and \(R=H-x-y\). The reciprocal has the same exact partition by occupations at \(x,y\) used for conditional dimer probabilities, except that the leading term is the adjacency indicator: there is no direct dimer if the pair is a nonedge. The two competitor neighbor sets remain disjoint by parity. Opposite-parity pairs remove the complement, not necessarily as a matching; the exact reciprocal factors telescope and are bounded from below by the same local-tree estimates. The known filled cube and rectangle are also permitted as direct bases without reflection. In particular, the previously omitted six-cycle obtained by deleting opposite corners of a cube can use the cube lower probability times a single inverse partition factor with adjacency zero. Only the chosen embedding is certified, regardless of its heuristic selection.



### A finer variance split for the cube

Partition the blocked event for the internal edge probability $f$ into three pieces: both of its direct blockers $b_1,b_2$ are occupied, only $b_1$ is occupied, or only $b_2$ is occupied. Let $g$ denote the conditional occupancy of the parallel edge next to $f$ in the same half. On the first piece the mean contribution of $g$ is $c$, the probability of a cube triple. The two direct blockers of $g$ must be absent wherever $g$ contributes. The support mass is therefore $a-2c+b\le a-c$. Cauchy–Schwarz gives a variance contribution of at least
$$
\frac{c^2}{a-c}\ge \frac{c_0^2}{a}+\frac{c_0^3}{q_{\rm hi}(q_{\rm hi}-c_0)},
$$
where $c_0$ is a verified lower bound and $a\le q_{\rm hi}$.

On either of the other two pieces, the mean contribution of $g$ is $d-c$, where $d$ is the joint probability of $g$'s edge and one of the blockers of $f$. The ratio $d/c=F_{\rm fork}$ is the reciprocal insertion factor for the missing blocker of $f$ once $g$'s edge and the first blocker are present. Independently, $c/a=1/F_{\rm side}$ by starting from two adjacent parallel cube blockers and adding the third. These two roles use the explicit six-vertex sets in the program.

On the piece $b_1=1,b_2=0$, remove from the support the event that $g$'s blocker closest to $b_1$ is occupied. Its intersection with $b_1=1$ has probability $a$, and the further intersection with $b_2=1$ has probability $c$. Thus the support has mass at most $q-2a+c$, which is at most $q_{\rm hi}-(2-1/F_{{\rm side},0})a_0$. The mean is at least $(F_{{\rm fork},0}-1)c_0$. The two one-blocker pieces each contribute the square of this lower mean divided by the upper support mass. The mirror pieces with $g$ blocked are disjoint wherever $f-g\ne0$ contributes, and symmetry gives the same estimates. Since $a-D=\tfrac12\mathbb E[(f-g)^2]$, the sum of the three pieces in one direction is already a lower bound for $a-D$. The cube inclusion–exclusion denominator subtracts the two resulting constant corrections for each of its two diagonal pairs before the same monotone update; if the constant becomes negative the program skips that update.

The extension tables also retain length-three paths from the bipartite matching identity. For $J=t\,m_R(u,v)$, factoring the ratio $Z_{R-V(P)}/Z_R$ through $Z_{R-u-v}$ gives
$$
J\ge t\,m_R(u)m_R(v)+J^2\sum_P\pi_P^2.
$$
For a length-three path, $\pi_P$ is the occupancy of its internal edge $xy$ in $R-u-v$, equal to $t\,m_{R-u-v}(x)m_{R-u-v-x}(y)$. The direct path, if present, has $\pi_P=1$. Each path contributes separately. Lower endpoint products and recurrence steps are rounded downward. For fixed-width arithmetic, the code conservatively caps the previous lower bound before squaring it. A finite number of lower-bound updates suffices, without assuming convergence.

## Integer integration

On each of 262144 equal cells of the density interval, the program bounds $a$ using the left endpoint of $q$. The nonnegative root of $a^2+(1-2q)a-q^2=0$ increases with $q$, since the polynomial is increasing in $a\ge0$ and decreases with $q$ at fixed $a$. It rounds the square root upward and the resulting probability downward. It bounds $Q$ using the right endpoint, where $q(1-q)$ is increasing.

The ratio $q/t$ is the probability that both endpoints of the edge are uncovered, at most $1-p$. Thus $t\ge q/(1-p)$. The four-cycle part of the path sum also gives $t\le (Q-4a^2)/(1-p)^2$. To enclose $t$ over a cell, use the left density for the lower bound and the right density, upper $Q$, and lower $a$ for the upper bound. The minimum of $h(t)$ on a finite interval is at an endpoint, since its derivative changes sign only from positive to negative at $t=1/4$. The last cell uses zero as the lower bound for $h$.

The same upper activity and lower $q$ give a lower bound on $D=q/(1+t)^2+q/(1+t)^3$. For either block the occupancy bound has the form $a^2/(c+a)$, with $c=1-2q$ for rectangles and $c=1-2q-D$ for cubes. Here $c\ge 1-4q>0$, so the expression increases with $a$ and decreases with $c$. The program substitutes lower $a$, lower $q$ and lower $D$. It uses $D=0$ on the last cell.

The program rounds the cycle probabilities and their summed ratio to $Q$ down by integer division. It sums the first eight nonnegative terms of $-\log(1-x)=\sum_{k\ge1} x^k/k$ using downward rounding. Each cell contributes its uniform bound times its width and the factor $1/2$. It evaluates the tree term from below using the first 32 positive terms of $\sum_{j\ge0} ((3125-1296)/(3125+1296))^{2j+1}/(2j+1)$. All these bounds are uniform in the side of the torus, so they pass to its thermodynamic limit. The exact sum exceeds the stated lower endpoint.
