# Hard-core uniqueness: degree-aware Weitz contraction

Target: `square-lattice-hard-core-uniqueness-threshold`. The numerical search C++ program is not trusted. Exact arithmetic replay of the inequalities alone is relevant. The lower-bound method is inspired by open PR #226037 and by the contraction in Vera, Vigoda and Yang (arXiv:1306.0431v2, Lemma 2 and §7). Relative Weitz orderings and finite-memory cycle pruning are from Sinclair, Srivastava, Štefankovič and Yin (arXiv:1410.2595, Appendix A).

## Super-tree and child deletion

Fix the relative order L < R < S. At each path-tree vertex, delete a child that closes a loop as unoccupied, and delete its parent if the closure is occupied (the latter forces its parent to be unoccupied). With finite-memory cutoff L, only some of these deletions are carried out. Step histories use the longest suffix satisfying its edge length plus its Manhattan distance ≤ L. This sum is nondecreasing as the walk is extended, so a dropped history cannot later close a cycle of length ≤ L. The next step tests repeat vertices and prospective occupied closures in retained memory. All deletion decisions it makes occur in the true tree; unremembered longer cycles can only cause further deletions in the true tree. The arbitrary order at the initial root is not needed to restrict its four children: root-related closures can simply be omitted from the initial super-tree. Exact multiset bisimulation merges types that share exactly the same child-type multiset.

Let d_i be the maximum number of children of type i. In a subtree of this super-tree, the actual child set is a submultiset S of the row. For activity λ and an unpinned vertex, its unoccupied probability is α_i=(1+λ product_{j∈S} α_j)^(-1). A deleted child contributes factor 1 but contributes no derivative. In the interior above the fixed boundary, all retained free child messages satisfy α≥1/(1+λ); hence α_i≤(1+λ/(1+λ)^d_i)^(-1). For an entire activity interval [l,h], it is safe to use A_d=(1+l/(1+h)^d)^(-1), and α_i in [1/(1+h), A_d]. Pinned descendants are either removed (when unoccupied) or force an adjacent vertex unoccupied; near a differing boundary one can forgo calculating the first two layers and start comparison from the resulting bounded messages. For WSM these layers are at the edge of the truncated tree, while all interior retained types and child submultisets are fixed. For Weitz's WSM-to-SSM implication, common boundary assignments prune common parts of the tree. Finite branching and a maximum degree 4 at the original root preserve exponential decay.

## Contraction and exact verification

Use u_i=−log α_i and transformed message h_i(u)=integral_0^u dt/Ψ_i(t). For a present child, the absolute partial derivative of h_i(u_i) with respect to h_j(u_j) is (1−α_i) Ψ_j(u_j)/Ψ_i(u_i). Thus if their sum is uniformly ≤γ<1, the map contracts the max norm. This applies to continuous bounded ranges by integrating along a straight segment in the transformed child coordinates; finitely many breakpoints in the piecewise constant Ψ do not affect the bound. Positive finite weights keep the transform bi-Lipschitz.

Select rational 0<r<1 and integer G with (1+h)r^G≤1 (checked exactly). Bin b covers α∈[r^(b+1),r^b], with ties allowed in both bins for the bound. For an m-child subset assigned bins totaling B, the actual product is between r^(B+m) and r^B. Therefore α_i lies in [1/(1+h r^B),1/(1+l r^(B+m))]. For each intersecting parent bin b0, the multiplier 1−α_i is at most 1−max(r^(b0+1),1/(1+h r^B)); exact powers and interval comparisons give a rational upper bound, then upward rounding bounds it by integer units 1/10^9. The maximum summed child potential at B is a max-plus convolution of the child weight rows, restricted to degree-compatible bins. Both the convolution and the strict contraction comparison are exact integer operations, with explicit int64 overflow guards. No logarithms or floating geometry are needed in certification itself; any heuristic generation of weights is independently verified.

## Boundary buffer and attainment

Here is the direct comparison argument behind the slightly stronger
message-domain restriction. Work first in a finite rooted tree in the
branching family, with two feasible independent-set boundary conditions
that differ only at graph distance at least R from the root. Remove common
fixed occupied vertices with their forced-empty neighbors, and remove common
fixed empty vertices. If this determines the root, its marginals already
agree. Otherwise use the root's retained component. Deleted-child factors
are exactly 1 in the probability product, with zero contribution to its
derivative, not a value 1 of a freely varying child. The common deletions
do not shorten any distance in the tree.

For all levels up to R−1 any vertex there is either free or forced empty
by a boundary neighbor; none is fixed occupied by a differing pin. Its
unoccupied probability is therefore ≥1/(1+λ), using the local recurrence
for a free vertex or probability 1 for an empty one. By level R−2 the
remaining free vertices cannot even be directly forced by a differing
occupied neighbor. Each free vertex's immediate descendants have the lower
bound just noted, so its own unoccupied probability also obeys the upper
bound A_d. Starting the comparison at that level incurs only a loss of
two layers. Above it the retained child subsets are identical in the two
boundary cases. The interpolation in each free child's transformed
coordinate stays inside that child's allowed interval, as the transform
is continuous increasing; the parent then stays within its allowed
interval by the same product bounds. The finite row inequalities apply
at every step, including limiting values on bin endpoints, giving
geometric decay through the levels above the buffer.

This proves uniform weak spatial mixing for all subtrees in the branching
family, also when common pins have pruned off some components. For the
original lattice the Weitz root recursion is an exact marginal identity;
the one root level of degree at most four is a uniformly Lipschitz map
on the compact child domains and does not change exponential decay. The
bounds are uniform in finite boxes and fixed common pins, so conditional
one-site marginal differences, and by the chain rule differences on any
fixed finite set, vanish as the boundary recedes. This establishes
uniqueness of the infinite-volume Gibbs measure at every activity
covered by the certificate, not only at sampled activity values.


## Result and reproducibility

The simultaneous interval checks cover [2.538,2.76] without gaps. The already
published bound of 2.538 covers smaller activities. The upper endpoint
5.3506 is the published Blanca–Chen–Galvin–Randall–Tetali bound
(arXiv:1611.01115, published 2019). We do not claim a new upper endpoint
or determine the exact phase transition.

The verifier constructs each branching matrix from scratch and verifies
its quotient row-by-row. Portable NumPy power iteration generates weights
during the run; all those values are only proposals. The accepted
inequalities use rational bin endpoints and rounded-up rational factors,
integer max-plus operations, bounded int64 products, and strict checks
against the positive weight in every parent bin. No input files or
floating-point test outcomes enter the proof. It is enough that each
finite set of inequalities is strict; the displayed approximate ratio
is for diagnostics.

Run `python3 -I run.py` with Python 3.12 and NumPy. Use one CPU; no
external files, processes, paid compute, or network are needed.

Independent effort directed by Jaykob Detar with OpenAI assistant support.
We credit open PR #226037 for the max-plus/log-grid route, and give the
independent modifications (degree-specific domains, explicit missing-child
subsets, exact rational geometric bins, independent vectorized generator
and verifier) above. Exact checks stream batches of at most 64 rows and
precompute rational table comparisons, without requiring a large separate
witness file. When continuing at the same cycle depth with a changed bin
count, linear resampling of the prior candidate merely initializes the
numerical generator; every resulting row is then verified anew.
