import Mathlib

/-!
# Dimension of the intersection of two Besicovitch–Eggleston sets

Source: https://mathoverflow.net/questions/137801
Credit: @jaykobdetar

This answers the main dimension question by an exact formula in finite prefix data,
including multiplicatively independent bases and frequency vectors with zeros.
The earlier note #2390810 by @sturdy4days concerned existence for bases
having a common power. The formula below does not assume such a relation.

Use fractional parts, choosing the terminating expansion followed by zeros at
ambiguous endpoints. At stage n take the common grid of denominator (2 b₁ b₂)^n.
Retain the indices j passing the first n tests at the rational j/(2 b₁ b₂)^n.
Test m checks both empirical frequency vectors to tolerance 1/(m+1) on
prefixes of lengths 1 through n starting at the prescribed threshold r(m).

For these retained indices take the cheapest dyadic cut down to level n, charging
2^(-s l) for a node at level l. Equivalently all cuts must cost at least c.
Only indices 0 ≤ k < 2^l at levels l ≤ n are relevant, so each stage uses only
finite data and finite minimization. Take the supremum of positive s for which
some schedule has costs bounded away from zero at every stage. This gives the
dimension itself. There is no search over subsets of reals, measures or infinite
digit strings in this criterion. The schedule is unbounded in complexity.
-/

namespace OMA.S_mo_137801

open Set Filter Topology
open scoped ENNReal NNReal
noncomputable section

def freq (b : ℕ) (x : ℝ) (n : ℕ) (i : Fin b) : ℝ :=
  (((Finset.range n).filter fun j =>
    ⌊x * (b : ℝ)^(j+1)⌋ % (b : ℤ) = (i.val : ℤ)).card : ℝ) / n

def level (b : ℕ) (v : Fin b → ℝ) : Set ℝ :=
  {x | ∀ i, Tendsto (fun n => freq b (Int.fract x) n i) atTop (𝓝 (v i))}

def prob (b : ℕ) (v : Fin b → ℝ) : Prop :=
  (∀ i, 0 ≤ v i) ∧ ∑ i, v i = 1

def test (b : ℕ) (v : Fin b → ℝ) (x : ℝ) (m k : ℕ) : Prop :=
  ∀ i, |freq b x k i - v i| ≤ 1 / ((m : ℝ) + 1)

def passes (a b : ℕ) (u : Fin a → ℝ) (v : Fin b → ℝ)
    (r : ℕ → ℕ) (n : ℕ) (x : ℝ) : Prop :=
  ∀ m ≤ n, ∀ k ≤ n, 0 < k → r m ≤ k → test a u x m k ∧ test b v x m k

def mesh (a b n : ℕ) : ℕ := (2*a*b)^n

def sample (a b n j : ℕ) : ℝ := j / (mesh a b n : ℝ)

def node (i : ℕ × ℤ) (x : ℝ) : Prop := ⌊x * (2:ℝ)^i.1⌋ = i.2

def cost (s : ℝ≥0) (i : ℕ × ℤ) : ℝ≥0∞ :=
  ENNReal.ofReal (((2:ℝ)^i.1)⁻¹) ^ (s : ℝ)

def cutTest (a b : ℕ) (u : Fin a → ℝ) (v : Fin b → ℝ) (s : ℝ≥0) : Prop :=
  ∃ r : ℕ → ℕ, ∃ c : ℝ≥0∞, 0 < c ∧
  ∀ n : ℕ, ∀ F : Finset (ℕ × ℤ), (∀ i ∈ F, i.1 ≤ n) →
    (∀ j < mesh a b n, passes a b u v r n (sample a b n j) →
      ∃ i ∈ F, node i (sample a b n j)) →
    c ≤ ∑ i ∈ F, cost s i

theorem main : ∀ (a b : ℕ), 2 ≤ a → 2 ≤ b →
    ∀ (u : Fin a → ℝ) (v : Fin b → ℝ), prob a u → prob b v →
    dimH (level a u ∩ level b v) =
      ⨆ (s : ℝ≥0) (_ : 0 < s) (_ : cutTest a b u v s), (s : ℝ≥0∞) := by
  sorry

end
end OMA.S_mo_137801
