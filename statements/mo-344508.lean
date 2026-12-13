import Mathlib

/-!
# A set of unit fractional Hausdorff measure

Source: https://mathoverflow.net/questions/344508
Question by Dirk on MathOverflow (CC BY-SA).
Credit: @jaykobdetar. See also the earlier statement proposal in PR #257776.

We give an explicit construction for every nonintegral s > 1, in the smallest possible
Euclidean ambient dimension, using the diameter-to-the-power-s convention of Mathlib.
No scale is defined in terms of an unknown Hausdorff measure. Starting with a ball of
diameter one, at stage i put a copy of a finite lattice ball in each parent ball,
using mesh 1/(2m) relative to the parent diameter, with m = M + i. Child diameters are
chosen to conserve the sum of the s-powers of diameters. The set consists of points
lying along infinite branches. Every sufficiently large starting mesh index M works.
-/
namespace OMA.S_mo_344508
open MeasureTheory Filter
noncomputable section

abbrev Space (d : ℕ) := EuclideanSpace ℝ (Fin d)

def grid (d m : ℕ) : Set (Space d) :=
  {z | (∀ i, ∃ k : ℤ, z i = k) ∧ ‖z‖ ≤ (m : ℝ) - d}

def ratio (s : ℝ) (d m : ℕ) : ℝ :=
  (1 / ((grid d m).ncard : ℝ)) ^ (1 / s)

def size (s : ℝ) (d M n : ℕ) : ℝ :=
  ∏ i ∈ Finset.range n, ratio s d (M + i)

abbrev Branch (d M : ℕ) := ∀ i : ℕ, ↥(grid d (M+i))

def center (s : ℝ) {d M : ℕ} (p : Branch d M) (n : ℕ) : Space d :=
  ∑ i ∈ Finset.range n, (size s d M i / (2 * ((M+i : ℕ) : ℝ))) • (p i).val

def dust (s : ℝ) (d M : ℕ) : Set (Space d) :=
  {x | ∃ p : Branch d M, ∀ n, dist x (center s p n) ≤ size s d M n / 2}

theorem main :
    ∀ s : ℝ, 1 < s → (∀ k : ℕ, s ≠ k) →
      ∀ᶠ M : ℕ in atTop, IsCompact (dust s (⌊s⌋₊ + 1) M) ∧
        μH[s] (dust s (⌊s⌋₊ + 1) M) = 1 := by
  sorry

end
end OMA.S_mo_344508

