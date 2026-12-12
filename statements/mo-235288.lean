import Mathlib

/-!
# Points covered by one translate of the Euclidean ball

Source: https://mathoverflow.net/questions/235288
Question by Will Sawin on MathOverflow, CC BY-SA 4.0.
Credit: @jaykobdetar
See also @koganei's earlier statement proposal in PR #200593.

We take the growing Euclidean ball suggested in the question. Lebesgue
measure on a tuple is product measure. The joint limit uses the product
order, so the radius and the number of points may diverge independently.
For each fixed positive dimension the limit exists and is positive.
The limit constants go to zero as the dimension tends to infinity.
-/

namespace OMA.S_mo_235288

open MeasureTheory Metric Filter Topology

abbrev E (d : ℕ) := EuclideanSpace ℝ (Fin d)

def covered (d n : ℕ) (r : ℝ) : Set (Fin n → E d) :=
  {x | (∀ i, x i ∈ closedBall 0 r) ∧ ∃ z, ∀ i, x i ∈ closedBall z 1}

noncomputable def ratio (d n : ℕ) (r : ℝ) : ℝ :=
  volume.real (covered d n r) /
    (volume.real (closedBall (0 : E d) r) *
      volume.real (closedBall (0 : E d) 1) ^ (n - 1) * (n : ℝ) ^ d)

theorem main : ∃ C : ℕ → ℝ,
    (∀ d : ℕ, 0 < d → 0 < C d ∧
      Tendsto (fun p : ℕ × ℝ => ratio d p.1 p.2) atTop (𝓝 (C d))) ∧
    Tendsto C atTop (𝓝 0) := by
  sorry

end OMA.S_mo_235288
