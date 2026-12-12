import Mathlib

/-!
# Partition of the surface of a cube into congruent connected pieces

Source: Nandakumar R, https://mathoverflow.net/questions/492841
Credit: @jaykobdetar

We use the geometric dissection convention, as in the author's comment
about congruent planar regions that fold to wrap the cube. The cube has
side one. Each piece is a copy of the very same flat region. It is folded
continuously using finitely many rigid maps. The images cover the surface.
Cut edges may meet, including two edges of one development, as for a cube
net. No interior point of a development can coincide with any other point,
either of that copy or of any other copy.

We take the first, more restrictive, option in Note 1 of the question.
The planar region is compact and is the closure of a path-connected
nonempty interior, so no joining of regions only at isolated points is
needed. This also gives a dissection under the second option. We ask for
every positive number of pieces, not just the cases in the answers.
-/

namespace OMA.S_mo_492841

abbrev Plane := ℝ × ℝ
abbrev Space := ℝ × ℝ × ℝ

def surface : Set Space :=
  {p | 0 ≤ p.1 ∧ p.1 ≤ 1 ∧ 0 ≤ p.2.1 ∧ p.2.1 ≤ 1 ∧ 0 ≤ p.2.2 ∧ p.2.2 ≤ 1 ∧
       (p.1 = 0 ∨ p.1 = 1 ∨ p.2.1 = 0 ∨ p.2.1 = 1 ∨ p.2.2 = 0 ∨ p.2.2 = 1)}

def Region (S : Set Plane) : Prop :=
  IsCompact S ∧ IsPathConnected (interior S) ∧ closure (interior S) = S

/-- Squared Euclidean distances in the plane and in space, in coordinates. -/
def Rigid (g : Plane → Space) : Prop :=
  ∀ p q, ((g p).1 - (g q).1)^2 + ((g p).2.1 - (g q).2.1)^2 +
    ((g p).2.2 - (g q).2.2)^2 = (p.1 - q.1)^2 + (p.2 - q.2)^2

/-- A continuous piecewise rigid folding on a common planar development. -/
def Folds (S : Set Plane) (f : Plane → Space) : Prop :=
  ContinuousOn f S ∧ ∃ G : Set (Plane → Space), G.Finite ∧
    (∀ g ∈ G, Rigid g) ∧ ∀ p ∈ S, ∃ g ∈ G, f p = g p

def Dissection (n : ℕ) : Prop :=
  ∃ S : Set Plane, Region S ∧ ∃ f : Fin n → Plane → Space,
    (∀ i, Folds S (f i)) ∧
    (∀ q, q ∈ surface ↔ ∃ i, ∃ p ∈ S, f i p = q) ∧
    ∀ i j, ∀ p ∈ interior S, ∀ q ∈ S, f i p = f j q → i = j ∧ p = q

theorem main : ∀ n : ℕ, 0 < n → Dissection n := by
  sorry

end OMA.S_mo_492841
