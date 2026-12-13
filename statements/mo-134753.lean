import Mathlib

/-!
# Upper bounds on art gallery problems using independent witnesses

Source: https://mathoverflow.net/questions/134753
Credit: @jaykobdetar

The question asks whether the linear separation for general simple polygons
can also occur for orthogonal ones. We give a family of bad examples. With
6n+4 vertices, at least n/2 guards are required, yet there are at most three
independent witnesses. In particular the ratio is at least (v-4)/36 for
these v-vertex polygons. Both guards and witnesses may lie on the boundary.

We specify the polygons by vertical columns. This is an explicit subclass
sufficient for the requested examples. The bottom and top are horizontal
step chains, with the vertical jump segments included. They are disjoint
since the entire bottom chain lies below h and the entire top chain above
h. Joining their ends at the left and right gives a simple closed orthogonal
polygon. The closed region is precisely the union of the closed columns.
Each of the k-1 internal seams has a nonzero jump on exactly one chain, so
adds two vertices to the four end vertices. Collinear points are not counted.
-/

namespace OMA.S_mo_134753

open Set
noncomputable section

abbrev Point := ℝ × ℝ

def Strip (v : ℕ) (P : Set Point) : Prop :=
  ∃ k : ℕ, 0 < k ∧ v = 2*k+2 ∧ ∃ (x lo hi : ℕ → ℝ) (h : ℝ),
    (∀ i < k, x i < x (i+1) ∧ lo i < h ∧ h < hi i) ∧
    (∀ i, i+1 < k →
      (lo i ≠ lo (i+1) ∧ hi i = hi (i+1)) ∨
      (lo i = lo (i+1) ∧ hi i ≠ hi (i+1))) ∧
    P = ⋃ i < k, (Icc (x i) (x (i+1))) ×ˢ (Icc (lo i) (hi i))

def Sees (P : Set Point) (p q : Point) : Prop := segment ℝ p q ⊆ P

def Guards (P : Set Point) (G : Finset Point) : Prop :=
  (G : Set Point) ⊆ P ∧ ∀ p ∈ P, ∃ g ∈ G, Sees P p g

def Independent (P : Set Point) (W : Finset Point) : Prop :=
  (W : Set Point) ⊆ P ∧ ∀ p ∈ W, ∀ q ∈ W, p ≠ q →
    ¬ ∃ g ∈ P, Sees P p g ∧ Sees P q g

theorem main : ∀ n : ℕ, 0 < n → ∃ P : Set Point,
    Strip (6*n+4) P ∧ (∃ G, Guards P G) ∧
    (∀ G, Guards P G → n ≤ 2*G.card) ∧
    (∀ W, Independent P W → W.card ≤ 3) := by
  sorry

end
end OMA.S_mo_134753
