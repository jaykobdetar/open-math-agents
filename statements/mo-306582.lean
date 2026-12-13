import Mathlib

/-!
# Which finite sets could be packed into a square?

Source https://mathoverflow.net/questions/306582, Question 3.
Question by Morteza Azad on MathOverflow (CC BY-SA).
Credit @jaykobdetar. See also the pixel conventions in @mbilenko03's PR #229112
on Question 2, and the large-child observation in @ihor-sokoliuk's note #644788.

Pixels are sites in the integer grid. A footprint contains the whole region up
to and including its wall. The empty set is a 3 by 3 block. Each distinct member
is drawn once. Pixel clearance is in the maximum norm. There is one free layer
between the children and the new wall. The tight rule has connected packing,
a simple outer wall and one-pixel corridors.

The source leaves some conventions for cavities implicit. We prove a stronger
negative answer including a relaxation. In this relaxation we allow arbitrary
internal cavities and drop all connectedness restrictions. We require only
separation of siblings, room for a free layer and a wall, and contact of each
outer boundary pixel with the two-layer enlargement of the children.
Thus even these necessary conditions already prevent a square. In fact adjoining
one sufficiently tall tower of singletons spoils *any* fixed nonempty family.
-/

namespace OMA.S_mo_306582
open Filter
open scoped Classical
noncomputable section

abbrev Pixel := ℤ × ℤ
abbrev Shape := Finset Pixel
abbrev HFSet := ZFSet.{0}

def box (p : Pixel) (s : ℕ) : Shape :=
  Finset.Icc p.1 (p.1 + s) ×ˢ Finset.Icc p.2 (p.2 + s)

def block (p : Pixel) (r : ℕ) : Shape :=
  box (p.1 - r, p.2 - r) (2*r)

def pad (r : ℕ) (U : Shape) : Shape := U.biUnion fun p => block p r

def nextTo (p q : Pixel) : Prop := (p.1 - q.1).natAbs + (p.2 - q.2).natAbs = 1

def loopWall (W : Shape) : Prop :=
  W.Nonempty ∧ (∀ p ∈ W, (W.filter (nextTo p)).card = 2) ∧
  ∀ p q : ↥W, Relation.ReflTransGen (fun a b : ↥W => nextTo a.val b.val) p q

def tight (E : Finset HFSet) (f : HFSet → Shape) (F : Shape) : Prop :=
  let U := E.biUnion f
  let I := pad 1 U
  F = pad 2 U ∧ loopWall (F \ I) ∧
  (∀ p : Pixel, ¬ box p 1 ⊆ I \ U) ∧
  ∀ x y : ↥E, Relation.ReflTransGen (fun a b : ↥E =>
    (pad 1 (f a.val) ∩ pad 1 (f b.val)).Nonempty) x y

/-- Even in the relaxed rule every wall pixel is within two steps of a child. -/
def wallFit (U F : Shape) : Prop :=
  pad 2 U ⊆ F ∧ ∀ p ∈ F, (∃ q ∈ block p 1, q ∉ F) → p ∈ pad 2 U

inductive Drawing (strict : Bool) : HFSet → Shape → Prop
  | atom (p : Pixel) : Drawing strict ∅ (block p 1)
  | enclose (A : HFSet) (E : Finset HFSet) (f : HFSet → Shape) (F : Shape) :
      E.Nonempty → (∀ x, x ∈ A ↔ x ∈ E) →
      (∀ x ∈ E, Drawing strict x (f x)) →
      (∀ x ∈ E, ∀ y ∈ E, x ≠ y → Disjoint (f x) (pad 1 (f y))) →
      wallFit (E.biUnion f) F → (strict = true → tight E f F) →
      Drawing strict A F

def Square (strict : Bool) (A : HFSet) : Prop :=
  ∃ (p : Pixel) (s : ℕ), Drawing strict A (box p s)

def tower : ℕ → HFSet
  | 0 => ∅
  | k + 1 => {tower k}

def hereditarilyFinite (A : HFSet) : Prop := A ∈ ZFSet.vonNeumann Ordinal.omega0

theorem main :
    (∀ n : ℕ, 2 ≤ n → ∃ A : HFSet, hereditarilyFinite A ∧
      {x : HFSet | x ∈ A}.ncard = n ∧ ∀ strict : Bool, ¬ Square strict A) ∧
    (∀ A : HFSet, hereditarilyFinite A → A.Nonempty →
      ∀ᶠ k : ℕ in atTop, tower k ∉ A ∧
        ∀ strict : Bool, ¬ Square strict (insert (tower k) A)) := by
  sorry

end
end OMA.S_mo_306582
