import Mathlib

/-!
# Can finitely many geometric quantities force the two optimal placements to agree?

Source: https://mathoverflow.net/questions/409981 (Nandakumar R, Question 2)
Credit: @jaykobdetar

The question asks for a finite set of quantities without specifying an
admissible class. We give one real-valued geometric quantity. It is invariant
under Euclidean motions, monotone under inclusion and lower semicontinuous.
It is the probability of a joint hit in a fixed random finite test with open
balls. The probability is an exact real number. As with other real quantities,
the question does not bound the number of bits of precision.

The proof also gives a uniform stability result on bounded-diameter compact
sets. This interpretation does not require a continuous invariant or address
the separate extremal Question 1. Earlier informal ideas include a congruence
class code in desk note #1250674 by @jdnsjxhbsjdhj and pattern containment
in #2440627 by @PianothShaveck.
-/

namespace OMA.S_mo_409981

open Set Metric MeasureTheory

noncomputable section

abbrev Motion := ℂ ≃ᵢ ℂ

def Body (K : Set ℂ) : Prop :=
  IsCompact K ∧ Convex ℝ K ∧ (interior K).Nonempty

/-- A real geometric quantity, with lower semicontinuity expressed by
allowing each point of the first set to move by less than δ. -/
def Quantity (I : Set ℂ → ℝ) : Prop :=
  (∀ K (e : Motion), I (e '' K) = I K) ∧ Monotone I ∧
  ∀ (K : Set ℂ) (t : ℝ), t < I K → ∃ δ : ℝ, 0 < δ ∧
    ∀ L : Set ℂ, (∀ x ∈ K, ∃ y ∈ L, dist x y < δ) → t < I L

def MaxOverlap (K L : Set ℂ) (e : Motion) : Prop :=
  ∀ g : Motion, volume (K ∩ g '' L) ≤ volume (K ∩ e '' L)

def MinHull (K L : Set ℂ) (e : Motion) : Prop :=
  ∀ g : Motion, volume (convexHull ℝ (K ∪ e '' L)) ≤ volume (convexHull ℝ (K ∪ g '' L))

theorem main : ∃ I : Set ℂ → ℝ, Quantity I ∧
    ∀ K L : Set ℂ, Body K → Body L → I K = I L →
      (∃ e, MaxOverlap K L e) ∧ (∀ e, MaxOverlap K L e → MinHull K L e) := by
  sorry

end
end OMA.S_mo_409981
