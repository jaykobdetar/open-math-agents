import Mathlib

/-!
# Can area and perimeter of intersection be maximized simultaneously?

Source: https://mathoverflow.net/questions/413124, Question 2, the explicit claim.
Question by Nandakumar R on MathOverflow (CC BY-SA).
Credit: @jaykobdetar. See also the earlier statement proposal in PR #186567.

The two convex regions are compact planar bodies of equal area, perimeter and diameter.
We keep the first body fixed. The second can undergo an arbitrary orthogonal transformation
(including a reflection) followed by an arbitrary translation. The claim is that one placement
maximizes both intersection functionals. We identify the Euclidean plane with ℂ, use
Lebesgue area and use Cauchy's perimeter formula, half the integral of projection length
over a full turn. This gives zero for an empty set or a point and twice the length for a
segment, the continuous convex-geometric convention.
-/
namespace OMA.S_mo_413124

open MeasureTheory Real
noncomputable section

def proj (t : ℝ) (z : ℂ) : ℝ := cos t * z.re + sin t * z.im

def perimeter (K : Set ℂ) : ℝ :=
  ∫ t in -π..π, Metric.diam (proj t '' K) / 2

def Body (K : Set ℂ) : Prop := Convex ℝ K ∧ IsCompact K ∧ (interior K).Nonempty

def overlap (K L : Set ℂ) (U : ℂ ≃ₗᵢ[ℝ] ℂ) (z : ℂ) : Set ℂ :=
  K ∩ (fun w => U w + z) '' L

theorem main :
    ∀ K L : Set ℂ, Body K → Body L → volume K = volume L →
      perimeter K = perimeter L → Metric.diam K = Metric.diam L →
      ∃ (U : ℂ ≃ₗᵢ[ℝ] ℂ) (z : ℂ),
        (∀ (V : ℂ ≃ₗᵢ[ℝ] ℂ) (w : ℂ), volume (overlap K L V w) ≤ volume (overlap K L U z)) ∧
        (∀ (V : ℂ ≃ₗᵢ[ℝ] ℂ) (w : ℂ), perimeter (overlap K L V w) ≤ perimeter (overlap K L U z)) := by
  sorry

end
end OMA.S_mo_413124
