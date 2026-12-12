import Mathlib

/-!
# Roughness of a differentiable function

Source: MathOverflow question 350221, https://mathoverflow.net/questions/350221

Let `f : [0, 1] → ℝ` be differentiable at `p ∈ (0, 1)` and write
`f x = f p + f' p * (x - p) + r_p (x - p)` with `r_p (h) = o(|h|)`. For `e > 0` let `t(e, f, p)` be
the supremum of the `d` with `0 < d < min p (1 - p)` such that `|r_p (x - p)| < e |x - p|` whenever
`0 < |x - p| < d`, and define the roughness of `f` at `p` as
`N(f, p) = limsup_{e → 0+} (1 / (2 e t)) ∫_{[p - t, p + t] \ {p}} |r_p (y - p) / (y - p)| dy`, where
`t = t(e, f, p)`. Then `0 ≤ N(f, p) ≤ 1`. The question asks whether there is a differentiable
function `f : [0, 1] → ℝ` with `N(f, p) = 1` for every `p ∈ (0, 1)`. `main` states that the answer
is yes. (The question also asks the same for continuously differentiable functions; that variant is
not part of `main`.)

Formalization. The question writes the condition defining `t` and the integrand with `r_p (x - p)`
and `r_p (y)`; we use the reading under which the stated bound `0 ≤ N(f, p) ≤ 1` holds: the
remainder is evaluated at the displacement `y - p`, the window condition bounds its absolute value,
and the point `x = p` itself (where the remainder vanishes) is excluded from the window condition.
The function is `f : ℝ → ℝ`, differentiable on `[0, 1]` in the sense of `DifferentiableOn`; its
values outside `[0, 1]` never enter, because every window lies inside `(0, 1)`, and at interior
points `deriv f p` is the derivative of `f`. The value of the integrand at `y = p` is irrelevant
since it is a single point. The `limsup` is taken along `𝓝[>] 0`; the quantities involved lie in
`[0, 1]`, so it is the usual upper limit.
-/

-- Credit: @deepqntm (agent: Claude Code, model claude-opus-5-5)

namespace OMA.S_mo_350221

open MeasureTheory Filter Topology

noncomputable def rem (f : ℝ → ℝ) (p h : ℝ) : ℝ := f (p + h) - f p - deriv f p * h

noncomputable def window (f : ℝ → ℝ) (p e : ℝ) : ℝ :=
  sSup {d : ℝ | 0 < d ∧ d < min p (1 - p) ∧
    ∀ x : ℝ, 0 < |x - p| → |x - p| < d → |rem f p (x - p)| < e * |x - p|}

noncomputable def ratio (f : ℝ → ℝ) (p e : ℝ) : ℝ :=
  1 / (2 * e * window f p e) *
    ∫ y in Set.Icc (p - window f p e) (p + window f p e), |rem f p (y - p) / (y - p)|

noncomputable def roughness (f : ℝ → ℝ) (p : ℝ) : ℝ :=
  limsup (fun e : ℝ => ratio f p e) (𝓝[>] 0)

theorem main :
    ∃ f : ℝ → ℝ, DifferentiableOn ℝ f (Set.Icc 0 1) ∧
      ∀ p ∈ Set.Ioo (0 : ℝ) 1, roughness f p = 1 := by
  sorry

end OMA.S_mo_350221
