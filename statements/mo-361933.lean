import Mathlib

/-!
# Closed curves of prescribed length in the unit disk, total absolute curvature

Source: https://mathoverflow.net/questions/361933
Credit: @jaykobdetar

The piecewise answer and sharp examples were described informally by
@jdnsjxhbsjdhj in desk notes #1390454, #1390969, #1391420 and #1391432.
We give the optimum through its full sublevel test. Thus even in the range
without a minimum the infimum is specified exactly, by two elementary functions.

Use the complex plane. As in the question's repeated traversals we allow immersed
curves, with a positive speed and no corners. Use any smooth parametrization of
period 2. The coordinate s is accumulated arclength, t is a lifted tangent
angle in radians, j is its turning number and q accumulates the negative part
of the angular velocity. These primitives have arbitrary additive constants.
Equivalently one gets them from a regular smooth periodic position by lifting
the unit tangent on the real line and integrating speed and negative angular
velocity. The signed curvature is t' / s', so total absolute curvature over one
period is the increment in t + 2q. All periodicity conditions on primitives
include the corresponding increment.

For 2π ≤ K < 4π put b = (K - 2π)/2. The two strict length bounds are
4 + 2b and 2π - b + 2 tan(b/2), the latter used only up to b = π/2.
The first has caught up by then. The endpoint K = 4π is always feasible.
The second assertion gives all the minimizers. Equality of absolute and
absolute signed turn means one sign of curvature, allowing flat arcs.
-/

namespace OMA.S_mo_361933

open Real Set
open scoped ContDiff
noncomputable section

def dir (a : ℝ) : ℂ := Complex.exp ((a : ℂ) * Complex.I)

structure Curve where
  x : ℝ → ℂ
  s : ℝ → ℝ
  t : ℝ → ℝ
  q : ℝ → ℝ
  j : ℤ
  b : ℝ

def admissible (L : ℝ) (g : Curve) : Prop :=
  ContDiff ℝ ∞ g.x ∧ ContDiff ℝ ∞ g.s ∧ ContDiff ℝ ∞ g.t ∧
  ∀ r : ℝ, ‖g.x r‖ ≤ 1 ∧ 0 < deriv g.s r ∧
    HasDerivAt g.x (deriv g.s r • dir (g.t r)) r ∧
    HasDerivAt g.q (max (-(deriv g.t r)) 0) r ∧
    g.x (r+2) = g.x r ∧ g.s (r+2) = g.s r + L ∧
    g.t (r+2) = g.t r + 2 * π * g.j ∧ g.q (r+2) = g.q r + g.b

def turn (g : Curve) : ℝ := 2 * π * g.j + 2 * g.b

def feasible (L K : ℝ) : Prop :=
  4 * π ≤ K ∨
    ∃ b : ℝ, 0 < b ∧ 2 * π + 2 * b ≤ K ∧
      (L < 4 + 2 * b ∨ (b ≤ π/2 ∧ L < 2 * π - b + 2 * tan (b/2)))

def minimizes (L : ℝ) (g : Curve) : Prop :=
  admissible L g ∧ ∀ h : Curve, admissible L h → turn g ≤ turn h

theorem main : ∀ L : ℝ, 2 * π < L → L < 4 * π →
    (∀ K : ℝ, (∃ g : Curve, admissible L g ∧ turn g ≤ K) ↔ feasible L K) ∧
    (∀ g : Curve, minimizes L g ↔ admissible L g ∧ 2 * π + 4 ≤ L ∧
      |g.j| = 2 ∧ turn g = 4 * π) := by
  sorry

end
end OMA.S_mo_361933
