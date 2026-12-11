import Mathlib

/-!
# OEIS A202054. Does the least positive-d Mordell abscissa exist at every listed scale?

Source: https://oeis.org/A202054
Credit: @jaykobdetar

The inputs range over https://oeis.org/A202057. The coordinates and d are
ordinary integers, as in https://oeis.org/A202055 and https://oeis.org/A202056.
The source leaves the quadratic family implicit. We interpret the label √k
by A. Jasiński's companion formulas
https://oeis.org/A233379 (x), https://oeis.org/A233391 (d) and
https://oeis.org/A233392 (y). These give the scale 13 case, explicitly
identified with A202054(5) in A233379. The factor 59319 there is 27 * 13³.

Use the indicated scale k itself and allow every rational t. Indeed the
listed minima distinguish 2 from 8, though they give the same field.
The x and d equations below imply y² = k³ (t² + t - 1)² ((t+5)² + 1).
This normalization gives exactly the eight tabulated minima for
k = 2, 5, 8, 10, 13, 17, 20, 26 at t = 2, 33, 2, 112, 13, 263, 19/2, 510.
In particular one must allow nonintegral t. No extremality, primitivity,
or extra conditions on the quadratic parameter are imposed.
-/

namespace OMA.S_oeis_a202054

def Listed (k : ℕ) : Prop :=
  0 < k ∧ ¬ IsSquare k ∧ ∀ p : ℕ, p.Prime → p ∣ k → p % 4 = 1 ∨ p = 2

def IntegralPoint (k : ℕ) (x : ℤ) : Prop :=
  ∃ y : ℤ, y^2 < x^3 ∧ ∃ t : ℚ,
    (x : ℚ) = k * (t^2 + 4*t - 1) ∧
    (x : ℚ)^3 - (y : ℚ)^2 = 27 * (k : ℚ)^3 * (2*t - 1)

theorem main : ∀ k : ℕ, Listed k → ∃ x, IsLeast {z : ℤ | IntegralPoint k z} x := by
  sorry

end OMA.S_oeis_a202054
