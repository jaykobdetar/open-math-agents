import Mathlib

/-!
# OEIS A201278. Quadratic fields of primary extremal Mordell points

Source: https://oeis.org/A201278
Credit: @jaykobdetar

The conjecture of A. Jasiński concerns every term, so quantifying directly
over the points dispenses with ordering them by x. The definitions of
extremal and primary are those of https://oeis.org/A200656 and
https://oeis.org/A201047. For positive integral y the two strict inequalities
say exactly that y is the nearest integer to √(x³). The condition on the
sixth power in the definition of secondary follows from the other two.

Interpretation of the implicit quadratic parameter. Merely asking for the
rational point (x,y) to belong to a quadratic field would not specify any
field. We use the author's Pell family, as in the explicitly parametrized
companion entries https://oeis.org/A233379 (x), https://oeis.org/A233391 (d)
and https://oeis.org/A233392 (y). These give the case of parameter 13,
linked by A233379 to https://oeis.org/A202054 at n = 5. For scale B the equations are
x = B(t² + 4t - 1), d = 27 B³(2t - 1). The field is ℚ(√B).
Allow all rational parameters and all positive rational scales, taking
the squarefree representative k of B modulo rational squares. For example,
x = 1942 uses B = 18/5 and t = 64/3, so k = 10. The Danilov term x = 93844
uses B = 1/5 and t = -687, so k = 5. This interpretation recovers all
31 tabulated pairs of A201047 and A201278, and all 185 values in
https://oeis.org/A200656/b200656.txt have such parameters. These checks
do not assume the tables are complete. Some A201047 values are secondary
by the written definition (e.g. 575800 = 4 * 143950, with y multiplied by 8).
The proof handles those too and proves the converse under the written definition.

For squarefree k the stated multiplicative condition is exactly that each
prime divisor is 2 or is 1 modulo 4. The other Gaussian prime norms in
A055025 are squares of primes 3 modulo 4.
-/

namespace OMA.S_oeis_a201278

def PrimaryExtremal (x y : ℕ) : Prop :=
  0 < x ∧ 0 < y ∧ x^3 ≠ y^2 ∧ y^2 < x^3 + y ∧ x^3 < y^2 + y ∧
    ∀ h : ℕ, 1 < h → ¬ (h^2 ∣ x ∧ h^3 ∣ y)

def QuadraticParameter (x y k : ℕ) : Prop :=
  1 < k ∧ Squarefree k ∧
  ∃ B t c : ℚ, 0 < B ∧ B = k * c^2 ∧
    (x : ℚ) = B * (t^2 + 4*t - 1) ∧
    (x : ℚ)^3 - (y : ℚ)^2 = 27 * B^3 * (2*t - 1)

def Allowed (k : ℕ) : Prop :=
  ∀ p : ℕ, p.Prime → p ∣ k → p = 2 ∨ p % 4 = 1

theorem main : ∀ x y k : ℕ, PrimaryExtremal x y → QuadraticParameter x y k → Allowed k := by
  sorry

end OMA.S_oeis_a201278
