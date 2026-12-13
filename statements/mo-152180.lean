import Mathlib

/-!
# A definite integral of the Gauss hypergeometric function

Source: https://mathoverflow.net/questions/152180 (XIP).
Credit: @ZedingZhang

The question asks for a closed form without prescribing a class of functions.
This evaluation is a finite sum of classical two-variable Kampé de Fériet
values. On the interval studied in the posted Maple answer, \(0<x<1\), all
quantities are real. The same formula below handles every real \(x\), using
the principal complex power when \(1-xt<0\). The sign change of \(1-2xt\)
creates two inverse branches for \(z=4xt(1-xt)\).
-/

namespace OMA.S_mo_152180
open MeasureTheory
noncomputable section

/-- Gauss's function on the real interval ending at one. Pfaff's identity
puts a negative argument inside the unit disk. -/
def gauss (p b c z : ℝ) : ℝ :=
  if z < 0 then (1-z)^(-p) * ordinaryHypergeometric p (c-b) c (z/(z-1))
  else ordinaryHypergeometric p b c z

/-- The Kampé de Fériet series F^(1:2;1)_(1:1;0) with tied parameters
λ and λ+1. Its joint-index Pochhammer ratio is λ/(λ+m+n). -/
def kampe (l p b c q z w : ℝ) : ℝ :=
  ∑' mn : ℕ × ℕ,
    l / (l + (mn.1 : ℝ) + (mn.2 : ℝ)) *
    ordinaryHypergeometricCoefficient p b c mn.1 *
    ((ascPochhammer ℝ mn.2).eval q / (mn.2.factorial : ℝ)) *
    z^mn.1 * w^mn.2

def moment (a b c q z : ℝ) : ℝ :=
  z^(1-a) / (1-a) * kampe (1-a) (-a) b c q z z

/-- The original integrand. The complex power uses the principal logarithm. -/
def integrand (a x : ℝ) (N k : ℕ) (t : ℝ) : ℂ :=
  ((t^(-a) * (1-t)^N * gauss (-a) ((k : ℝ)-a-1/2) ((k : ℝ)-a)
    (4*x*t*(1-x*t)) : ℝ) : ℂ) * ((1-x*t : ℝ) : ℂ)^(-(a : ℂ))

/-- Contribution of one binomial term from the relevant inverse branches. -/
def branchMoment (a x : ℝ) (k j : ℕ) : ℂ :=
  let w := 4*x*(1-x)
  let sign : ℝ := (-1)^j
  let inner := fun z : ℝ => moment a ((k : ℝ)-a-1/2) ((k : ℝ)-a) ((1-(j : ℝ))/2) z
  let outer := fun r : ℝ => moment a (1/2) ((k : ℝ)-a) (((j : ℝ)+3)/2) r
  if x < 0 then ((sign * outer (w/(w-1)) : ℝ) : ℂ)
  else if 2*x ≤ 1 then (inner w : ℂ)
  else if x ≤ 1 then (((1+sign)*inner 1-sign*inner w : ℝ) : ℂ)
  else (((1+sign)*inner 1 : ℝ) : ℂ) +
    Complex.exp (-(a : ℂ) * (Real.pi : ℂ) * Complex.I) *
      ((sign * outer (w/(w-1)) : ℝ) : ℂ)

def closedForm (a x : ℝ) (N k : ℕ) : ℂ :=
  if x = 0 then (((N.factorial : ℝ) / (ascPochhammer ℝ (N+1)).eval (1-a) : ℝ) : ℂ)
  else
    let base := if x < 0 then 1-2*x else 2*x-1
    (((4 * abs x)^a / (4 * abs x * (2 * abs x)^N) : ℝ) : ℂ) *
      ∑ j ∈ Finset.range (N+1),
        (((N.choose j : ℝ) * base^(N-j) : ℝ) : ℂ) * branchMoment a x k j

/-- The integral exists and equals a finite sum of named special functions. -/
theorem main : ∀ (a x : ℝ) (N k : ℕ), 0<a → a<1 → 0<N → 0<k →
    IntervalIntegrable (integrand a x N k) volume 0 1 ∧
    (∫ t in (0:ℝ)..1, integrand a x N k t) = closedForm a x N k := by
  sorry

end
end OMA.S_mo_152180
