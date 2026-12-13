import Mathlib

/-!
# A negative answer to existence of barycenters

Source https://mathoverflow.net/questions/277510 (seub).
Credit: @jaykobdetar. PR #186872 proposed the separate metric-space formulation.
Here we treat the original Riemannian question, including the finite-support case.

A counterexample in a single global chart suffices. The domain is open and
convex in real six-space, hence a simply connected manifold without boundary.
The metric is dr² + sinh²(r) |dx|². We check the Levi-Civita equations on
constant fields in the chart, and the sign of the curvature numerator
g(R(u,v)v,u) whenever the denominator is positive.

We specify the Riemannian distance intrinsically by a geodesic metric inducing
the chart topology with the indicated infinitesimal quadratic form. In fact we
require an exact decomposition of squared distance into the two squared
coordinate increments with coefficients continuous at the base point. This
gives the metric tensor there (and the usual length on smooth curves). We
require both a constant-speed segment and uniqueness at each parameter.
Finally the probability measure is the average of five point masses.
-/

namespace OMA.S_mo_277510
noncomputable section
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff

abbrev E := EuclideanSpace ℝ (Fin 5)
abbrev P := ℝ × E

def base : Set E := {x | (∀ i, 0 < x i) ∧ ∑ i, x i < 11 / 5}
def domain : Set P := Ioi 0 ×ˢ base

def g (p u v : P) : ℝ :=
  u.1 * v.1 + sinh p.1 ^ 2 * ⟪u.2, v.2⟫

def Γ (p u v : P) : P :=
  (-(sinh p.1 * cosh p.1) * ⟪u.2, v.2⟫,
    (cosh p.1 / sinh p.1) • (u.1 • v.2 + v.1 • u.2))

def curvature (p u v w : P) : P :=
  deriv (fun t : ℝ => Γ (p + t • u) v w) 0 -
    deriv (fun t : ℝ => Γ (p + t • v) u w) 0 +
    Γ p u (Γ p v w) - Γ p v (Γ p u w)

def NegativelyCurved : Prop :=
  (∀ u v, ContDiff ℝ ∞ (fun p => g p u v)) ∧
  (∀ p ∈ domain, ∀ u, u ≠ 0 → 0 < g p u u) ∧
  (∀ p ∈ domain, ∀ u v, Γ p u v = Γ p v u) ∧
  (∀ p ∈ domain, ∀ u v w,
    HasDerivAt (fun t : ℝ => g (p + t • u) v w) (g p (Γ p u v) w + g p v (Γ p u w)) 0) ∧
  ∀ p ∈ domain, ∀ u v, g p u v ^ 2 < g p u u * g p v v →
    g p (curvature p u v v) u < 0

def d (p q : P) : ℝ :=
  arcosh (cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos ‖p.2 - q.2‖)

def RiemannianDistance : Prop :=
  (∀ p ∈ domain, ∀ q ∈ domain, 0 ≤ d p q ∧ (d p q = 0 ↔ p = q) ∧ d p q = d q p) ∧
  (∀ p ∈ domain, ∀ q ∈ domain, ∀ z ∈ domain, d p q ≤ d p z + d z q) ∧
  (∀ p ∈ domain, ∃ A B : P → ℝ, ContinuousAt A p ∧ ContinuousAt B p ∧
    A p = 1 ∧ B p = sinh p.1 ^ 2 ∧ ∀ q ∈ domain,
    d p q ^ 2 = A q * (q.1 - p.1) ^ 2 + B q * ‖q.2 - p.2‖ ^ 2) ∧
  ∀ p ∈ domain, ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧
    ∀ q ∈ domain, d p q < δ → dist p q < ε

def UniquelyGeodesic : Prop :=
  ∀ p ∈ domain, ∀ q ∈ domain, ∃ γ : ℝ → P,
    γ 0 = p ∧ γ 1 = q ∧
    (∀ t ∈ Icc (0 : ℝ) 1, γ t ∈ domain) ∧
    (∀ s ∈ Icc (0 : ℝ) 1, ∀ t ∈ Icc (0 : ℝ) 1,
      d (γ s) (γ t) = |s - t| * d p q) ∧
    ∀ t ∈ Icc (0 : ℝ) 1, ∀ z ∈ domain, d p z = t * d p q →
      d z q = (1 - t) * d p q → z = γ t

def energy (a : Fin 5 → P) (x : P) : ℝ := (∑ i, d x (a i) ^ 2) / 10

theorem main :
    IsOpen domain ∧ Convex ℝ domain ∧ NegativelyCurved ∧
    RiemannianDistance ∧ UniquelyGeodesic ∧
    ∃ a : Fin 5 → P, (∀ i, a i ∈ domain) ∧
      ¬ ∃ x ∈ domain, IsMinOn (energy a) domain x := by
  sorry

end
end OMA.S_mo_277510
