import FormalConjectures.Wikipedia.GoodmanConjecture

/-! # Reduction of Goodman’s conjecture to high-degree polynomials of the same disk valency -/

namespace OMA.R_GoodmanConjecture_goodman_conjecture_R2

open GoodmanConjecture Filter Topology Polynomial

lemma exists_regular_value (P : Polynomial ℂ) (hd : 0 < P.natDegree)
    {ε : ℝ} (he : 0 < ε) :
    ∃ w : ℂ, ‖w‖ < ε ∧ (P - C w).Separable := by
  classical
  have hi := infinite_of_mem_nhds (0 : ℂ) (Metric.ball_mem_nhds _ he)
  obtain ⟨w, hw, hc⟩ := hi.exists_notMem_finset (P.derivative.roots.toFinset.image P.eval)
  refine ⟨w, by simpa [Metric.mem_ball, dist_zero_right] using hw, ?_⟩
  apply (Polynomial.isCoprime_iff_aeval_ne_zero_of_isAlgClosed ℂ ℂ _ _).2
  intro z
  simp only [derivative_C, sub_zero, aeval_def, eval₂_eq_eval_map,
    map_sub, map_C, eval_C, Algebra.algebraMap_self, Polynomial.map_id, RingHom.id_apply] 
  by_cases hz : P.eval z = w
  · right
    intro h
    apply hc
    exact Finset.mem_image.mpr ⟨z, Multiset.mem_toFinset.mpr
      ((mem_roots (derivative_ne_zero.mpr hd.ne')).mpr h), hz⟩
  · left
    exact sub_ne_zero.mpr hz

lemma outer_preimage (P : Polynomial ℂ) {p : ℕ}
    (h : IsPValent P.eval p) (hd : p < P.natDegree) (w : ℂ)
    (hs : (P - C w).Separable) :
    ∃ z : ℂ, 1 ≤ ‖z‖ ∧ P.eval z = w := by
  classical
  let Q := P - C w
  have hQ : Q ≠ 0 := by
    intro hzero
    have H : Q.natDegree = P.natDegree := natDegree_sub_C
    rw [hzero, natDegree_zero] at H
    omega
  have hcard : Q.roots.toFinset.card = P.natDegree := by
    rw [Multiset.toFinset_card_of_nodup (nodup_roots hs),
      ← (IsAlgClosed.splits Q).natDegree_eq_card_roots, natDegree_sub_C]
  by_contra! hh
  have hsub : (Q.roots.toFinset : Set ℂ) ⊆ {z ∈ Metric.ball 0 1 | P.eval z = w} := by
    intro z hz
    have H : P.eval z = w := by
      simpa [Q, Polynomial.IsRoot, sub_eq_zero] using (mem_roots hQ).mp (Multiset.mem_toFinset.mp hz)
    refine ⟨?_, H⟩
    simpa [Metric.mem_ball, dist_zero_right] using lt_of_not_ge (fun hz' => hh z hz' H)
  have H := (Set.encard_le_encard hsub).trans (h.atMost w)
  rw [Set.encard_coe_eq_coe_finsetCard, hcard] at H
  exact (not_le_of_gt hd) (by exact_mod_cast H)

/-- A polynomial whose disk valency is below its degree cannot have a leading coefficient
larger in modulus than the sum of all preceding coefficient moduli. -/
theorem leading_le (P : Polynomial ℂ) {p : ℕ} (h : IsPValent P.eval p) (hd : p < P.natDegree) :
    ‖P.coeff P.natDegree‖ ≤ ∑ j ∈ Finset.range P.natDegree, ‖P.coeff j‖ := by
  classical
  by_contra! hlt
  obtain ⟨w, hw, hs⟩ := exists_regular_value P (by omega) (sub_pos.mpr hlt)
  obtain ⟨z, hz, hval⟩ := outer_preimage P h hd w hs
  let d := P.natDegree
  have hzpow : 1 ≤ ‖z‖^d := one_le_pow₀ hz
  have eqn : P.coeff d * z^d = w - ∑ j ∈ Finset.range d, P.coeff j*z^j := by
    rw [eval_eq_sum_range, Finset.sum_range_succ] at hval
    linear_combination hval
  have hsum : ‖P.coeff d‖ * ‖z‖^d ≤ ‖w‖ +
      (∑ j ∈ Finset.range d, ‖P.coeff j‖) * ‖z‖^d := by
    rw [← norm_pow, ← norm_mul, eqn]
    apply (norm_sub_le _ _).trans
    apply add_le_add_right
    apply (norm_sum_le _ _).trans
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro j hj
    rw [norm_mul, norm_pow, norm_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hz (Finset.mem_range.mp hj).le) (norm_nonneg _)
  change ‖w‖ < ‖P.coeff d‖ - ∑ j ∈ Finset.range d, ‖P.coeff j‖ at hw
  have hh := mul_le_mul_of_nonneg_left hzpow (norm_nonneg w)
  have bad := mul_lt_mul_of_pos_right hw (lt_of_lt_of_le zero_lt_one hzpow)
  nlinarith

lemma first_weight (p k : ℕ) (hk : 1 ≤ k) (hkp : k ≤ p) :
    1 ≤ (2 * k * (p + 1 + p).factorial : ℝ) /
      ((p-k).factorial * (p+k).factorial * (((p : ℝ)+1)^2-k^2)) := by
  let a := p-k
  let m := p+1+p
  have he : m - a = p+k+1 := by dsimp [m,a]; omega
  have hf := Nat.choose_mul_factorial_mul_factorial (n := m) (k := a) (by dsimp [m,a]; omega)
  rw [he, Nat.factorial_succ] at hf
  have hf' : (m.choose a : ℝ) * (a.factorial : ℝ) *
      (((p : ℝ)+k+1) * (p+k).factorial) = (m.factorial : ℝ) := by exact_mod_cast hf
  have hc := Nat.choose_le_choose a (show a+1 ≤ m by dsimp [a,m]; omega)
  rw [Nat.choose_succ_self_right] at hc
  have hc' : (a : ℝ)+1 ≤ (m.choose a : ℝ) := by exact_mod_cast hc
  have hk' : (1:ℝ) ≤ k := by exact_mod_cast hk
  have ha : (a : ℝ) = (p : ℝ)-k := Nat.cast_sub hkp
  have hsq : ((p:ℝ)+1)^2-k^2 = ((a:ℝ)+1)*((p:ℝ)+k+1) := by rw [ha]; ring
  rw [hsq, le_div_iff₀ (by positivity), one_mul]
  change (a.factorial : ℝ) * (p+k).factorial * _ ≤ 2*k*(m.factorial : ℝ)
  rw [← hf']
  have H : (a:ℝ)+1 ≤ (2*(k:ℝ))*(m.choose a : ℝ) :=
    hc'.trans (le_mul_of_one_le_left (by positivity) (by linarith))
  have H' := mul_le_mul_of_nonneg_right H (show (0:ℝ) ≤
      (a.factorial : ℝ)*(p+k).factorial*((p:ℝ)+k+1) by positivity)
  linarith only [H']

lemma coeff_eval (P : Polynomial ℂ) (k : ℕ) :
    GoodmanConjecture.coeff P.eval k = P.coeff k := by
  have iter (n : ℕ) : iteratedDeriv n P.eval = (derivative^[n] P).eval := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [iteratedDeriv_succ, ih, Function.iterate_succ_apply']
      funext z
      exact Polynomial.deriv _
  rw [GoodmanConjecture.coeff, iter]
  change (derivative^[k] P).eval 0 / _ = _
  rw [← coeff_zero_eq_eval_zero, coeff_iterate_derivative]
  simp [Nat.descFactorial_self, nsmul_eq_mul, Nat.factorial_ne_zero]

/-- Goodman's exact bound for every normalized polynomial of degree at most one
more than its disk valency, for every requested coefficient index. -/
theorem degree_le_valency_succ (P : Polynomial ℂ) {p n : ℕ}
    (hf : IsPValent P.eval p) (hz : IsNormalized P.eval)
    (hd : P.natDegree ≤ p+1) (hn : p < n) :
    ‖GoodmanConjecture.coeff P.eval n‖ ≤ goodmanBound P.eval p n := by
  have hzero : P.coeff 0 = 0 := by simpa [coeff_zero_eq_eval_zero] using hz.map_zero
  unfold goodmanBound
  simp only [coeff_eval]
  by_cases h : n ≤ P.natDegree
  · have H : P.natDegree = p+1 := by omega
    have N : n = p+1 := by omega
    subst n
    have hh := leading_le P hf (by omega)
    rw [H, Nat.range_succ_eq_Icc_zero,
      ← Finset.insert_Icc_add_one_left_eq_Icc (Nat.zero_le p)] at hh
    simp [Finset.sum_insert, hzero] at hh
    apply le_trans hh
    apply Finset.sum_le_sum
    intro k hk
    obtain ⟨hk1,hkp⟩ := Finset.mem_Icc.mp hk
    apply le_mul_of_one_le_left (norm_nonneg _)
    simpa using first_weight p k hk1 hkp
  · rw [coeff_eq_zero_of_natDegree_lt (by omega : P.natDegree < n), norm_zero]
    apply Finset.sum_nonneg
    intro k hk
    have hk' : (k : ℝ) < n := by exact_mod_cast (Finset.mem_Icc.mp hk).2.trans_lt hn
    have : (0 : ℝ) < (n : ℝ)^2 - k^2 := by nlinarith [sq_nonneg ((n : ℝ)-k)]
    positivity

def H1 : Prop :=
  ∀ (f : ℂ → ℂ) (p : ℕ), IsPValent f p → IsNormalized f →
    ∃ P : ℕ → Polynomial ℂ,
      (∀ m, IsPValent (P m).eval p ∧ (P m).coeff 0 = 0) ∧
      ∀ k, Tendsto (fun m => (P m).coeff k) atTop (𝓝 (coeff f k))

def H2 : Prop :=
  ∀ (P : Polynomial ℂ) (p n : ℕ),
    (∀ w : ℂ, {z ∈ Metric.ball (0 : ℂ) 1 | P.eval z = w}.encard ≤ p) →
    (∃ w : ℂ, {z ∈ Metric.ball (0 : ℂ) 1 | P.eval z = w}.encard = p) →
    P.coeff 0 = 0 → p + 2 ≤ P.natDegree → p < n →
    ‖P.coeff n‖ ≤ ∑ k ∈ Finset.Icc 1 p,
      (2 * k * (n + p).factorial : ℝ) /
        ((p-k).factorial * (p+k).factorial * (n-p-1).factorial *
          ((n : ℝ)^2-k^2)) * ‖P.coeff k‖

theorem main : H1 → H2 → type_of% @GoodmanConjecture.goodman_conjecture := by
  intro hd hp f p n hf hz hn
  obtain ⟨P, hP, hc⟩ := hd f p hf hz
  unfold goodmanBound
  apply le_of_tendsto_of_tendsto' (hc n).norm
  · exact tendsto_finsetSum _ fun k _ => tendsto_const_nhds.mul (hc k).norm
  · intro m
    by_cases hd : (P m).natDegree ≤ p + 1
    · have hzP : IsNormalized (P m).eval :=
        ⟨by simpa only [← Polynomial.coeff_zero_eq_eval_zero] using (hP m).2⟩
      simpa only [goodmanBound, coeff_eval] using
        degree_le_valency_succ (P m) (hP m).1 hzP hd hn
    · exact hp (P m) p n (hP m).1.atMost (hP m).1.exactly (hP m).2 (by omega) hn

end OMA.R_GoodmanConjecture_goodman_conjecture_R2
