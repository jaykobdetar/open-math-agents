import OMAStatements.S_mo_152180

-- The formulation is ZedingZhang's, PR #248693. We prove it here for all real x.
-- uses note #2302346
-- uses note #2304339
-- The zero case below is from the latter note, attributed to @ZedingZhang.
namespace HyperIntegralZero
open MeasureTheory OMA.S_mo_152180

private lemma poch_prod (x : ℝ) (n : ℕ) :
    (((ascPochhammer ℝ n).eval x : ℝ) : ℂ) = ∏ j ∈ Finset.range n, ((x : ℂ) + j) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [ascPochhammer_succ_eval, Finset.prod_range_succ]
    push_cast
    rw [ih]

theorem integral_at_zero {a : ℝ} (ha : a<1) (N k : ℕ) :
    IntervalIntegrable (integrand a 0 N k) volume 0 1 ∧
      (∫ t in (0:ℝ)..1, integrand a 0 N k t) = closedForm a 0 N k := by
  let u : ℂ := 1-(a : ℂ)
  let v : ℂ := (N : ℂ)+1
  let f := fun t : ℝ => (t : ℂ)^(u-1) * (1-(t : ℂ))^(v-1)
  have hu : 0<u.re := by simpa [u] using sub_pos.mpr ha
  have hv : 0<v.re := by simp [v]; positivity
  have eq : Set.EqOn (integrand a 0 N k) f (Set.uIcc (0:ℝ) 1) := by
    intro t ht
    have ht0 := (Set.uIcc_of_le (by norm_num : (0:ℝ)≤1) ▸ ht).1
    dsimp only [f,u,v]
    rw [show (1-(a:ℂ))-1 = -(a:ℂ) by ring, add_sub_cancel_right, Complex.cpow_natCast]
    simp [integrand,gauss,Complex.ofReal_cpow ht0]
  constructor
  · exact (intervalIntegrable_congr_uIoo (eq.mono Set.uIoo_subset_uIcc_self)).mpr
      (Complex.betaIntegral_convergent hu hv)
  · calc
      (∫ t in (0:ℝ)..1, integrand a 0 N k t) = Complex.betaIntegral u v :=
        intervalIntegral.integral_congr eq
      _ = closedForm a 0 N k := by
        rw [show v = (N:ℂ)+1 by rfl, Complex.betaIntegral_eval_nat_add_one_right hu]
        simp only [closedForm, if_true, Complex.ofReal_div, Complex.ofReal_natCast, poch_prod,
          Complex.ofReal_sub,Complex.ofReal_one,u]

end HyperIntegralZero


namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

/- Absolute convergence, including at the branch point. We use the
   consecutive coefficient ratios without dividing by any numerator,
   so that terminating series need no separate argument. -/
def B (q : ℝ) (n : ℕ) := (ascPochhammer ℝ n).eval q / (n.factorial : ℝ)
def G (a b c : ℝ) (n : ℕ) := ordinaryHypergeometricCoefficient (-a) b c n

lemma tel {f g : ℕ → ℝ} {c : ℝ} (hc : 0 < c)
    (hf : ∀ n, 0 ≤ f n) (hg : ∀ n, 0 ≤ g n)
    (h : ∀ᶠ n in atTop, c * f n ≤ g n - g (n+1)) : Summable f := by
  obtain ⟨N,hN⟩ := eventually_atTop.1 h
  apply (summable_nat_add_iff N).mp
  apply summable_of_sum_range_le (c := g N / c) (fun n => hf _)
  intro n
  rw [le_div_iff₀' hc,Finset.mul_sum]
  refine (Finset.sum_le_sum (g := fun i => g (i+N) - g (i+1+N)) (fun i _ => ?_)).trans ?_
  · simpa only [Nat.add_right_comm i 1 N] using hN (i+N) (Nat.le_add_left _ _)
  · rw [Finset.sum_range_sub' (fun i => g (i+N)),zero_add]
    exact sub_le_self _ (hg _)

lemma beq (q : ℝ) (n : ℕ) : B q n = Ring.choose (q + n - 1) n := by
  rw [← Ring.multichoose_eq,B,div_eq_iff (by positivity : (n.factorial:ℝ) ≠ 0),
    mul_comm,← nsmul_eq_mul,Ring.factorial_nsmul_multichoose_eq_ascPochhammer]
  induction n with
  | zero => simp [Polynomial.smeval_one]
  | succ n h =>
    rw [ascPochhammer_succ_eval,ascPochhammer_succ_right,Polynomial.smeval_mul,
      Polynomial.smeval_add,Polynomial.smeval_X,Polynomial.smeval_natCast,h]
    simp [nsmul_eq_mul]

lemma bin_sum (q : ℝ) {z : ℝ} (hz : 0 ≤ z) (hz1 : z < 1) :
    HasSum (fun n : ℕ => B q n * z^n) ((1-z)^(-q)) := by
  have h : z ∈ Metric.eball (0:ℝ) 1 := by
    rw [← ENNReal.ofReal_one,Metric.eball_ofReal,Metric.mem_ball,Real.dist_eq,sub_zero,
      abs_of_nonneg hz]
    exact hz1
  have hs := (Real.one_div_one_sub_rpow_hasFPowerSeriesOnBall_zero q).hasSum_sub h
  rw [Real.rpow_neg (by linarith : 0 ≤ 1-z),← one_div]
  simpa only [FormalMultilinearSeries.ofScalars_apply_eq,sub_zero,smul_eq_mul,beq] using hs

lemma bnext (q : ℝ) (n : ℕ) : (n+1:ℝ) * B q (n+1) = (q+n) * B q n := by
  unfold B
  rw [ascPochhammer_succ_eval,Nat.factorial_succ]
  push_cast
  field_simp

lemma b_edge {q : ℝ} (hq : q < 1) :
    Summable (fun n : ℕ => |B q n| / (n+1:ℝ)) := by
  refine tel (sub_pos.mpr hq) (fun _ => by positivity)
    (g := fun n => |B q n|) (fun _ => abs_nonneg _) ?_
  filter_upwards [tendsto_natCast_atTop_atTop.eventually (eventually_ge_atTop (-q))] with n hn
  have h := congrArg (fun x : ℝ => |x|) (bnext q n)
  simp only [abs_mul,abs_of_nonneg (show 0 ≤ q+n by linarith),
    abs_of_pos (show (0:ℝ) < n+1 by positivity)] at h
  rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
  linarith only [h]

lemma b_weight {q z : ℝ} (hz : 0 ≤ z) (h : z < 1 ∨ z = 1 ∧ q < 1) :
    Summable (fun n : ℕ => |B q n * z^n| / (n+1:ℝ)) := by
  rcases h with h|⟨rfl,h⟩
  · exact Summable.of_nonneg_of_le (fun _ => by positivity)
      (fun n => div_le_self (abs_nonneg _) (by simp)) (bin_sum q hz h).summable.abs
  · simpa using b_edge h

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

lemma gnext {a b c : ℝ} (hc : 0 < c) (n : ℕ) :
    ((n:ℝ)+1) * (c+n) * G a b c (n+1) = (n-a) * (b+n) * G a b c n := by
  have hcn : c + n ≠ 0 := by positivity
  unfold G ordinaryHypergeometricCoefficient
  rw [Nat.factorial_succ]
  simp only [ascPochhammer_succ_eval,Nat.cast_mul,Nat.cast_add,Nat.cast_one,mul_inv_rev]
  field_simp
  ring

lemma g_sum {a b c z : ℝ} (ha : 0 < a) (hc : 0 < c) (hz : 0 ≤ z)
    (h : z < 1 ∨ z = 1 ∧ b ≤ c) : Summable (fun n : ℕ => G a b c n * z^n) := by
  have hbc : ∀ᶠ n : ℕ in atTop, (b+n)*z ≤ c+n := by
    rcases h with h|⟨rfl,h⟩
    · filter_upwards [tendsto_natCast_atTop_atTop.eventually
        (eventually_ge_atTop ((b*z-c)/(1-z)))] with n hn
      linarith [(div_le_iff₀ (sub_pos.mpr h)).mp hn]
    · exact Eventually.of_forall fun n => by linarith
  let f (n : ℕ) := G a b c n * z^n
  refine summable_norm_iff.mp (tel ha (fun _ => norm_nonneg _)
    (g := fun n => (n:ℝ) * ‖f n‖) (fun n => by positivity) ?_)
  filter_upwards [hbc,tendsto_natCast_atTop_atTop.eventually (eventually_ge_atTop a),
    tendsto_natCast_atTop_atTop.eventually (eventually_ge_atTop (-b))] with n hn hn₁ hn₂
  have e : ((n:ℝ)+1)*(c+n)*f (n+1) = (n-a)*(b+n)*z*f n := by
    unfold f
    rw [pow_succ]
    linear_combination z^n*z*gnext (a := a) (b := b) hc n
  have hca : 0 < c+n := by positivity
  have hnb : 0 ≤ b+n := by linarith
  have hna := sub_nonneg.mpr hn₁
  have he := congrArg (fun x : ℝ => |x|) e
  simp only [abs_mul,abs_of_nonneg hna,abs_of_nonneg hnb,abs_of_nonneg hz,
    abs_of_nonneg hca.le,abs_of_pos (show 0 < (n:ℝ)+1 by positivity)] at he
  change a * ‖f n‖ ≤ n * ‖f n‖ - ((n+1:ℕ):ℝ)*‖f (n+1)‖
  rw [Real.norm_eq_abs,Real.norm_eq_abs,Nat.cast_add,Nat.cast_one]
  apply le_of_mul_le_mul_left _ hca
  have hh := mul_le_mul_of_nonneg_left hn (mul_nonneg hna (abs_nonneg (f n)))
  linarith only [he,hh]

lemma gauss_sum {a b c z : ℝ} (ha : 0 < a) (hc : 0 < c) (hz : 0 ≤ z)
    (h : z < 1 ∨ z = 1 ∧ b ≤ c) :
    HasSum (fun n : ℕ => G a b c n * z^n) (ordinaryHypergeometric (-a) b c z) := by
  rw [ordinaryHypergeometric_eq_tsum]
  simpa only [G,ordinaryHypergeometricCoefficient,smul_eq_mul] using (g_sum ha hc hz h).hasSum

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

lemma int_series {ι : Type} [Countable ι] {F : ι → ℝ → ℝ} {μ : Measure ℝ}
    (hi : ∀ i, Integrable (F i) μ) (hs : Summable fun i => ∫ t, ‖F i t‖ ∂μ) :
    Integrable (fun t => ∑' i, F i t) μ := by
  refine ⟨AEStronglyMeasurable.tsum fun i => (hi i).aestronglyMeasurable,?_⟩
  unfold HasFiniteIntegral
  apply lt_of_le_of_lt (lintegral_mono (g := fun t => ∑' i, ‖F i t‖ₑ)
    (fun _ => enorm_tsum_le_tsum_enorm))
  rw [lintegral_tsum fun i => (hi i).aemeasurable.enorm]
  have h (i : ι) : ∫⁻ t, ‖F i t‖ₑ ∂μ = ENNReal.ofReal (∫ t, ‖F i t‖ ∂μ) :=
    (ofReal_integral_norm_eq_lintegral_enorm (hi i)).symm
  rw [funext h,← ENNReal.ofReal_tsum_of_nonneg (fun i => integral_nonneg fun _ => norm_nonneg _) hs]
  exact ENNReal.ofReal_lt_top

def kernel (a b c q t : ℝ) : ℝ :=
  t^(-a) * ordinaryHypergeometric (-a) b c t * (1-t)^(-q)

def term (a b c q : ℝ) (i : ℕ × ℕ) (t : ℝ) :=
  G a b c i.1 * B q i.2 * t ^ (-a + ((i.1+i.2 : ℕ) : ℝ))

def area (a b c q z : ℝ) (i : ℕ × ℕ) :=
  G a b c i.1 * B q i.2 * (z^(1-a) * z^i.1 * z^i.2 /
    (1-a + (i.1:ℝ) + (i.2:ℝ)))

variable {a b c q z t : ℝ}

lemma kern_series (ha : 0 < a) (hc : 0 < c) (ht : 0 < t) (ht₁ : t < 1) :
    kernel a b c q t = ∑' i, term a b c q i t := by
  have hg := gauss_sum (b := b) ha hc ht.le (Or.inl ht₁)
  have hb := bin_sum q ht.le ht₁
  have hh := (hg.mul hb (summable_mul_of_summable_norm hg.summable.norm
    hb.summable.norm)).mul_left (t ^ (-a))
  rw [kernel,mul_assoc,← hh.tsum_eq]
  apply tsum_congr
  intro i
  rw [term,Real.rpow_add_natCast ht.ne',pow_add]
  ring

lemma term_int (ha : a < 1) (hz : 0 ≤ z) (i : ℕ × ℕ) :
    IntegrableOn (term a b c q i) (Ioo 0 z) ∧
    (∫ t in Ioo 0 z, term a b c q i t) = area a b c q z i ∧
    (∫ t in Ioo 0 z, ‖term a b c q i t‖) = |area a b c q z i| := by
  let e := -a + ((i.1+i.2:ℕ):ℝ)
  let X := G a b c i.1 * B q i.2
  have he : -1 < e := by dsimp [e]; linarith [Nat.cast_nonneg (α := ℝ) (i.1+i.2)]
  have hp : 0 < e+1 := by linarith
  have h : (∫ t in Ioo 0 z, t^e) =
      z^(1-a) * z^i.1 * z^i.2 / (1-a + (i.1:ℝ) + (i.2:ℝ)) := by
    rw [Measure.restrict_congr_set Ioo_ae_eq_Ioc,← intervalIntegral.integral_of_le hz,integral_rpow (Or.inl he),
      Real.zero_rpow hp.ne',sub_zero]
    have eq : e+1 = 1-a+((i.1+i.2:ℕ):ℝ) := by dsimp [e];ring
    rw [eq, Real.rpow_add_of_nonneg hz (sub_nonneg.mpr ha.le) (Nat.cast_nonneg _),
      Real.rpow_natCast,pow_add,Nat.cast_add,add_assoc (1-a) (i.1:ℝ),mul_assoc]
  have hv : 0 ≤ z^(1-a) * z^i.1 * z^i.2 / (1-a + (i.1:ℝ) + (i.2:ℝ)) := by
    have := sub_pos.mpr ha
    positivity
  change IntegrableOn (fun t : ℝ => X * t^e) (Ioo 0 z) volume ∧
    (∫ t in Ioo 0 z, X * t^e) = _ ∧ (∫ t in Ioo 0 z, ‖X * t^e‖) = _
  refine ⟨(intervalIntegrable_iff_integrableOn_Ioo_of_le hz).mp
    ((intervalIntegral.intervalIntegrable_rpow' he).const_mul X),?_,?_⟩
  · rw [integral_const_mul,h]
    rfl
  · have heq : EqOn (fun t : ℝ => ‖X * t^e‖) (fun t => |X| * t^e) (Ioo 0 z) := by
      intro t ht
      simp only [Real.norm_eq_abs,abs_mul,abs_of_nonneg (Real.rpow_nonneg ht.1.le e)]
    rw [setIntegral_congr_fun measurableSet_Ioo heq,integral_const_mul,h,area,abs_mul (G a b c i.1 * B q i.2),abs_of_nonneg hv]

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

variable {a b c q z : ℝ}

lemma area_dom (ha : 0 < a) (ha' : a < 1) (hz : 0 ≤ z) (i : ℕ × ℕ) :
    |area a b c q z i| ≤ z^(1-a)/(1-a) *
       (|G a b c i.1 * z^i.1| * (|B q i.2 * z^i.2| / ((i.2:ℝ)+1))) := by
  have hl := sub_pos.mpr ha'
  have hh : (1-a) * ((i.2:ℝ)+1) ≤ 1-a + (i.1:ℝ) + (i.2:ℝ) := by
    nlinarith [Nat.cast_nonneg (α := ℝ) i.1,Nat.cast_nonneg (α := ℝ) i.2]
  have h' : 0 < 1-a + (i.1:ℝ) + (i.2:ℝ) := by positivity
  simp only [area, abs_mul, abs_div, abs_of_nonneg h'.le,
    abs_of_nonneg (pow_nonneg hz _),abs_of_nonneg (Real.rpow_nonneg hz (1-a))]
  calc
    _ = (|G a b c i.1| * |B q i.2| * (z^(1-a) * z^i.1 * z^i.2)) /
        (1-a + (i.1:ℝ) + (i.2:ℝ)) := by ring
    _ ≤ (|G a b c i.1| * |B q i.2| * (z^(1-a) * z^i.1 * z^i.2)) /
        ((1-a)*((i.2:ℝ)+1)) :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hh
    _ = _ := by field_simp

lemma area_sum (ha : 0 < a) (ha' : a < 1) (hc : 0 < c) (hz : 0 ≤ z)
    (h : z < 1 ∨ z = 1 ∧ b ≤ c ∧ q < 1) :
    Summable (fun i => |area a b c q z i|) := by
  have hg := (g_sum (b := b) ha hc hz (by tauto)).abs
  have hb := b_weight (q := q) hz (by tauto)
  have hh := hg.mul_of_nonneg hb (fun _ => abs_nonneg _)
    (fun n => div_nonneg (abs_nonneg _) (by positivity))
  exact Summable.of_nonneg_of_le (fun _ => abs_nonneg _) (area_dom ha ha' hz)
    (hh.mul_left (z^(1-a)/(1-a)))

lemma area_val (ha' : a < 1) : ∑' i, area a b c q z i = moment a b c q z := by
  have h := sub_pos.mpr ha'
  rw [moment,kampe,← tsum_mul_left]
  apply tsum_congr
  intro i
  dsimp only [area,G,B]
  have hn : 0 < 1-a + (i.1:ℝ) + (i.2:ℝ) := by positivity
  field_simp

/- Evaluation on open intervals. A single endpoint does not affect an
   integral, and no values at poles of a change of variables are required. -/
def Eval {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (f : ℝ → V) (l u : ℝ) (s : V) : Prop :=
  IntegrableOn f (Ioo l u) ∧ (∫ x in Ioo l u, f x) = s

lemma eval_moment (ha : 0 < a) (ha' : a < 1) (hc : 0 < c) (hz : 0 ≤ z)
    (h : z < 1 ∨ z = 1 ∧ b ≤ c ∧ q < 1) :
    Eval (kernel a b c q) 0 z (moment a b c q z) := by
  have hz1 : z ≤ 1 := by rcases h with h|⟨h,_⟩ <;> linarith
  let F := term a b c q
  let μ := volume.restrict (Ioo (0:ℝ) z)
  have hi : ∀ i, Integrable (F i) μ := fun i => (term_int ha' hz i).1
  have hs : Summable fun i => ∫ t, ‖F i t‖ ∂μ :=
    (area_sum ha ha' hc hz h).congr fun i => (term_int ha' hz i).2.2.symm
  have he : EqOn (kernel a b c q) (fun t => ∑' i, F i t) (Ioo 0 z) := fun _ ht =>
    kern_series ha hc ht.1 (ht.2.trans_le hz1)
  refine ⟨(integrableOn_congr_fun he measurableSet_Ioo).mpr (int_series hi hs),?_⟩
  rw [setIntegral_congr_fun measurableSet_Ioo he, ← area_val ha']
  exact (integral_tsum_of_summable_integral_norm hi hs).symm.trans (tsum_congr fun i => (term_int ha' hz i).2.1)

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

namespace Eval
variable {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
variable {l m u : ℝ} {f g : ℝ → V} {v w : V}

lemma eq (h : Eval f l u v) (he : EqOn f g (Ioo l u)) : Eval g l u v := by
  exact ⟨(integrableOn_congr_fun he measurableSet_Ioo).mp h.1,
    (setIntegral_congr_fun measurableSet_Ioo he).symm.trans h.2⟩

lemma iv (h : l ≤ u) : Eval f l u v ↔ IntervalIntegrable f volume l u ∧
    (∫ x in l..u, f x) = v := by
  rw [Eval,intervalIntegrable_iff_integrableOn_Ioo_of_le h,
    intervalIntegral.integral_of_le h,Measure.restrict_congr_set Ioo_ae_eq_Ioc]

lemma join (h₁ : Eval f l m v) (h₂ : Eval f m u w) (hl : l ≤ m) (hu : m ≤ u) :
    Eval f l u (v+w) := by
  obtain ⟨i₁,e₁⟩ := (iv hl).mp h₁
  obtain ⟨i₂,e₂⟩ := (iv hu).mp h₂
  exact (iv (hl.trans hu)).mpr ⟨i₁.trans i₂,by
    rw [← intervalIntegral.integral_add_adjacent_intervals i₁ i₂,e₁,e₂]⟩

lemma tail (h₁ : Eval f l u v) (h₂ : Eval f l m w) (hl : l ≤ m) (hu : m ≤ u) :
    Eval f m u (v-w) := by
  obtain ⟨i₁,e₁⟩ := (iv (hl.trans hu)).mp h₁
  obtain ⟨i₂,e₂⟩ := (iv hl).mp h₂
  have i₃ := i₂.symm.trans i₁
  exact (iv hu).mpr ⟨i₃,by
    rw [← e₁,← intervalIntegral.integral_add_adjacent_intervals i₂ i₃,e₂]; abel⟩

lemma closed : Eval f l u v ↔ IntegrableOn f (Icc l u) ∧
    (∫ x in Icc l u, f x) = v := by
  rw [integrableOn_Icc_iff_integrableOn_Ioo,integral_Icc_eq_integral_Ioo]
  rfl

lemma up {φ φ' : ℝ → ℝ} (h : Eval f (φ l) (φ u) v)
    (hl : l ≤ u) (hc : ContinuousOn φ (Icc l u))
    (hd : ∀ x ∈ Ioo l u, HasDerivAt φ (φ' x) x) (hp : ∀ x ∈ Ioo l u, 0 ≤ φ' x) :
    Eval (fun t => φ' t • f (φ t)) l u v := by
  rw [closed] at h ⊢
  exact ⟨(integrableOn_Icc_deriv_smul_iff_of_deriv_nonneg hc hd hp hl).mpr h.1,
    (integral_Icc_deriv_smul_of_deriv_nonneg hc hd hp hl).trans h.2⟩

lemma down {φ φ' : ℝ → ℝ} (h : Eval f (φ u) (φ l) v)
    (hl : l ≤ u) (hc : ContinuousOn φ (Icc l u))
    (hd : ∀ x ∈ Ioo l u, HasDerivAt φ (φ' x) x) (hn : ∀ x ∈ Ioo l u, φ' x ≤ 0) :
    Eval (fun t => φ' t • f (φ t)) l u (-v) := by
  rw [closed] at h ⊢
  exact ⟨(integrableOn_Icc_deriv_smul_iff_of_deriv_nonpos hc hd hn hl).mpr h.1,
    (integral_Icc_deriv_smul_of_deriv_nonpos hc hd hn hl).trans (congrArg Neg.neg h.2)⟩

lemma cast {f : ℝ → ℝ} {r : ℝ} (h : Eval f l u r) :
    Eval (fun t => (f t : ℂ)) l u (r : ℂ) := by
  refine ⟨Integrable.ofReal h.1,?_⟩
  exact (integral_ofReal (𝕜 := ℂ) (f := f) (μ := volume.restrict (Ioo l u))).trans (congrArg Complex.ofReal h.2)

lemma mul {f : ℝ → ℂ} {r : ℂ} (h : Eval f l u r) (c : ℂ) :
    Eval (fun t => c * f t) l u (c*r) :=
  ⟨Integrable.const_mul h.1 c,by rw [integral_const_mul,h.2]⟩

lemma sum {ι : Type} (S : Finset ι) {F : ι → ℝ → ℂ} {r : ι → ℂ}
    (h : ∀ i ∈ S, Eval (F i) l u (r i)) :
    Eval (fun x => ∑ i ∈ S, F i x) l u (∑ i ∈ S, r i) := by
  refine ⟨integrable_finsetSum S fun i hi => (h i hi).1,?_⟩
  rw [integral_finsetSum S (fun i hi => (h i hi).1)]
  exact Finset.sum_congr rfl fun i hi => (h i hi).2

end Eval

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

/- Decompose the polynomial weight before changing variables. All sign
   choices are visible here. In particular a negative real raised to a
   nonintegral exponent uses the upper value of the principal argument. -/
def L (x t : ℝ) := 1-2*x*t
def U (x t : ℝ) := 4*x*t*(1-x*t)
def R (x t : ℝ) := U x t / (U x t - 1)
def shift (x : ℝ) := if x < 0 then 1-2*x else 2*x-1
def linear (x t : ℝ) := if x < 0 then -L x t else L x t
def jump (a : ℝ) := Complex.exp (-(a:ℂ) * (π:ℂ) * Complex.I)
def phase (a x t : ℝ) : ℂ := if 1-x*t < 0 then jump a else 1
def ga (a : ℝ) (k : ℕ) (z : ℝ) := gauss (-a) ((k:ℝ)-a-1/2) ((k:ℝ)-a) z

def part (a x : ℝ) (k j : ℕ) (t : ℝ) : ℂ :=
  phase a x t * ((4 * |x| * linear x t ^ j * |U x t|^(-a) * ga a k (U x t) : ℝ) : ℂ)
def coeff (x : ℝ) (N j : ℕ) : ℝ := (N.choose j : ℝ) * shift x ^ (N-j)
def scale (a x : ℝ) (N : ℕ) : ℝ :=
  (4 * |x|)^a / (4 * |x| * (2 * |x|)^N)

variable {a x t : ℝ}

lemma one_sub_U (x t : ℝ) : 1-U x t = L x t ^ 2 := by unfold U L; ring

lemma power (a x t : ℝ) :
    ((1-x*t : ℝ) : ℂ)^(-(a:ℂ)) = phase a x t * ((|1-x*t|^(-a) : ℝ) : ℂ) := by
  rw [Complex.ofReal_cpow (abs_nonneg _),Complex.ofReal_neg,phase]
  split_ifs with h
  · rw [Complex.ofReal_cpow_of_nonpos h.le,abs_of_neg h,Complex.ofReal_neg,jump,
      show (π:ℂ)*Complex.I * -(a:ℂ) = -(a:ℂ)*π*Complex.I by ring,mul_comm]
  · rw [abs_of_nonneg (le_of_not_gt h),one_mul]

lemma poly_sum (x t : ℝ) (N : ℕ) :
    ∑ j ∈ Finset.range (N+1), coeff x N j * linear x t ^ j =
      (2 * |x|)^N * (1-t)^N := by
  have h : 2 * |x| * (1-t) = linear x t + shift x := by
    unfold linear L shift
    split_ifs with hx
    · rw [abs_of_neg hx]; ring
    · rw [abs_of_nonneg (le_of_not_gt hx)]; ring
  rw [← mul_pow,h,add_pow]
  exact Finset.sum_congr rfl fun j _ => by unfold coeff; ring

lemma power_U (a x : ℝ) (ht : 0 ≤ t) :
    |U x t|^(-a) = ((4*|x|)^a)⁻¹ * t^(-a) * |1-x*t|^(-a) := by
  simp only [U,abs_mul,abs_of_nonneg ht,abs_of_pos (by norm_num : (0:ℝ)<4)]
  rw [Real.mul_rpow (by positivity) (by positivity),Real.mul_rpow (by positivity) ht,
    Real.rpow_neg (by positivity : 0 ≤ 4*|x|)]

lemma expand (a : ℝ) (hx : x ≠ 0) (N k : ℕ) (ht : 0 ≤ t) :
    (scale a x N : ℂ) *
      ∑ j ∈ Finset.range (N+1), (coeff x N j : ℂ) * part a x k j t =
      integrand a x N k t := by
  let D := 4*|x| * |U x t|^(-a) * ga a k (U x t)
  have h : ∑ j ∈ Finset.range (N+1), (coeff x N j : ℂ) * part a x k j t =
      phase a x t * (D:ℂ) * ((∑ j ∈ Finset.range (N+1),
        coeff x N j * linear x t ^ j : ℝ) : ℂ) := by
    rw [Complex.ofReal_sum,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    unfold part
    dsimp only [D]
    push_cast
    ring
  have h₁ : scale a x N * D * ((2 * |x|)^N * (1-t)^N) =
      t^(-a) * (1-t)^N * ga a k (U x t) * |1-x*t|^(-a) := by
    have hx' := abs_pos.mpr hx
    have h₀ : 0 < (4*|x|)^a := Real.rpow_pos_of_pos (by positivity) _
    dsimp only [D,scale]
    rw [power_U a x ht]
    field_simp
  rw [h,poly_sum,integrand,power]
  calc
    _ = phase a x t * ((scale a x N * D * ((2*|x|)^N*(1-t)^N) : ℝ) : ℂ) := by
      push_cast
      ring
    _ = _ := by
      rw [h₁]
      unfold ga U
      push_cast
      ring

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

def ik (a : ℝ) (k j : ℕ) := kernel a ((k:ℝ)-a-1/2) ((k:ℝ)-a) ((1-(j:ℝ))/2)
def imom (a : ℝ) (k j : ℕ) := moment a ((k:ℝ)-a-1/2) ((k:ℝ)-a) ((1-(j:ℝ))/2)
def okern (a : ℝ) (k j : ℕ) := kernel a (1/2) ((k:ℝ)-a) (((j:ℝ)+3)/2)
def omom (a : ℝ) (k j : ℕ) := moment a (1/2) ((k:ℝ)-a) (((j:ℝ)+3)/2)

variable {a x t z : ℝ} {k : ℕ}

lemma shift_pos (ha' : a < 1) (hk : 0 < k) : 0 < (k:ℝ)-a := by
  have h : (1:ℝ) ≤ k := by exact_mod_cast hk
  linarith

lemma inner_eval (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hz : 0 ≤ z) (hz₁ : z ≤ 1) :
    Eval (ik a k j) 0 z (imom a k j z) := by
  apply eval_moment ha ha' (shift_pos ha' hk) hz
  rcases hz₁.eq_or_lt with h|h
  · exact Or.inr ⟨h,by linarith,by linarith [Nat.cast_nonneg (α := ℝ) j]⟩
  · exact Or.inl h

lemma outer_eval (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hz : 0 ≤ z) (hz₁ : z < 1) :
    Eval (okern a k j) 0 z (omom a k j z) :=
  eval_moment ha ha' (shift_pos ha' hk) hz (Or.inl hz₁)

def DU (x t : ℝ) := 4*x*L x t
def DR (x t : ℝ) := -(4*x*L x t)/(L x t)^4

lemma derivU (x t : ℝ) : HasDerivAt (U x) (DU x t) t := by
  have hd := hasDerivAt_id' t
  apply ((hd.const_mul (4*x)).mul ((hd.const_mul x).const_sub 1)).congr_deriv
  unfold DU L
  ring

lemma derivR {x t : ℝ} (h : U x t ≤ 0) : HasDerivAt (R x) (DR x t) t := by
  have hd := derivU x t
  apply (hd.div (hd.sub_const 1) (by linarith : U x t - 1 ≠ 0)).congr_deriv
  dsimp [DR,DU]
  rw [show U x t - 1 = -(L x t ^ 2) by linarith [one_sub_U x t],neg_sq,
    ← pow_mul, show 2*2 = (4:ℕ) by decide]
  congr 1
  linear_combination 4*x*L x t * one_sub_U x t

lemma U_bound (x t : ℝ) : U x t ≤ 1 := by linarith [one_sub_U x t,sq_nonneg (L x t)]
lemma R_bound {x t : ℝ} (h : U x t ≤ 0) : 0 ≤ R x t ∧ R x t < 1 := by
  unfold R
  refine ⟨div_nonneg_of_nonpos h (by linarith),?_⟩
  exact (div_lt_iff_of_neg (by linarith : U x t-1 < 0)).mpr (by linarith)

lemma iw (j : ℕ) (hl : L x t ≠ 0) :
    (1-U x t)^(-((1-(j:ℝ))/2)) = |L x t|^j / |L x t| := by
  rw [one_sub_U,← sq_abs,← Real.rpow_natCast_mul (abs_nonneg _)]
  rw [show (↑(2:ℕ):ℝ)*(-((1-(j:ℝ))/2)) = (j:ℝ)-1 by push_cast; ring,
    Real.rpow_sub_one (abs_ne_zero.mpr hl),Real.rpow_natCast]

lemma ow (j : ℕ) (h : U x t < 0) :
    (1-R x t)^(-(((j:ℝ)+3)/2)) = |L x t|^j * |L x t|^3 := by
  have h₁ : 1-R x t = (1-U x t)⁻¹ := by
    unfold R
    rw [show U x t - 1 = -(1-U x t) by ring]
    have hd : 1-U x t ≠ 0 := by linarith
    field_simp
    ring
  rw [h₁,Real.inv_rpow (by linarith),Real.rpow_neg (by linarith),inv_inv,
    one_sub_U,← sq_abs,← Real.rpow_natCast_mul (abs_nonneg _)]
  rw [show (↑(2:ℕ):ℝ)*(((j:ℝ)+3)/2) = ((↑(j+3:ℕ)):ℝ) by push_cast;ring,
    Real.rpow_natCast,pow_add]

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

variable {a x t : ℝ}

lemma inner_kernel (a : ℝ) (k j : ℕ) (hu : 0 ≤ U x t) (hl : L x t ≠ 0) :
    ik a k j (U x t) =
      |U x t|^(-a) * ga a k (U x t) * (|L x t|^j / |L x t|) := by
  rw [ik,kernel,iw j hl,abs_of_nonneg hu,ga,gauss,if_neg (not_lt.mpr hu)]

lemma left_pull (a : ℝ) (k j : ℕ) (hx : 0 < x) (ht : 0 < t) (hl : 0 < L x t) :
    ((DU x t • ik a k j (U x t) : ℝ) : ℂ) = part a x k j t := by
  have hp : 0 < 1-x*t := by unfold L at hl;linarith
  have hu : 0 ≤ U x t := by unfold U; exact (mul_pos (by positivity) hp).le
  rw [part,phase,if_neg hp.not_gt,one_mul,inner_kernel a k j hu hl.ne',linear,
    if_neg hx.not_gt,abs_of_pos hl,abs_of_pos hx,smul_eq_mul,DU]
  congr 1
  field_simp

lemma right_pull (a : ℝ) (k j : ℕ) (hx : 0 < x) (ht : 0 < t)
    (hl : L x t < 0) (hp : 0 < 1-x*t) :
    (-((-1:ℝ)^j) : ℝ) * (DU x t • ik a k j (U x t)) =
      4 * |x| * linear x t ^ j * |U x t|^(-a) * ga a k (U x t) := by
  have hu : 0 ≤ U x t := by unfold U; exact (mul_pos (by positivity) hp).le
  have h₁ : (-1:ℝ)^j * |L x t|^j = L x t^j := by
    rw [← mul_pow,abs_of_neg hl,neg_one_mul,neg_neg]
  rw [inner_kernel a k j hu hl.ne,linear,if_neg hx.not_gt,abs_of_pos hx,
    smul_eq_mul,DU,← h₁,abs_of_neg hl]
  have hn := hl.ne
  field_simp

lemma outer_kernel (a : ℝ) (k j : ℕ) (hu : U x t < 0) :
    okern a k j (R x t) =
      |U x t|^(-a) * ga a k (U x t) * (|L x t|^j * |L x t|^3) := by
  have hr : R x t = |U x t| / (1-U x t) := by
    rw [R,abs_of_neg hu,show U x t-1 = -(1-U x t) by ring,div_neg,neg_div]
  rw [okern,kernel,ow j hu,ga,gauss,if_pos hu,neg_neg,
    show (k:ℝ)-a-((k:ℝ)-a-1/2) = 1/2 by ring]
  have eq : (R x t)^(-a) = |U x t|^(-a) * (1-U x t)^a := by
    rw [hr,Real.div_rpow (abs_nonneg _) (by linarith),
      Real.rpow_neg (by linarith : 0 ≤ 1-U x t),div_inv_eq_mul]
  rw [eq,R]
  ring

lemma outer_pull (a : ℝ) (k j : ℕ) (hu : U x t < 0)
    (he : - (x*L x t) = |x| * |L x t|) (hl : L x t ≠ 0)
    (hs : linear x t = -|L x t|) :
    (-1:ℝ)^j * (DR x t • okern a k j (R x t)) =
      4 * |x| * linear x t ^ j * |U x t|^(-a) * ga a k (U x t) := by
  have h₄ : L x t ^ 4 = |L x t|^4 := (Even.pow_abs (by decide : Even 4) _).symm
  have h₀ := abs_pos.mpr hl
  rw [outer_kernel a k j hu,DR,show -(4*x*L x t) = 4 * (-(x*L x t)) by ring,
    he,h₄,hs,neg_eq_neg_one_mul |L x t|,mul_pow,smul_eq_mul]
  field_simp

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

/- The two monotonicity intervals of the quadratic argument. -/
variable {a x l u : ℝ} {k : ℕ}

@[simp] lemma U_zero (x : ℝ) : U x 0 = 0 := by simp [U]
@[simp] lemma R_zero (x : ℝ) : R x 0 = 0 := by simp [R]
lemma U_half (h : 2*x*l = 1) : U x l = 1 := by
  have e : L x l = 0 := by rw [L,h,sub_self]
  have h' := one_sub_U x l
  rw [e,zero_pow (by decide : 2 ≠ 0)] at h'
  linarith
lemma U_full (h : x*u = 1) : U x u = 0 := by rw [U,h,sub_self,mul_zero]

lemma left_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hx : 0 < x) (hu : 0 ≤ u) (he : 2*x*u ≤ 1) :
    Eval (part a x k j) 0 u (imom a k j (U x u) : ℂ) := by
  have hn : 0 ≤ U x u := mul_nonneg (by positivity : 0 ≤ 4*x*u) (by linarith)
  have h : Eval (ik a k j) (U x 0) (U x u) (imom a k j (U x u)) := by
    rw [U_zero]
    exact inner_eval ha ha' hk j hn (U_bound _ _)
  have hl (t : ℝ) (ht : t ∈ Ioo 0 u) : 0 < L x t := by
    unfold L
    linarith [mul_lt_mul_of_pos_left ht.2 (show 0 < 2*x by positivity)]
  have h' := Eval.up (φ := U x) (φ' := DU x) h hu (by unfold U; fun_prop)
    (fun t _ => derivU x t) (fun t ht => mul_nonneg (by positivity) (hl t ht).le)
  exact h'.cast.eq (fun t ht => left_pull a k j hx ht.1 (hl t ht))

lemma right_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k) (j : ℕ) (hx : 0 < x)
    (hl : 2*x*l = 1) (hlu : l ≤ u) (hu : x*u ≤ 1) :
    Eval (part a x k j) l u
      (((-1:ℝ)^j * (imom a k j 1 - imom a k j (U x u)) : ℝ) : ℂ) := by
  have hl₀ : 0 < l := pos_of_mul_pos_right (by linarith : 0 < 2*x*l) (by positivity)
  have hu₀ : 0 < u := hl₀.trans_le hlu
  have hn : 0 ≤ U x u := mul_nonneg (by positivity : 0 ≤ 4*x*u) (sub_nonneg.mpr hu)
  have h : Eval (ik a k j) (U x u) (U x l) (imom a k j 1 - imom a k j (U x u)) := by
    rw [U_half hl]
    exact (inner_eval ha ha' hk j zero_le_one le_rfl).tail
      (inner_eval ha ha' hk j hn (U_bound _ _)) hn (U_bound _ _)
  have hl' (t : ℝ) (ht : t ∈ Ioo l u) : L x t < 0 := by
    unfold L
    linarith [mul_lt_mul_of_pos_left ht.1 (show 0 < 2*x by positivity)]
  have h' := Eval.down (φ := U x) (φ' := DU x) h hlu (by unfold U; fun_prop)
    (fun t _ => derivU x t) (fun t ht => mul_nonpos_of_nonneg_of_nonpos (by positivity) (hl' t ht).le)
  have hm := h'.cast.mul ((-((-1:ℝ)^j):ℝ) : ℂ)
  rw [Complex.ofReal_neg,Complex.ofReal_neg,neg_mul_neg,← Complex.ofReal_mul] at hm
  refine hm.eq ?_
  intro t ht
  have hp : 0 < 1-x*t := sub_pos.mpr ((mul_lt_mul_of_pos_left ht.2 hx).trans_le hu)
  change (-↑((-1:ℝ)^j) : ℂ) * ↑(DU x t • ik a k j (U x t)) = part a x k j t
  rw [part,phase,if_neg hp.not_gt,one_mul,← Complex.ofReal_neg,← Complex.ofReal_mul,
    right_pull a k j hx (hl₀.trans ht.1) (hl' t ht) hp]

lemma imom_zero (a : ℝ) (ha' : a < 1) (k j : ℕ) : imom a k j 0 = 0 := by
  rw [imom,moment,Real.zero_rpow (sub_pos.mpr ha').ne',zero_div,zero_mul]

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

/- Outside the interval 0 < xt < 1, the Pfaff argument R increases from
   zero on both outer branches. The branch beyond xt=1 also acquires
   the principal complex phase. -/
variable {a x l u : ℝ} {k : ℕ}

lemma outer_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k) (j : ℕ)
    (v : ℂ) (hlu : l ≤ u) (hl : U x l = 0)
    (hu : ∀ t ∈ Icc l u, U x t ≤ 0)
    (ht : ∀ t ∈ Ioo l u, U x t < 0 ∧ L x t ≠ 0 ∧
      -(x * L x t) = |x| * |L x t| ∧ linear x t = -|L x t| ∧ phase a x t = v) :
    Eval (part a x k j) l u (v * (((-1:ℝ)^j * omom a k j (R x u) : ℝ) : ℂ)) := by
  have hn := R_bound (hu u (right_mem_Icc.mpr hlu))
  have h : Eval (okern a k j) (R x l) (R x u) (omom a k j (R x u)) := by
    rw [show R x l = 0 by rw [R,hl,zero_div]]
    exact outer_eval ha ha' hk j hn.1 hn.2
  have hcont : ContinuousOn (R x) (Icc l u) := by
    have h₀ : Continuous (U x) := by unfold U; fun_prop
    exact h₀.continuousOn.div (h₀.sub continuous_const).continuousOn
      (fun t h => by dsimp; linarith [hu t h])
  have hp (t : ℝ) (h : t ∈ Ioo l u) : 0 ≤ DR x t := by
    rw [DR,show -(4*x*L x t) = 4 * (-(x*L x t)) by ring,(ht t h).2.2.1]
    positivity
  have hh := Eval.up (φ := R x) (φ' := DR x) h hlu hcont
    (fun t h => derivR (ht t h).1.le) hp
  rw [Complex.ofReal_mul]
  refine ((hh.cast.mul (((-1:ℝ)^j : ℝ) : ℂ)).mul v).eq ?_
  intro t h
  obtain ⟨h₁,h₂,h₃,h₄,h₅⟩ := ht t h
  change v * ((((-1:ℝ)^j : ℝ) : ℂ) * ↑(DR x t • okern a k j (R x t))) = part a x k j t
  rw [part,h₅,← Complex.ofReal_mul,outer_pull a k j h₁ h₃ h₂ h₄]

lemma neg_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hx : x < 0) :
    Eval (part a x k j) 0 1 (((-1:ℝ)^j * omom a k j (R x 1) : ℝ) : ℂ) := by
  have h₁ (t : ℝ) (ht : 0 ≤ t) : 0 < 1-x*t := by
    linarith [mul_nonpos_of_nonpos_of_nonneg hx.le ht]
  have h₂ (t : ℝ) (ht : 0 ≤ t) : 0 < L x t := by
    unfold L
    linarith [mul_nonpos_of_nonpos_of_nonneg hx.le ht]
  rw [← one_mul (((-1:ℝ)^j * omom a k j (R x 1) : ℝ) : ℂ)]
  apply outer_int ha ha' hk j 1 zero_le_one (U_zero x)
  · intro t ht
    exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos (by norm_num) hx.le) ht.1) (h₁ t ht.1).le
  · intro t ht
    have hl := h₂ t ht.1.le
    refine ⟨mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos
      (mul_neg_of_pos_of_neg (by norm_num) hx) ht.1) (h₁ t ht.1.le),hl.ne',?_,?_,?_⟩
    · rw [abs_of_neg hx,abs_of_pos hl,neg_mul]
    · rw [linear,if_pos hx,abs_of_pos hl]
    · rw [phase,if_neg (h₁ t ht.1.le).not_gt]

lemma beyond_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hx : 0 < x) (hl : x*l = 1) (hlu : l ≤ 1) :
    Eval (part a x k j) l 1
      (jump a * (((-1:ℝ)^j * omom a k j (R x 1) : ℝ) : ℂ)) := by
  have hl₀ := pos_of_mul_pos_right (by linarith : 0 < x*l) hx.le
  apply outer_int ha ha' hk j (jump a) hlu (U_full hl)
  · intro t ht
    have hn : 1-x*t ≤ 0 := by linarith [mul_le_mul_of_nonneg_left ht.1 hx.le]
    have ht₀ := hl₀.trans_le ht.1
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity : 0 ≤ 4*x*t) hn
  · intro t ht
    have hn : 1-x*t < 0 := by linarith [mul_lt_mul_of_pos_left ht.1 hx]
    have hlt : L x t < 0 := by unfold L;linarith
    have ht₀ := hl₀.trans ht.1
    refine ⟨mul_neg_of_pos_of_neg (by positivity : 0 < 4*x*t) hn,hlt.ne,?_,?_,?_⟩
    · rw [abs_of_pos hx,abs_of_neg hlt,mul_neg]
    · rw [linear,if_neg hx.not_gt,abs_of_neg hlt,neg_neg]
    · rw [phase,if_pos hn]

end
end FIntegral

namespace FIntegral
open OMA.S_mo_152180
open MeasureTheory Set Filter Topology Real
open scoped BigOperators ENNReal
noncomputable section

variable {a x u : ℝ} {k : ℕ}

lemma middle_int (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hx : 0 < x) (h₀ : 1 ≤ 2*x*u) (h₁ : x*u ≤ 1) :
    Eval (part a x k j) 0 u
      ((((1+(-1:ℝ)^j)*imom a k j 1 - (-1:ℝ)^j*imom a k j (U x u)) : ℝ) : ℂ) := by
  let l := 1/(2*x)
  have hl : 2*x*l = 1 := mul_div_cancel₀ _ (by positivity)
  have hle : l ≤ u := (div_le_iff₀' (by positivity : 0 < 2*x)).mpr h₀
  have hp : 0 ≤ l := by dsimp [l]; positivity
  have e := (left_int ha ha' hk j hx hp hl.le).join
    (right_int ha ha' hk j hx hl hle h₁) hp hle
  rw [U_half hl,← Complex.ofReal_add,show imom a k j 1 + (-1:ℝ)^j *
    (imom a k j 1-imom a k j (U x u)) =
    (1+(-1:ℝ)^j)*imom a k j 1 - (-1:ℝ)^j*imom a k j (U x u) by ring] at e
  exact e

lemma part_integral (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (j : ℕ) (hx : x ≠ 0) :
    Eval (part a x k j) 0 1 (branchMoment a x k j) := by
  have hu : U x 1 = 4*x*(1-x) := by simp [U]
  unfold branchMoment
  dsimp only
  rw [← hu]
  rcases hx.lt_or_gt with h|h
  · rw [if_pos h]
    exact neg_int ha ha' hk j h
  rw [if_neg h.not_gt]
  by_cases h₂ : 2*x ≤ 1
  · rw [if_pos h₂]
    exact left_int ha ha' hk j h zero_le_one (by simpa using h₂)
  rw [if_neg h₂]
  by_cases h₁ : x ≤ 1
  · rw [if_pos h₁]
    exact middle_int ha ha' hk j h (by linarith) (by simpa using h₁)
  rw [if_neg h₁]
  let l := 1/x
  have hl : x*l = 1 := mul_div_cancel₀ _ h.ne'
  have hl₀ : 0 ≤ l := by dsimp [l]; positivity
  have hle : l ≤ 1 := (div_le_iff₀ h).mpr (by linarith)
  have e := middle_int ha ha' hk j h (u := l) (by linarith) hl.le
  rw [U_full hl,imom_zero a ha',mul_zero,sub_zero] at e
  exact e.join (beyond_int ha ha' hk j h hl hle) hl₀ hle

theorem integral_general (ha : 0 < a) (ha' : a < 1) (hk : 0 < k)
    (N : ℕ) (hx : x ≠ 0) :
    IntervalIntegrable (integrand a x N k) volume 0 1 ∧
      (∫ t in (0:ℝ)..1, integrand a x N k t) = closedForm a x N k := by
  let F := fun (j : ℕ) (t : ℝ) => (coeff x N j : ℂ) * part a x k j t
  let V := fun j => (coeff x N j : ℂ) * branchMoment a x k j
  have h := (Eval.sum (F := F) (r := V) (Finset.range (N+1))
    (fun j _ => (part_integral ha ha' hk j hx).mul _)).mul (scale a x N : ℂ)
  rw [closedForm,if_neg hx]
  exact (Eval.iv zero_le_one).mp (h.eq fun _ ht => expand a hx N k ht.1.le)

end
end FIntegral

theorem OMA.solution : type_of% @OMA.S_mo_152180.main := by
  intro a x N k ha ha' _ hk
  by_cases hx : x = 0
  · subst x
    exact HyperIntegralZero.integral_at_zero ha' N k
  exact FIntegral.integral_general ha ha' hk N hx

