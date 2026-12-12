import OMAStatements.S_mo_350221

/-!
# Roughness one at every interior point

The absolute remainder, the displacement in the integrand and the puncture
at the centre follow the interpretation in @deepqntm's proposed statement
in PR 185612 (its definitions are used unchanged). The problem is by
James Baxter. This proof is for the differentiable question.

At each scale we build finitely many waves. Each new wave is inserted
where all previous peaks were low. Either one peak forces near-saturation
on both sides at a first crossing, or the negative offsets accumulate
enough to force it. Costs are summable in the uniform derivative norm.
We revisit a countable list of possible exceptional points by diagonalization.

Source: https://mathoverflow.net/questions/350221
Credit: @jaykobdetar
-/

open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

def sec (f : ℝ → ℝ) (p h : ℝ) := (f (p + h) - f p) / h
def err (f : ℝ → ℝ) (p h : ℝ) := rem f p h / h

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

@[simp] lemma err_zero (f : ℝ → ℝ) (p : ℝ) : err f p 0 = 0 := by simp [err]

lemma err_eq (f : ℝ → ℝ) (p : ℝ) (hh : h ≠ 0) :
    err f p h = sec f p h - deriv f p := by
  simp [err, rem, sec, sub_div, hh]

lemma err_cont (hf : Differentiable ℝ f) (p : ℝ) : Continuous (err f p) := by
  rw [continuous_iff_continuousAt]
  intro h
  by_cases hh : h = 0
  · subst h
    rw [← continuousWithinAt_compl_self, ContinuousWithinAt, err_zero]
    have hT := (hf p).hasDerivAt.tendsto_slope_zero.sub
      (tendsto_const_nhds (x := deriv f p))
    rw [sub_self] at hT
    refine hT.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with u hu
    have hn : u ≠ 0 := hu
    rw [err_eq f p hn]
    simp [sec, div_eq_mul_inv, mul_comm]
  · unfold err rem
    exact (((hf.continuous.continuousAt.comp
      (continuousAt_const.add continuousAt_id)).sub continuousAt_const).sub
      (continuousAt_const.mul continuousAt_id)).div continuousAt_id hh

lemma err_add (hf : Differentiable ℝ f) (hg : Differentiable ℝ g) (p h : ℝ) :
    err (f + g) p h = err f p h + err g p h := by
  unfold err rem
  rw [deriv_add (hf p) (hg p)]
  simp only [Pi.add_apply]
  ring

/-- A level reached by radius t, with near-saturation on both sides at
every radius comparable to any crossing up to that witness. -/
def Hit (a t b : ℝ) (X : ℝ → ℝ) : Prop :=
  ∃ e : ℝ, 0 < e ∧ e < b ∧ ∃ h : ℝ, h ≠ 0 ∧ |h| ≤ t ∧ e ≤ |X h| ∧
    ∀ u : ℝ, u ≠ 0 → |u| ≤ |h| → e ≤ |X u| →
      ∀ v : ℝ, a * |u| ≤ |v| → |v| ≤ |u| → (1 - a) * e ≤ |X v|

def Robust (a t b c : ℝ) (X : ℝ → ℝ) : Prop :=
  ∀ Y : ℝ → ℝ, (∀ u : ℝ, u ≠ 0 → |u| ≤ t → |Y u - X u| ≤ c) → Hit a t b Y

lemma Robust.widen {X Y : ℝ → ℝ} {t' b' c' d : ℝ}
    (H : Robust a t b c X) (ht : t ≤ t') (hb : b ≤ b') (hc : c' + d ≤ c)
    (hd : ∀ u : ℝ, u ≠ 0 → |u| ≤ t → |Y u - X u| ≤ d) : Robust a t' b' c' Y := by
  intro Z hZ
  obtain ⟨e, he, he', h, hn, hr, hs, hw⟩ := H Z fun u hu hr =>
    (abs_sub_le (Z u) (Y u) (X u)).trans
      ((add_le_add (hZ u hu (hr.trans ht)) (hd u hu hr)).trans hc)
  exact ⟨e, he, he'.trans_le hb, h, hn, hr.trans ht, hs, hw⟩

lemma window_info (hf : Differentiable ℝ f) (hp : 0 < min p (1-p)) (he : 0 < e) :
    0 < window f p e ∧ (∀ h : ℝ, |h| ≤ window f p e → |err f p h| ≤ e) ∧
    (∀ h : ℝ, e ≤ |err f p h| → window f p e ≤ |h|) ∧
    (window f p e < min p (1-p) → ∃ h : ℝ, |h| = window f p e ∧ e ≤ |err f p h|) := by
  let A := {d : ℝ | 0 < d ∧ d < min p (1-p) ∧
    ∀ h : ℝ, |h| < d → |err f p h| < e}
  have hA : window f p e = sSup A := by
    unfold window
    congr 1
    ext d
    simp only [A, mem_ofPred_eq]
    refine and_congr_right fun _ => and_congr_right fun _ => ⟨?_, ?_⟩
    · intro H h hh
      by_cases hz : h = 0
      · simpa [hz] using he
      have := H (p+h)
      simp only [add_sub_cancel_left] at this
      rw [err, abs_div, div_lt_iff₀ (abs_pos.mpr hz)]
      exact this (abs_pos.mpr hz) hh
    · intro H x h1 h2
      have := H (x-p) h2
      rwa [err, abs_div, div_lt_iff₀ h1] at this
  rw [hA]
  let D := {y : ℝ | 0 ≤ y ∧ (min p (1-p) ≤ y ∨ e ≤ |err f p y| ∨ e ≤ |err f p (-y)|)}
  have hD : IsClosed D := by
    have hC := (err_cont hf p).abs
    exact isClosed_Ici.inter (isClosed_Ici.union ((isClosed_le continuous_const hC).union
      (isClosed_le continuous_const (hC.comp continuous_neg))))
  have hN : D.Nonempty := ⟨_, hp.le, Or.inl le_rfl⟩
  have hB : BddBelow D := ⟨0, fun _ hy => hy.1⟩
  have hL : IsLeast D (sInf D) :=
    ⟨hD.csInf_mem hN hB, fun _ hy => csInf_le hB hy⟩
  have hpos : 0 < sInf D := by
    refine hL.1.1.lt_of_ne fun h => ?_
    have h0 := hL.1.2
    simp [← h, hp.not_ge, he.not_ge] at h0
  have cap : sInf D ≤ min p (1-p) := hL.2 ⟨hp.le, .inl le_rfl⟩
  have first (u : ℝ) (hu : e ≤ |err f p u|) : sInf D ≤ |u| := by
    refine hL.2 ⟨abs_nonneg _, .inr ?_⟩
    rcases le_total 0 u with hl | hl
    · exact .inl (by rwa [abs_of_nonneg hl])
    · exact .inr (by rwa [abs_of_nonpos hl, neg_neg])
  have ok (u : ℝ) (hu : |u| < sInf D) : |err f p u| < e :=
    lt_of_not_ge fun hn => hu.not_ge (first u hn)
  have eq : sSup A = sInf D := by
    have mem (d : ℝ) (hd : 0 < d) (hd' : d < sInf D) : d ∈ A :=
      ⟨hd, hd'.trans_le cap, fun h hh => ok h (hh.trans hd')⟩
    have bound : ∀ d ∈ A, d ≤ sInf D := by
      intro d hd
      rcases hL.1.2 with h | h | h
      · exact hd.2.1.le.trans h
      · exact le_of_not_gt fun hc =>
          (hd.2.2 _ (by rwa [abs_of_pos hpos])).not_ge h
      · exact le_of_not_gt fun hc =>
          (hd.2.2 _ (by rwa [abs_neg, abs_of_pos hpos])).not_ge h
    refine le_antisymm (csSup_le ⟨_, mem _ (half_pos hpos) (half_lt_self hpos)⟩ bound) ?_
    by_contra! hcon
    obtain ⟨d, h1, h2⟩ := exists_between (max_lt hpos hcon)
    exact (max_lt_iff.mp h1).2.not_ge
      (le_csSup ⟨_, bound⟩ (mem d (max_lt_iff.mp h1).1 h2))
  rw [eq]
  refine ⟨hpos, ?_, first, fun hl => ?_⟩
  · have hcl : IsClosed {x : ℝ | |err f p x| ≤ e} :=
      isClosed_le (err_cont hf p).abs continuous_const
    have hs : Ioo (-(sInf D)) (sInf D) ⊆ {x : ℝ | |err f p x| ≤ e} :=
      fun x hx => (ok x (abs_lt.mpr hx)).le
    have := closure_minimal hs hcl
    rw [closure_Ioo (by linarith : -(sInf D) ≠ sInf D)] at this
    exact fun x hx => this (abs_le.mp hx)
  · rcases hL.1.2 with h | h | h
    · exact False.elim (hl.not_ge h)
    · exact ⟨_, abs_of_pos hpos, h⟩
    · exact ⟨_, (abs_neg _).trans (abs_of_pos hpos), h⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

lemma span_vol (p : ℝ) (ht : 0 ≤ t) :
    volume.real (Icc (p-t) (p+t)) = 2*t := by
  rw [Real.volume_real_Icc, max_eq_left (by linarith)]
  ring

lemma ratio_bounds (hf : Differentiable ℝ f) (hp : 0 < min p (1-p)) (he : 0 < e) :
    0 ≤ ratio f p e ∧ ratio f p e ≤ 1 := by
  obtain ⟨ht, h1, _⟩ := window_info hf hp he
  set t := window f p e
  let F (y : ℝ) := |err f p (y-p)|
  have hC : Continuous F := ((err_cont hf p).comp (continuous_id.sub continuous_const)).abs
  change 0 ≤ 1 / (2 * e * t) * (∫ y in Icc (p-t) (p+t), F y) ∧
    1 / (2 * e * t) * (∫ y in Icc (p-t) (p+t), F y) ≤ 1
  have hpos : 0 ≤ ∫ y in Icc (p-t) (p+t), F y :=
    integral_nonneg (fun _ => abs_nonneg _)
  refine ⟨by positivity, ?_⟩
  have hbd : (∫ y in Icc (p-t) (p+t), F y) ≤
      ∫ _ in Icc (p-t) (p+t), e := by
    apply setIntegral_mono_on hC.continuousOn.integrableOn_Icc
      (integrableOn_const measure_Icc_lt_top.ne) measurableSet_Icc
    intro y hy
    exact h1 _ (abs_le.mpr ⟨by linarith [hy.1], by linarith [hy.2]⟩)
  rw [setIntegral_const, span_vol p ht.le, smul_eq_mul] at hbd
  rw [one_div, inv_mul_le_iff₀ (by positivity : 0 < 2*e*t)]
  linarith

lemma high_ratio (hf : Differentiable ℝ f) (hp : 0 < min p (1-p))
    (ha : 0 < a) (ha' : a < 1) (ht : t < min p (1-p)) (H : Hit a t b (err f p)) :
    ∃ e : ℝ, 0 < e ∧ e < b ∧ (1 - a)^2 ≤ ratio f p e := by
  obtain ⟨e, he, hb, h, _, hht, hbig, hqual⟩ := H
  obtain ⟨hw, _, hbd, hget⟩ := window_info hf hp he
  set w := window f p e
  have hwh := hbd h hbig
  obtain ⟨u, hu, hub⟩ := hget ((hwh.trans hht).trans_lt ht)
  have hne : u ≠ 0 := abs_pos.mp (hu.symm ▸ hw)
  have hsmall := hqual u hne (hu.le.trans hwh) hub
  rw [hu] at hsmall
  let S := Icc (p-w) (p+w)
  let T := Icc (p-a*w) (p+a*w)
  let F (y : ℝ) := |err f p (y-p)|
  have hC : Continuous F := ((err_cont hf p).comp (continuous_id.sub continuous_const)).abs
  have hi : IntegrableOn F S volume := hC.continuousOn.integrableOn_Icc
  have hsub : T ⊆ S := Icc_subset_Icc (by nlinarith) (by nlinarith)
  have hS : MeasurableSet S := measurableSet_Icc
  have hT : MeasurableSet T := measurableSet_Icc
  have hb1 : (∫ _ in S \ T, (1-a)*e) ≤ ∫ y in S \ T, F y := by
    refine setIntegral_mono_on (integrableOn_const ?_) (hi.mono_set sdiff_subset)
      (hS.diff hT) ?_
    · exact (measure_mono (sdiff_subset : S \ T ⊆ S)).trans_lt
        (measure_Icc_lt_top) |>.ne
    · intro y hy
      apply hsmall
      · by_contra! hd
        obtain ⟨hl, hr⟩ := abs_lt.mp hd
        exact hy.2 ⟨by linarith, by linarith⟩
      · exact abs_le.mpr ⟨by linarith [hy.1.1], by linarith [hy.1.2]⟩
  have hb2 : (∫ y in S \ T, F y) ≤ (∫ y in S, F y) :=
    setIntegral_mono_set hi (.of_forall (fun _ => abs_nonneg _))
      (.of_forall fun _ hy => hy.1)
  rw [setIntegral_const, measureReal_sdiff hsub hT (measure_Icc_lt_top.ne),
      span_vol p hw.le, span_vol p (mul_pos ha hw).le, smul_eq_mul] at hb1
  refine ⟨e, he, hb, ?_⟩
  change (1-a)^2 ≤ 1 / (2 * e * w) * ∫ y in S, F y
  rw [one_div, le_inv_mul_iff₀ (by positivity : 0 < 2*e*w)]
  linarith only [hb1.trans hb2]

lemma full_of_hit (hf : Differentiable ℝ f) (hp : p ∈ Ioo (0:ℝ) 1)
    (H : ∀ d : ℝ, 0 < d → ∃ a : ℝ, 0 < a ∧ a < d ∧ Hit a a a (err f p)) :
    roughness f p = 1 := by
  have hpos : 0 < min p (1-p) := lt_min hp.1 (sub_pos.mpr hp.2)
  have hr : ∀ᶠ e in 𝓝[>] (0:ℝ), 0 ≤ ratio f p e ∧ ratio f p e ≤ 1 := by
    filter_upwards [self_mem_nhdsWithin] with e he using ratio_bounds hf hpos he
  unfold roughness
  refine le_antisymm
    (limsup_le_of_le (isCoboundedUnder_le_of_eventually_le _ (hr.mono fun _ hx => hx.1))
      (hr.mono fun _ hx => hx.2))
    (le_limsup_of_le (isBoundedUnder_of_eventually_le (hr.mono fun _ hx => hx.2)) ?_)
  intro b hb
  by_contra! hlt
  obtain ⟨d, hd, hev⟩ := Metric.mem_nhdsWithin_iff.mp hb
  obtain ⟨a, ha, hbound, hhit⟩ := H (min d (min (min p (1-p)) (min 1 ((1-b)/2))))
    (by have : 0 < (1-b)/2 := by linarith
        positivity)
  simp only [lt_min_iff] at hbound
  obtain ⟨e, he, he', he''⟩ := high_ratio hf hpos ha hbound.2.2.1 (lt_min_iff.mpr hbound.2.1) hhit
  have hup : ratio f p e ≤ b := hev (show e ∈ Metric.ball (0:ℝ) d ∩ Ioi 0 from
    ⟨by simpa [Metric.mem_ball, Real.dist_eq, abs_of_pos he] using he'.trans hbound.1, he⟩)
  nlinarith [hbound.2.2.2]

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

lemma sec_mvt (hf : Differentiable ℝ f) (p : ℝ) (hh : h ≠ 0) :
    ∃ x : ℝ, min p (p+h) ≤ x ∧ x ≤ max p (p+h) ∧ sec f p h = deriv f x := by
  rcases lt_or_gt_of_ne hh with hl | hl
  · obtain ⟨x, hx, hx'⟩ := exists_deriv_eq_slope f (show p+h < p by linarith)
      hf.continuous.continuousOn hf.differentiableOn
    refine ⟨x, (min_le_right _ _).trans hx.1.le, hx.2.le.trans (le_max_left _ _), ?_⟩
    rw [hx', sec, show p - (p+h) = -h by ring]
    ring
  · obtain ⟨x, hx, hx'⟩ := exists_deriv_eq_slope f (show p < p+h by linarith)
      hf.continuous.continuousOn hf.differentiableOn
    exact ⟨x, (min_le_left _ _).trans hx.1.le, hx.2.le.trans (le_max_right _ _),
      by rw [hx', sec, add_sub_cancel_left]⟩

lemma sec_bound (hf : Differentiable ℝ f) (hh : h ≠ 0)
    (hF : ∀ x, |deriv f x| ≤ b) (p : ℝ) : |sec f p h| ≤ b := by
  obtain ⟨x, _, _, hx⟩ := sec_mvt hf p hh
  exact hx.symm ▸ hF x

/-- A power of the unit tent. A very small exponent will make the sides
rise slowly when distance from the endpoint is measured logarithmically. -/
def tent (x : ℝ) := max 0 (min x (2-x))
def peak (a x : ℝ) := tent x ^ a
def prim (a x : ℝ) := ∫ u in (0:ℝ)..x, peak a u

lemma tent_nn (x : ℝ) : 0 ≤ tent x := le_max_left _ _
lemma tent_le (x : ℝ) : tent x ≤ 1 := by
  rw [tent, max_le_iff]
  refine ⟨by norm_num, min_le_iff.mpr ?_⟩
  rcases le_total x 1 with h|h
  · exact .inl h
  · exact .inr (by linarith)

lemma tent_left (hp : 0 ≤ p) (hp' : p ≤ 1) : tent p = p := by
  rw [tent, min_eq_left (by linarith : p ≤ 2-p), max_eq_right hp]

lemma peak_symm (a x : ℝ) : peak a (2-x) = peak a x := by
  simp only [peak, tent, sub_sub_cancel, min_comm]

lemma peak_nn (a x : ℝ) : 0 ≤ peak a x := Real.rpow_nonneg (tent_nn _) _

lemma peak_le (ha : 0 < a) (x : ℝ) : peak a x ≤ 1 := by
  simpa [peak] using Real.rpow_le_rpow (tent_nn x) (tent_le x) ha.le

lemma peak_eq_zero (ha : 0 < a) (hx : p ≤ 0 ∨ 2 ≤ p) : peak a p = 0 := by
  have ht : tent p = 0 :=
    max_eq_left (min_le_iff.mpr (hx.imp id fun h => sub_nonpos.mpr h))
  rw [peak, ht, Real.zero_rpow ha.ne']

lemma peak_cont (ha : 0 < a) : Continuous (peak a) := by
  have ht : Continuous tent := by unfold tent; fun_prop
  exact ht.rpow_const (fun x => Or.inr ha.le)

lemma prim_has (ha : 0 < a) (x : ℝ) : HasDerivAt (prim a) (peak a x) x :=
  intervalIntegral.integral_hasDerivAt_right ((peak_cont ha).intervalIntegrable _ _)
    (peak_cont ha).aestronglyMeasurable.stronglyMeasurableAtFilter (peak_cont ha).continuousAt

lemma prim_diff (ha : 0 < a) : Differentiable ℝ (prim a) :=
  fun x => (prim_has ha x).differentiableAt

lemma prim_sub (ha : 0 < a) (p q : ℝ) :
    prim a q - prim a p = ∫ x in p..q, peak a x := by
  unfold prim
  rw [sub_eq_iff_eq_add', intervalIntegral.integral_add_adjacent_intervals
    ((peak_cont ha).intervalIntegrable _ _) ((peak_cont ha).intervalIntegrable _ _)]

lemma prim_mono (ha : 0 < a) : Monotone (prim a) := by
  intro p q h
  rw [← sub_nonneg, prim_sub ha]
  exact intervalIntegral.integral_nonneg h fun x _ => peak_nn a x

lemma prim_lo (ha : 0 < a) (hp : p ≤ 0) : prim a p = 0 := by
  rw [prim, intervalIntegral.integral_symm]
  have : ∫ x in p..0, peak a x = ∫ _ in p..(0:ℝ), (0:ℝ) :=
    intervalIntegral.integral_congr fun x hx =>
      peak_eq_zero ha (.inl (by rw [uIcc_of_le hp] at hx; exact hx.2))
  simp [this]

lemma prim_hi (ha : 0 < a) (hp : 2 ≤ p) : prim a p = prim a 2 := by
  rw [← sub_eq_zero, prim_sub ha]
  have : ∫ x in (2:ℝ)..p, peak a x = ∫ _ in (2:ℝ)..p, (0:ℝ) :=
    intervalIntegral.integral_congr fun x hx =>
      peak_eq_zero ha (.inr (by rw [uIcc_of_le hp] at hx; exact hx.1))
  simp [this]

lemma peak_sec (ha : 0 < a) (p : ℝ) (hh : h ≠ 0) :
    ∃ y : ℝ, min p (p+h) ≤ y ∧ y ≤ max p (p+h) ∧ sec (prim a) p h = peak a y := by
  obtain ⟨y, h1, h2, h3⟩ := sec_mvt (prim_diff ha) p hh
  exact ⟨y, h1, h2, h3.trans (prim_has ha y).deriv⟩

lemma prim_cap (ha : 0 < a) : prim a 2 ≤ 2 := by
  rw [prim]
  have hh := intervalIntegral.integral_mono_on (μ := volume) (show (0:ℝ) ≤ 2 by norm_num)
    ((peak_cont ha).intervalIntegrable _ _) (continuous_const.intervalIntegrable _ _)
    (fun x _ => peak_le ha x)
  simpa using hh

lemma prim_bounds (ha : 0 < a) (p : ℝ) :
    0 ≤ prim a p ∧ prim a p ≤ prim a 2 := by
  constructor
  · rcases le_total p 0 with hl|hl
    · exact (prim_lo ha hl).ge
    · exact (prim_lo ha le_rfl).ge.trans (prim_mono ha hl)
  · rcases le_total p 2 with hl|hl
    · exact prim_mono ha hl
    · exact (prim_hi ha hl).le

lemma sec_int (ha : 0 < a) (p : ℝ) (hh : h ≠ 0) :
    sec (prim a) p h = ∫ x in (0:ℝ)..1, peak a (h*x+p) := by
  rw [intervalIntegral.integral_comp_mul_add _ hh, mul_zero, zero_add, mul_one, add_comm h,
      sec, prim_sub ha, smul_eq_mul, div_eq_inv_mul]

lemma sec_reflect (ha : 0 < a) (p : ℝ) (hh : h ≠ 0) :
    sec (prim a) (2-p) (-h) = sec (prim a) p h := by
  rw [sec_int ha _ (neg_ne_zero.mpr hh), sec_int ha _ hh]
  exact intervalIntegral.integral_congr fun x _ => by
    rw [show -h*x+(2-p) = 2 - (h*x+p) by ring, peak_symm]

lemma sec_compress (ha : 0 < a) (hp : 0 ≤ p) (hp' : p ≤ 1)
    (hh : h ≠ 0) (ht : 0 < t) (ht' : t ≤ 1) :
    t ^ a * sec (prim a) p h ≤ sec (prim a) p (t*h) := by
  rw [sec_int ha _ hh, sec_int ha _ (mul_ne_zero ht.ne' hh), ← intervalIntegral.integral_const_mul]
  have hc := peak_cont ha
  apply intervalIntegral.integral_mono_on zero_le_one (by apply Continuous.intervalIntegrable; fun_prop)
    (by apply Continuous.intervalIntegrable; fun_prop)
  intro x _
  have h1 : t * tent (h*x+p) ≤ tent (t*h*x+p) := by
    have h2 := mul_nonneg (sub_nonneg.mpr ht') hp
    have h3 := mul_nonneg (sub_nonneg.mpr ht') (show 0 ≤ 2-p by linarith)
    rw [tent, mul_max_of_nonneg _ _ ht.le, mul_zero, mul_min_of_nonneg _ _ ht.le,
        tent, max_le_iff]
    refine ⟨le_max_left _ _, le_max_of_le_right (le_min ?_ ?_)⟩
    · apply min_le_of_left_le
      linarith
    · apply min_le_of_right_le
      linarith
  unfold peak
  rw [← Real.mul_rpow ht.le (tent_nn _)]
  exact Real.rpow_le_rpow (mul_nonneg ht.le (tent_nn _)) h1 ha.le

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

variable {s u v H : ℝ}

lemma prim_floor (ha : 0 < a) (ha1 : a ≤ 1) : 1/4 ≤ prim a 1 := by
  have hx : (1/2:ℝ) ≤ 1 := by norm_num
  have hh := intervalIntegral.integral_mono_on (μ := volume) hx
    (continuous_const.intervalIntegrable _ _) ((peak_cont ha).intervalIntegrable _ _)
    (fun x hx => show 1/2 ≤ peak a x by
      rw [peak, tent_left (by linarith [hx.1]) hx.2]
      exact hx.1.trans (Real.self_le_rpow_of_le_one (by linarith [hx.1]) hx.2 ha1))
  rw [← prim_sub ha, intervalIntegral.integral_const, smul_eq_mul] at hh
  linarith [(prim_bounds ha (1/2)).1]

lemma peak_base (ha : 0 < a) (hp : 0 < p) (hp' : p ≤ 1) (hs : peak a p = s)
    {x : ℝ} (hx : x ≤ p) : peak a x ≤ s := by
  rw [← hs, peak, peak, tent_left hp.le hp']
  exact Real.rpow_le_rpow (tent_nn x) (max_le hp.le (min_le_of_left_le hx)) ha.le

lemma prim_small (ha : 0 < a) (hp : 0 < p) (hp' : p ≤ 1) (hs : peak a p = s) :
    prim a p ≤ p*s := by
  obtain ⟨y, _, hy, hy'⟩ := peak_sec ha 0 hp.ne'
  rw [zero_add, max_eq_right hp.le] at hy
  have h := hy'.trans_le (peak_base ha hp hp' hs hy)
  rwa [sec, zero_add, prim_lo ha le_rfl, sub_zero, div_le_iff₀ hp, mul_comm s] at h

lemma sec_left (ha : 0 < a) (hp : 0 < p) (hp' : p ≤ 1)
    (hs : peak a p = s) (hu : u < 0) :
    sec (prim a) p u * |u| ≤ p*s := by
  rw [sec, abs_of_neg hu, mul_neg, div_mul_cancel₀ _ hu.ne]
  linarith [(prim_bounds ha (p+u)).1, prim_small ha hp hp' hs]

lemma sec_total (ha : 0 < a) (p : ℝ) (hu : u ≠ 0) :
    sec (prim a) p u * |u| ≤ 2 := by
  obtain ⟨h1,h2⟩ := prim_bounds ha p
  obtain ⟨h3,h4⟩ := prim_bounds ha (p+u)
  rcases lt_or_gt_of_ne hu with hl|hl
  · rw [sec, abs_of_neg hl, mul_neg, div_mul_cancel₀ _ hu]
    linarith [prim_cap ha]
  · rw [sec, abs_of_pos hl, div_mul_cancel₀ _ hu]
    linarith [prim_cap ha]

lemma sec_short (ha : 0 < a) (ha1 : a ≤ 1) (hp : 0 < p) (hp' : p ≤ 1)
    (hs : peak a p = s) (hu : u ≠ 0) (hH : 1 ≤ H) (huH : |u| ≤ H) :
    p*s/(4*H) ≤ sec (prim a) p u := by
  have hs0 : 0 ≤ s := hs ▸ peak_nn a p
  let d := min 1 (p/(2*|u|))
  have hd : 0 ≤ d := le_min zero_le_one (by positivity)
  have hd' : d ≤ 1 := min_le_left _ _
  have hl : p/(2*H) ≤ d := le_min (by rw [div_le_iff₀ (by linarith)]; linarith)
    (div_le_div_of_nonneg_left hp.le (by positivity) (by linarith))
  have hpeak (x : ℝ) (hx : x ∈ Icc (0:ℝ) d) : s/2 ≤ peak a (u*x+p) := by
    have hu' : 0 < |u| := abs_pos.mpr hu
    have hux : |u*x| ≤ p/2 := by
      rw [abs_mul, abs_of_nonneg hx.1]
      have hh := (le_div_iff₀ (show 0 < 2*|u| by positivity)).mp
        (hx.2.trans (min_le_right _ _))
      linarith
    have ht : (1/2:ℝ)*p ≤ tent (u*x+p) := by
      apply le_max_of_le_right
      exact le_min (by linarith [(abs_le.mp hux).1]) (by linarith [(abs_le.mp hux).2])
    have hr := Real.rpow_le_rpow (by positivity) ht ha.le
    rw [Real.mul_rpow (by norm_num) hp.le] at hr
    have hs' : p^a = s := by rwa [peak, tent_left hp.le hp'] at hs
    rw [hs', ← peak] at hr
    linarith [mul_le_mul_of_nonneg_right
      (Real.self_le_rpow_of_le_one (show (0:ℝ) ≤ 1/2 by norm_num) (by norm_num) ha1) hs0]
  have hc : Continuous (fun x => peak a (u*x+p)) :=
    (peak_cont ha).comp (by fun_prop)
  have hi := intervalIntegral.integral_mono_on (μ := volume) hd
    (continuous_const.intervalIntegrable _ _) (hc.intervalIntegrable _ _) hpeak
  rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hi
  rw [sec_int ha p hu]
  apply le_trans _ (hi.trans (intervalIntegral.integral_mono_interval le_rfl hd hd'
    (.of_forall (fun _ => peak_nn _ _)) (hc.intervalIntegrable _ _)))
  convert mul_le_mul_of_nonneg_right hl (show 0 ≤ s/2 by linarith) using 1
  ring

lemma wide_right (ha : 0 < a) (hp : 0 < p) (hp' : p ≤ 1)
    (hs : peak a p = s) (hs0 : 0 < s) (hu : u ≠ 0)
    (hc : 0 < c) (hc' : (1 + c)^a < (3:ℝ)/2)
    (hbig : 3/2*s ≤ sec (prim a) p u) : c*p < u := by
  obtain ⟨x,h1,h2,h3⟩ := peak_sec ha p hu
  by_contra! h
  have hh : tent x ≤ (1+c)*p := by
    refine max_le (by positivity) (min_le_of_left_le (h2.trans (max_le ?_ ?_)))
    · nlinarith
    · linarith
  have hr := Real.rpow_le_rpow (tent_nn x) hh ha.le
  rw [Real.mul_rpow (by positivity) hp.le, ← peak, ← h3] at hr
  rw [peak, tent_left hp.le hp'] at hs
  rw [hs] at hr
  linarith [mul_lt_mul_of_pos_right hc' hs0]

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- Scale parameters for one peak. H controls the zero padding, c the
minimum distance, relative to the endpoint, for an upward crossing. -/
structure Shape (b a H c : ℝ) : Prop where
  pos : 0 < b
  small : b < 1/100
  exp_pos : 0 < a
  exp_le : a ≤ 1
  tall : 1 ≤ H
  pad : 100 ≤ b * b * H
  pad' : 1 ≤ b * H
  wide : 0 < c
  side : 1 ≤ b * b * c
  slow : 1-b ≤ b^a
  slow' : (1+c)^a < (3:ℝ)/2

variable {s u v H w : ℝ}

lemma Shape.near (P : Shape b a H c) (hp : 0 < p) (hp' : p ≤ 1) (hs : peak a p = s)
    (hs0 : 0 < s) (hu : u ≠ 0) (hbig : (2-b)*s ≤ sec (prim a) p u)
    (hv : 10*b*|u| ≤ |v|) (hv' : |v| ≤ |u|) :
    sec (prim a) p v ≤ b*s ∨ (2-3*b)*s ≤ sec (prim a) p v := by
  have hb := P.pos
  have hb' := P.small
  have ha := P.exp_pos
  have hsep := wide_right ha hp hp' hs hs0 hu P.wide P.slow'
    ((show 3/2*s ≤ (2-b)*s by nlinarith).trans hbig)
  have hu' : 0 < u := (mul_pos P.wide hp).trans hsep
  rw [abs_of_pos hu'] at hv hv'
  have hv0 : 0 < |v| := (by positivity : 0 < 10*b*u).trans_le hv
  rcases lt_or_gt_of_ne (abs_pos.mp hv0) with hl|hl
  · left
    have hpc := mul_le_mul_of_nonneg_right P.side hp.le
    have hpc' := mul_le_mul_of_nonneg_left hsep.le (mul_self_nonneg b)
    have hpc'' := mul_le_mul_of_nonneg_left hv hb.le
    have hvp : p ≤ b * |v| := by nlinarith only [hp, hpc,hpc',hpc'']
    apply le_of_mul_le_mul_right _ hv0
    linarith only [sec_left ha hp hp' hs hl, mul_le_mul_of_nonneg_right hvp hs0.le]
  · right
    rw [abs_of_pos hl] at hv hv'
    have hr : b ≤ v/u := (le_div_iff₀ hu').mpr (by nlinarith)
    have hc := sec_compress ha hp.le hp' hu (hb.trans_le hr)
      ((div_le_one hu').mpr hv')
    rw [div_mul_cancel₀ _ hu] at hc
    have hw := P.slow.trans (Real.rpow_le_rpow hb.le hr ha.le)
    have hh := mul_le_mul hw hbig (by nlinarith) (Real.rpow_nonneg (by positivity) _)
    apply le_trans _ (hh.trans hc)
    nlinarith [mul_nonneg (sq_nonneg b) hs0.le]

lemma Shape.far (P : Shape b a H c) (hlarge : 1/16 ≤ s)
    (hv : 10*b*|u| ≤ |v|) (hl : H < |u|) (p : ℝ) :
    sec (prim a) p v ≤ b*s := by
  have hb := P.pos
  have h0 : 0 < H := lt_of_lt_of_le zero_lt_one P.tall
  have hv0 : 0 < |v| := (mul_pos (by positivity) (h0.trans hl)).trans_le hv
  have h1 : b*H ≤ |v| := by nlinarith
  have h2 := mul_le_mul_of_nonneg_left h1 hb.le
  have h3 : 100 ≤ b*|v| := by linarith [P.pad]
  apply le_of_mul_le_mul_right _ hv0
  linarith only [sec_total P.exp_pos p (abs_pos.mp hv0), h3,
    mul_le_mul_of_nonneg_right hlarge (mul_nonneg hb.le hv0.le)]

lemma Shape.trigger (P : Shape b a H c) (hp : 0 < p) (hp' : p ≤ 1)
    (hs : peak a p = s) (hs0 : 0 < s) (hw : w = p*s/(32*H))
    {X : ℝ → ℝ} (hX : ∀ u : ℝ, u ≠ 0 → |u| ≤ 32*H →
      |X u - (sec (prim a) p u - s)| ≤ w) :
    ∃ h : ℝ, h ≠ 0 ∧ |h| ≤ 32*H ∧ s-4*w ≤ |X h| ∧ (1/16 ≤ s ∨ |h| ≤ H) := by
  have ha := P.exp_pos
  have hH := P.tall
  have h0 : 0 < H := by linarith
  have hw0 : 0 < w := hw.symm ▸ (by positivity : 0 < p*s/(32*H))
  rcases le_total (1/16) s with hl|hl
  · have hn : -(32*H) < 0 := by linarith
    have hb : |-(32*H)| ≤ 32*H := by rw [abs_of_neg hn]; linarith
    refine ⟨_, hn.ne, hb, ?_, .inl hl⟩
    have hh := sec_left ha hp hp' hs hn
    rw [abs_of_neg hn, neg_neg] at hh
    have hu : sec (prim a) p (-(32*H)) ≤ w := by
      rw [hw, le_div_iff₀ (by positivity)]
      exact hh
    linarith [(abs_le.mp (hX _ hn.ne hb)).2, neg_le_abs (X (-(32*H)))]
  · have hb : |(1:ℝ)| ≤ 32*H := by rw [abs_one]; linarith
    refine ⟨1, one_ne_zero, hb, ?_, .inr (by rwa [abs_one])⟩
    have hu := prim_mono ha (show 1 ≤ p+1 by linarith)
    have hps := prim_small ha hp hp' hs
    have hps' := mul_le_mul_of_nonneg_right hp' hs0.le
    have hx := (abs_le.mp (hX 1 one_ne_zero hb)).1
    rw [sec, div_one] at hx
    linarith [prim_floor ha P.exp_le, le_abs_self (X 1)]

lemma Shape.ramp (P : Shape b a H c) (hp : 0 < p) (hp' : p ≤ 1)
    (hs : peak a p = s) (hs0 : 0 < s) :
    Robust (10*b) (32*H) 2 (p*s/(32*H)) (fun u => sec (prim a) p u - s) := by
  have ha := P.exp_pos
  have hb := P.pos
  have hb' := P.small
  have h0 : 0 < H := lt_of_lt_of_le zero_lt_one P.tall
  have hs1 := hs.symm.trans_le (peak_le ha p)
  set w := p*s/(32*H) with hw
  have hw0 : 0 < w := by unfold w; positivity
  have hw1 : 32*w ≤ b*s := by
    rw [hw, ← mul_div_assoc, div_le_iff₀ (by positivity)]
    linarith only [mul_le_mul_of_nonneg_right P.pad' hs0.le,
      mul_le_mul_of_nonneg_right hp' hs0.le]
  intro X hX
  obtain ⟨h, hn, hr, hh, hside⟩ := P.trigger hp hp' hs hs0 hw hX
  refine ⟨s-4*w, by nlinarith, by linarith, h, hn, hr, hh, ?_⟩
  intro u hu hu' hu'' v hv hv'
  have hcen := abs_le.mp (hX u hu (hu'.trans hr))
  have hv0 : 0 < |v| := (mul_pos (by positivity) (abs_pos.mpr hu)).trans_le hv
  have hh' := abs_le.mp (hX v (abs_pos.mp hv0) (hv'.trans (hu'.trans hr)))
  have hsides : sec (prim a) p v ≤ b*s ∨ (2-3*b)*s ≤ sec (prim a) p v := by
    rcases lt_or_ge H |u| with hgt|hl
    · exact .inl (P.far (hside.resolve_right (by linarith)) hv hgt p)
    · have hsh := sec_short ha P.exp_le hp hp' hs hu P.tall hl
      rw [show p*s/(4*H) = 8*w by rw [hw]; ring] at hsh
      exact P.near hp hp' hs hs0 hu (by rcases le_abs.mp hu'' with h|h <;> linarith) hv hv'
  rcases hsides with hl|hl
  · nlinarith [neg_le_abs (X v)]
  · nlinarith [le_abs_self (X v)]

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

lemma shape_exists (hb : 0 < b) (hb' : b < 1/100) :
    ∃ a H c : ℝ, Shape b a H c := by
  let c := 1/(b*b)
  have hc : 0 < c := by unfold c; positivity
  have hsl : ∀ᶠ a : ℝ in 𝓝[>] (0:ℝ), 1-b < b ^ a := by
    have hc' : Continuous (fun a : ℝ => b ^ a) := by fun_prop (disch := positivity)
    exact (hc'.continuousWithinAt.tendsto.eventually
      (lt_mem_nhds (by simp [hb] : 1-b < b ^ (0:ℝ))))
  have hsr : ∀ᶠ a : ℝ in 𝓝[>] (0:ℝ), (1+c) ^ a < 3/2 := by
    have hc' : Continuous (fun a : ℝ => (1+c) ^ a) := by fun_prop (disch := positivity)
    exact hc'.continuousWithinAt.tendsto.eventually
      (gt_mem_nhds (by norm_num : (1+c) ^ (0:ℝ) < 3/2))
  have hsm : ∀ᶠ a : ℝ in 𝓝[>] (0:ℝ), a < 1 :=
    eventually_nhdsWithin_of_eventually_nhds (gt_mem_nhds zero_lt_one)
  obtain ⟨a, hl, hr, hle, ha⟩ := (hsl.and (hsr.and (hsm.and self_mem_nhdsWithin))).exists
  have hcc : b*b*c = 1 := by unfold c; field_simp
  have h0 : b*b ≤ b := by nlinarith
  have h1 : 1 ≤ b*c := hcc.symm.trans_le (mul_le_mul_of_nonneg_right h0 hc.le)
  have h2 : 1 ≤ c := by nlinarith
  exact ⟨a, 100*c, c, hb, hb', ha, hle.le, by linarith, by linarith, by linarith, hc,
    hcc.ge, hl.le, hr⟩

/-- Transfer across a change in width (either orientation) and height. -/
lemma Robust.rescale {X Y : ℝ → ℝ} {k d t' b' c' : ℝ}
    (H : Robust a t b c X) (hr : r ≠ 0) (hk : 0 < k)
    (ht : |r| * t ≤ t') (hb : k*b ≤ b') (hc : c' + d ≤ k*c)
    (hd : ∀ u : ℝ, u ≠ 0 → |u| ≤ t → |Y (r*u) - k*X u| ≤ d) :
    Robust a t' b' c' Y := by
  intro Z hZ
  let T (u : ℝ) := Z (r*u) / k
  have hr0 := abs_pos.mpr hr
  have sc (u : ℝ) : |T u| = |Z (r*u)| / k := by
    rw [show T u = _ from rfl, abs_div, abs_of_pos hk]
  have near (u : ℝ) (hu : u ≠ 0) (hu' : |u| ≤ t) : |T u - X u| ≤ c := by
    have hz := hZ (r*u) (mul_ne_zero hr hu)
      ((abs_mul r u).trans_le ((mul_le_mul_of_nonneg_left hu' hr0.le).trans ht))
    have h : |Z (r*u) - k*X u| ≤ k*c :=
      (abs_sub_le _ (Y (r*u)) _).trans ((add_le_add hz (hd u hu hu')).trans hc)
    unfold T
    rw [div_sub' (hk.ne'), abs_div, abs_of_pos hk, div_le_iff₀ hk, mul_comm c]
    simpa only [mul_comm k] using h
  obtain ⟨e, he, he', h, hn, h1, h2, hw⟩ := H T near
  rw [sc, le_div_iff₀ hk, mul_comm] at h2
  refine ⟨k*e, mul_pos hk he, (mul_lt_mul_of_pos_left he' hk).trans_le hb, r*h,
    mul_ne_zero hr hn, (abs_mul _ _).trans_le ((mul_le_mul_of_nonneg_left h1 hr0.le).trans ht),
    h2, ?_⟩
  intro u hu hu' hub v hv hv'
  obtain ⟨u, rfl⟩ : ∃ x, u = r*x := ⟨u/r, (mul_div_cancel₀ _ hr).symm⟩
  obtain ⟨v, rfl⟩ : ∃ x, v = r*x := ⟨v/r, (mul_div_cancel₀ _ hr).symm⟩
  rw [abs_mul, abs_mul, mul_le_mul_iff_right₀ hr0] at hu' hv'
  rw [abs_mul, abs_mul, mul_left_comm a, mul_le_mul_iff_right₀ hr0] at hv
  have hh : e ≤ |T u| := by rw [sc, le_div_iff₀ hk, mul_comm]; exact hub
  have hw' := hw u (right_ne_zero_of_mul hu) hu' hh v hv hv'
  rw [sc, le_div_iff₀ hk] at hw'
  linarith only [hw']

lemma Shape.all_peaks {H s : ℝ} (P : Shape b a H c)
    (hp : 0 < p) (hp' : p < 2) (hs : peak a p = s) (hs0 : 0 < s) :
    Robust (10*b) (32*H) 2 (tent p * s / (32*H)) (err (prim a) p) := by
  rcases le_total p 1 with hl|hl
  · rw [tent_left hp.le hl]
    exact (P.ramp hp hl hs hs0).widen le_rfl le_rfl (d := 0) (by linarith)
      fun u hu _ => by rw [err_eq _ _ hu, (prim_has P.exp_pos _).deriv, hs]; simp
  · have hsymm : tent p = 2-p := by rw [tent, min_eq_right (by linarith : 2-p ≤ p),
      max_eq_right (by linarith)]
    rw [hsymm]
    refine (P.ramp (by linarith : 0 < 2-p) (by linarith) ((peak_symm _ _).trans hs)
      hs0).rescale (r := -1) (k := 1) (d := 0) (by norm_num) zero_lt_one
        (by simp) (by norm_num) (by simp) ?_
    intro u hu _
    have href := sec_reflect P.exp_pos (2-p) hu
    rw [sub_sub_cancel] at href
    rw [err_eq _ _ (mul_ne_zero (by norm_num) hu), neg_one_mul,
      (prim_has P.exp_pos p).deriv, href, hs]
    simp

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- A unit cell with matching affine collars. Its derivative either
supplies a negative increment or forces a good crossing inside the cell. -/
structure Cell (b μ c : ℝ) (F : ℝ → ℝ) : Prop where
  pos : 0 < μ
  upper : μ ≤ 1
  margin : 0 < c
  diff : Differentiable ℝ F
  smooth : Continuous (deriv F)
  bound : ∀ p, |deriv F p| ≤ 1
  left : ∀ p ≤ 1/10, F p = -μ*p
  right : ∀ p ≥ 9/10, F p = -μ*(p-1)
  levels : {p | deriv F p = -μ/2}.Countable
  strong : ∀ p, -μ/2 ≤ deriv F p →
    p ∈ Icc (1/3:ℝ) (2/3) ∧ Robust (10*b) (1/3) 2 c (err F p)

lemma peak_unique (ha : 0 < a) {x y : ℝ} (hxy : peak a x = peak a y)
    (hp : 0 < peak a y) : x = y ∨ x = 2-y := by
  have ht : tent x = tent y := by
    rcases lt_trichotomy (tent x) (tent y) with hl|hl|hl
    · exact False.elim ((Real.rpow_lt_rpow (tent_nn x) hl ha).ne hxy)
    · exact hl
    · exact False.elim ((Real.rpow_lt_rpow (tent_nn y) hl ha).ne hxy.symm)
  have hq : 0 < tent y := by
    by_contra! hq
    rw [peak, hq.antisymm (tent_nn _), Real.zero_rpow ha.ne'] at hp
    exact lt_irrefl _ hp
  unfold tent at ht hq
  grind

lemma cell_exists (hb : 0 < b) (hb' : b < 1/100) :
    ∃ μ c F, Cell b μ c F := by
  obtain ⟨a,H,C,P⟩ := shape_exists hb hb'
  have ha := P.exp_pos
  have hH := P.tall
  have hH0 : 0 < H := by linarith
  let L := 100*H
  have hL : 100 ≤ L := by unfold L; linarith
  have hL0 : 0 < L := by linarith
  let μ := prim a 2 / L
  have hμ : 0 < μ := div_pos (by
    linarith [prim_floor ha P.exp_le, prim_mono ha (show (1:ℝ) ≤ 2 by norm_num)]) hL0
  have hμ' : μ ≤ 1 := (div_le_one hL0).mpr ((prim_cap ha).trans (by linarith))
  let z (x : ℝ) := L*x - L/2 + 1
  let F (x : ℝ) := prim a (z x)/L - μ*x
  have hd (x : ℝ) : HasDerivAt F (peak a (z x) - μ) x := by
    have hz : HasDerivAt z L x := by
      simpa [z] using ((((hasDerivAt_id' x).const_mul L).sub_const (L/2)).add_const 1)
    simpa [Function.comp_def, Pi.sub_def, hL0.ne', F] using
      (((prim_has ha (z x)).comp x hz).div_const L).sub ((hasDerivAt_id' x).const_mul μ)
  have hF : deriv F = fun x => peak a (z x) - μ := funext fun x => (hd x).deriv
  have hsmall : ∀ᶠ x in 𝓝 (0:ℝ), peak a x < μ/2 :=
    (peak_cont ha).continuousAt.tendsto.eventually
      (gt_mem_nhds (by rw [peak_eq_zero ha (Or.inl le_rfl)]; exact half_pos hμ))
  obtain ⟨δ,hδ,hδ'⟩ := Metric.mem_nhds_iff.mp hsmall
  refine ⟨μ, δ*(μ/2)/(32*H), F, hμ, hμ', by positivity,
    fun x => (hd x).differentiableAt, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hF]
    have hc : Continuous z := by unfold z; fun_prop
    exact ((peak_cont ha).comp hc).sub continuous_const
  · intro p
    rw [hF]
    exact abs_le.mpr ⟨by linarith [peak_nn a (z p)], by linarith [peak_le ha (z p)]⟩
  · intro p hp
    have hz : z p ≤ 0 := by unfold z; nlinarith
    unfold F
    rw [prim_lo ha hz]; ring
  · intro p hp
    have hz : 2 ≤ z p := by unfold z; nlinarith
    unfold F μ
    rw [prim_hi ha hz]; ring
  · rw [hF]
    by_cases hx : ∃ x, peak a (z x) - μ = -μ/2
    · obtain ⟨x,hx⟩ := hx
      apply (show ({x,1-x} : Set ℝ).Countable from (countable_singleton _).insert _).mono
      intro y hy
      change peak a (z y) - μ = -μ/2 at hy
      have hor := peak_unique ha (show peak a (z y) = peak a (z x) by linarith)
        (show 0 < peak a (z x) by linarith)
      unfold z at hor
      rcases hor with h|h
      · exact .inl (mul_left_cancel₀ hL0.ne' (by linarith))
      · exact .inr (mul_left_cancel₀ hL0.ne' (by linarith))
    · exact countable_empty.mono fun x h => (hx ⟨x,h⟩).elim
  · intro x hx
    rw [hF] at hx
    have hs : μ/2 ≤ peak a (z x) := by linarith
    have hs0 : 0 < peak a (z x) := by linarith
    have hz : 0 < z x ∧ z x < 2 := by
      by_contra! hn
      exact hs0.ne' (peak_eq_zero ha (or_iff_not_imp_left.mpr fun h => hn (not_le.mp h)))
    have ht : δ ≤ tent (z x) := by
      by_contra! ht
      have he : peak a (tent (z x)) < μ/2 :=
        hδ' (by simpa [Metric.mem_ball, Real.dist_eq, abs_of_nonneg (tent_nn _)] using ht)
      rw [peak, tent_left (tent_nn _) (tent_le _)] at he
      exact he.not_ge hs
    constructor
    · unfold z at hz
      exact ⟨by apply le_of_mul_le_mul_left _ hL0; linarith,
        by apply le_of_mul_le_mul_left _ hL0; linarith⟩
    refine (P.all_peaks hz.1 hz.2 rfl hs0).rescale (r := 1/L) (k := 1) (d := 0)
      (by positivity) zero_lt_one ?_ (by norm_num) ?_ ?_
    · rw [abs_of_pos (by positivity : 0 < 1/L), div_mul_eq_mul_div, div_le_iff₀ hL0]
      unfold L; linarith
    · rw [add_zero, one_mul]
      exact div_le_div_of_nonneg_right
        (mul_le_mul ht hs (half_pos hμ).le (tent_nn _)) (by positivity)
    · intro u hu _
      rw [err_eq F x (mul_ne_zero (by positivity) hu), hF, err_eq _ _ hu,
        (prim_has ha _).deriv, one_mul]
      have he : z (x + 1/L*u) = z x + u := by unfold z; field_simp; ring
      unfold sec F
      rw [he]
      apply le_of_eq
      rw [abs_eq_zero]
      field_simp
      ring

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- Local length scales, including zero outside the region being refined. -/
structure Gauge (U : Set ℝ) (q : ℝ → ℝ) : Prop where
  nn : ∀ x, 0 ≤ q x
  cap : ∀ x, q x ≤ 1
  pos : ∀ x ∈ U, 0 < q x
  zero : ∀ x ∉ U, q x = 0
  near : ∀ x y, q x ≤ q y + |x-y|

variable {U V : Set ℝ} {q R : ℝ → ℝ} {ε : ℝ}

lemma Gauge.cut (G : Gauge U q) (G' : Gauge V R) (hUV : U ⊆ V) :
    Gauge U (fun x => min (q x) (R x)) := by
  refine ⟨fun x => le_min (G.nn _) (G'.nn _), fun x => min_le_of_left_le (G.cap _),
    fun x hx => lt_min (G.pos _ hx) (G'.pos _ (hUV hx)), ?_, ?_⟩
  · intro x hx
    rw [G.zero x hx, min_eq_left (G'.nn x)]
  · intro x y
    rw [← min_add_add_right]
    exact le_min (min_le_of_left_le (G.near _ _)) (min_le_of_right_le (G'.near _ _))

/-- Use a Lipschitz choice of radii so that a large cell cannot
intrude on a small scale needed at a nearby point. -/
lemma gauges (hf : Differentiable ℝ f) (hU : IsOpen U)
    (hc : ContinuousOn (deriv f) U) (he : 0 < ε) (hb : 0 < b) (hb1 : b ≤ 1) :
    ∃ q, Gauge U q ∧ (∀ x, q x ≤ b) ∧
      ∀ x ∈ U, ∀ u : ℝ, u ≠ 0 → b * |u| ≤ q x → |err f x u| ≤ ε := by
  let A (x : ℝ) : Set ℝ := {d | 0 ≤ d ∧ d ≤ 1 ∧
    ∀ y : ℝ, |x-y| < d → y ∈ U ∧
      ∀ u : ℝ, u ≠ 0 → |x-y| + |u| < d → |err f y u| ≤ ε}
  let T (x : ℝ) := sSup (A x)
  have z (x : ℝ) : 0 ∈ A x := ⟨le_rfl, zero_le_one, fun y h => (abs_nonneg _).not_gt h |>.elim⟩
  have bdd (x : ℝ) : BddAbove (A x) := ⟨1, fun _ h => h.2.1⟩
  have nn (x : ℝ) : 0 ≤ T x := le_csSup (bdd _) (z _)
  have cap (x : ℝ) : T x ≤ 1 := csSup_le ⟨_, z _⟩ fun _ h => h.2.1
  have hp (x : ℝ) (hx : x ∈ U) : 0 < T x := by
    have hnear : ∀ᶠ y in 𝓝 x, y ∈ U ∧ |deriv f y - deriv f x| < ε/2 :=
      (show ∀ᶠ y in 𝓝 x, y ∈ U from hU.mem_nhds hx).and (((hc x hx).continuousAt (hU.mem_nhds hx)).tendsto.eventually
        (by filter_upwards [Metric.ball_mem_nhds (deriv f x) (half_pos he)] with y hy
            simpa [Metric.mem_ball, Real.dist_eq] using hy))
    obtain ⟨δ,hδ,hδ'⟩ := Metric.mem_nhds_iff.mp hnear
    apply lt_of_lt_of_le (lt_min hδ zero_lt_one)
    apply le_csSup (bdd _)
    refine ⟨(lt_min hδ zero_lt_one).le, min_le_right _ _, ?_⟩
    intro y hy
    have hy' := hδ' (show y ∈ Metric.ball x δ by
      rw [Metric.mem_ball, Real.dist_eq, abs_sub_comm]; exact (lt_min_iff.mp hy).1)
    refine ⟨hy'.1, ?_⟩
    intro u hu hub
    obtain ⟨v,h1,h2,h3⟩ := sec_mvt hf y hu
    have hv : |y-v| ≤ |u| := by
      have h4 : y-|u| ≤ v :=
        le_trans (le_min (by linarith [abs_nonneg u]) (by linarith [neg_le_abs u])) h1
      have h5 : v ≤ y+|u| :=
        le_trans h2 (max_le (by linarith [abs_nonneg u]) (by linarith [le_abs_self u]))
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    have hv' := hδ' (show v ∈ Metric.ball x δ by
      rw [Metric.mem_ball, Real.dist_eq, abs_sub_comm]
      exact (abs_sub_le x y v).trans_lt
        ((add_le_add le_rfl hv).trans_lt (lt_min_iff.mp hub).1))
    rw [err_eq _ _ hu, h3]
    have hh := abs_sub_le (deriv f v) (deriv f x) (deriv f y)
    rw [abs_sub_comm (deriv f x)] at hh
    linarith [hy'.2,hv'.2]
  have hz (x : ℝ) (hx : x ∉ U) : T x = 0 := by
    refine le_antisymm (csSup_le ⟨_,z x⟩ ?_) (nn _)
    intro d hd
    exact le_of_not_gt fun hh => hx (hd.2.2 x (by simpa using hh)).1
  have hl (x y : ℝ) : T x ≤ T y + |x-y| := by
    apply csSup_le ⟨_,z x⟩
    intro d hd
    rcases le_total d |x-y| with h|h
    · linarith [nn y]
    rw [← sub_le_iff_le_add]
    apply le_csSup (bdd y)
    refine ⟨sub_nonneg.mpr h, sub_le_self _ (abs_nonneg _) |>.trans hd.2.1, ?_⟩
    intro w hw
    obtain ⟨hw',hw''⟩ := hd.2.2 w (by linarith [abs_sub_le x y w])
    exact ⟨hw', fun u hu hub => hw'' u hu (by linarith [abs_sub_le x y w])⟩
  refine ⟨fun x => b * (T x / 2),
    ⟨fun x => mul_nonneg hb.le (by linarith [nn x]), ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · intro x
    nlinarith [cap x]
  · exact fun x hx => mul_pos hb (half_pos (hp x hx))
  · intro x hx
    simp [hz x hx]
  · intro x y
    linarith only [mul_le_mul_of_nonneg_left (hl x y) hb.le,
      mul_le_mul_of_nonneg_right hb1 (abs_nonneg (x-y)), abs_nonneg (x-y)]
  · intro x
    nlinarith [cap x]
  · intro x hx u hu hub
    have hu' : |u| ≤ T x/2 := (mul_le_mul_iff_right₀ hb).mp hub
    obtain ⟨d,hd,hd'⟩ := exists_lt_of_lt_csSup ⟨_,z x⟩ (half_lt_self (hp x hx))
    exact (hd.2.2 x (by simp; linarith [hp x hx])).2 u hu (by simpa using hu'.trans_lt hd')

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/- A family of locally finite dyadic intervals. We work with the first
level at which the cell is short enough everywhere on its closure. -/
def wd (n : ℕ) : ℝ := (1/2:ℝ)^n
def base (n : ℕ) (x : ℝ) : ℝ := (⌊x/wd n⌋ : ℝ)*wd n

lemma wd_pos (n : ℕ) : 0 < wd n := by unfold wd; positivity

lemma wd_anti : Antitone wd := by
  intro m n hmn
  exact pow_le_pow_of_le_one (by norm_num) (by norm_num) hmn

lemma base_mem (n : ℕ) (x : ℝ) : x ∈ Ico (base n x) (base n x + wd n) := by
  unfold base
  refine ⟨(le_div_iff₀ (wd_pos n)).mp (Int.floor_le _), ?_⟩
  have := (div_lt_iff₀ (wd_pos n)).mp (Int.lt_floor_add_one (x/wd n))
  simpa only [add_mul, one_mul] using this

lemma base_nest {x y : ℝ} {m n : ℕ} (hm : m ≤ n)
    (hy : y ∈ Ico (base n x) (base n x + wd n)) : base m y = base m x := by
  have H : ⌊y/wd n⌋ = ⌊x/wd n⌋ := by
    unfold base at hy
    rw [Int.floor_eq_iff]
    exact ⟨(le_div_iff₀ (wd_pos _)).mpr hy.1,
      (div_lt_iff₀ (wd_pos _)).mpr (by simpa only [add_mul,one_mul] using hy.2)⟩
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le hm
  have he : wd m = wd (m+k) * ((2^k : ℕ) : ℝ) := by
    unfold wd
    push_cast
    rw [pow_add, mul_assoc, ← mul_pow]
    norm_num
  have hx (z : ℝ) : ⌊z/wd m⌋ = ⌊z/wd (m+k)⌋ / ((2^k : ℕ) : ℤ) := by
    rw [he, ← div_div, Int.floor_div_natCast]
  unfold base
  rw [hx, hx, H]

variable {U : Set ℝ} {q : ℝ → ℝ} {ε x y : ℝ}

def fine (q : ℝ → ℝ) (ε x : ℝ) (n : ℕ) : Prop :=
  ∀ y ∈ Icc (base n x) (base n x + wd n), wd n ≤ ε * q y ^ 2

lemma fine_near (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U) :
    ∃ n : ℕ, ∃ r : ℝ, 0 < r ∧ ∀ y : ℝ, |y-x| < r → y ∈ U ∧ fine q ε y n := by
  have h := G.pos x hx
  obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one (show 0 < min (q x/4) (ε*(q x/2)^2)
    by positivity) (by norm_num : (1/2:ℝ) < 1)
  change wd n < _ at hn
  obtain ⟨h1,h2⟩ := lt_min_iff.mp hn
  refine ⟨n, q x/4, by positivity, fun y hy => ⟨?_, ?_⟩⟩
  · by_contra hg
    rw [abs_sub_comm] at hy
    linarith [G.near x y, G.zero y hg]
  · intro z hz
    obtain ⟨hl,hr⟩ := base_mem n y
    have hzy : |y-z| ≤ wd n := abs_le.mpr ⟨by linarith [hz.2], by linarith [hz.1]⟩
    rw [abs_sub_comm] at hy
    have he' : q x/2 ≤ q z := by linarith [G.near x z, abs_sub_le x y z]
    exact h2.le.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) he' 2) he.le)

open scoped Classical in
def lvl (q : ℝ → ℝ) (ε x : ℝ) : ℕ :=
  if h : ∃ n, fine q ε x n then Nat.find h else 0

lemma lvl_le {n : ℕ} (h : fine q ε x n) : lvl q ε x ≤ n := by
  classical
  unfold lvl
  rw [dif_pos (show ∃ n, fine q ε x n from ⟨_,h⟩)]
  exact Nat.find_min' _ h

lemma lvl_ok (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U) : fine q ε x (lvl q ε x) := by
  classical
  obtain ⟨n, r, hr, h⟩ := fine_near G he hx
  have hex : ∃ m, fine q ε x m := ⟨n, (h x (by simpa using hr)).2⟩
  rw [lvl, dif_pos hex]
  exact Nat.find_spec hex

lemma lvl_same (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U)
    (hy : y ∈ Ico (base (lvl q ε x) x) (base (lvl q ε x) x + wd (lvl q ε x))) :
    y ∈ U ∧ lvl q ε y = lvl q ε x ∧ base (lvl q ε y) y = base (lvl q ε x) x := by
  have ho := lvl_ok G he hx
  have hyy : y ∈ U := by
    by_contra hn
    have hb := ho y ⟨hy.1,hy.2.le⟩
    rw [G.zero y hn, zero_pow (by decide : 2 ≠ 0), mul_zero] at hb
    exact (wd_pos _).not_ge hb
  have hf (m : ℕ) (hm : m ≤ lvl q ε x) : fine q ε y m ↔ fine q ε x m := by
    unfold fine
    rw [base_nest hm hy]
  have hl := lvl_le ((hf _ le_rfl).mpr ho)
  have heq := hl.antisymm (lvl_le ((hf _ hl).mp (lvl_ok G he hyy)))
  exact ⟨hyy, heq, by rw [heq]; exact base_nest le_rfl hy⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

variable {U : Set ℝ} {q F : ℝ → ℝ} {ε x μ l d : ℝ}

lemma near_grid (n : ℕ) (x : ℝ) :
    ∀ᶠ y in 𝓝 x, x ∈ Icc (base n y) (base n y + wd n) := by
  let k : ℤ := ⌊x/wd n⌋
  have hd := wd_pos n
  have hc : Continuous (fun y : ℝ => y / wd n) := continuous_id.div_const _
  have hu : ∀ᶠ y in 𝓝 x, y/wd n < (k : ℝ) + 1 :=
    hc.continuousAt.tendsto.eventually (gt_mem_nhds (Int.lt_floor_add_one _))
  have hl : (k : ℝ) ≤ x/wd n := Int.floor_le _
  rcases hl.eq_or_lt with he|he
  · have hll : ∀ᶠ y in 𝓝 x, ((k-1:ℤ) : ℝ) < y/wd n :=
      hc.continuousAt.tendsto.eventually (lt_mem_nhds (by
        change ((k-1:ℤ):ℝ) < x/wd n
        push_cast
        linarith))
    filter_upwards [hu,hll] with y hy hy'
    have hy1 : ⌊y/wd n⌋ < k + 1 := Int.floor_lt.mpr (by simpa using hy)
    have hy2 := Int.le_floor.mpr hy'.le
    have h1 : (⌊y/wd n⌋ : ℝ) ≤ (k:ℝ) := by exact_mod_cast (by omega : ⌊y/wd n⌋ ≤ k)
    have h2 : (k:ℝ) ≤ (⌊y/wd n⌋ : ℝ) + 1 :=
      by exact_mod_cast (by omega : k ≤ ⌊y/wd n⌋+1)
    refine ⟨(le_div_iff₀ hd).mp (h1.trans hl), ?_⟩
    have := (div_le_iff₀ hd).mp (he.ge.trans h2)
    simpa only [base,add_mul,one_mul] using this
  · have hll : ∀ᶠ y in 𝓝 x, (k:ℝ) < y/wd n :=
      hc.continuousAt.tendsto.eventually (lt_mem_nhds he)
    filter_upwards [hu,hll] with y hy hy'
    have hy1 : ⌊y/wd n⌋ = k := Int.floor_eq_iff.mpr ⟨hy'.le,hy⟩
    have hy2 : base n y = base n x := by unfold base; rw [hy1]
    rw [hy2]
    exact ⟨(base_mem n x).1, (base_mem n x).2.le⟩

def fit (F : ℝ → ℝ) (l d x : ℝ) := d * F ((x-l)/d)
def wave (F q : ℝ → ℝ) (ε x : ℝ) :=
  if 0 < q x then fit F (base (lvl q ε x) x) (wd (lvl q ε x)) x else 0

lemma Cell.fit_has (C : Cell b μ c F) (hd : 0 < d) (l x : ℝ) :
    HasDerivAt (fit F l d) (deriv F ((x-l)/d)) x := by
  have hg := (((hasDerivAt_id' x).sub_const l).div_const d)
  have hh := (((C.diff ((x-l)/d)).hasDerivAt.comp x hg).const_mul d)
  have hcancel (u : ℝ) : d * (u * (1/d)) = u := by field_simp
  rw [hcancel] at hh
  exact hh

lemma wave_eq (F : ℝ → ℝ) (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U)
    (hy : p ∈ Ico (base (lvl q ε x) x) (base (lvl q ε x) x + wd (lvl q ε x))) :
    wave F q ε p = fit F (base (lvl q ε x) x) (wd (lvl q ε x)) p := by
  obtain ⟨hp,h1,h2⟩ := lvl_same G he hx hy
  rw [wave, if_pos (G.pos _ hp), h2, h1]

lemma wave_local (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U) :
    wave F q ε =ᶠ[𝓝 x] fit F (base (lvl q ε x) x) (wd (lvl q ε x)) := by
  let n := lvl q ε x
  obtain ⟨hx1,hx2⟩ := base_mem n x
  rcases hx1.eq_or_lt with h|h
  · obtain ⟨N,r,hr,hN⟩ := fine_near G he hx
    have hlev : ∀ᶠ y in 𝓝 x, ∀ m ∈ Iic N, x ∈ Icc (base m y) (base m y + wd m) :=
      (eventually_all_finite (finite_Iic N)).mpr fun m _ => near_grid m x
    let δ := min r (wd N/10)
    have hδ : 0 < δ := lt_min hr (by have := wd_pos N; positivity)
    filter_upwards [hlev, Metric.ball_mem_nhds x hδ] with y hy hr'
    rw [Metric.mem_ball, Real.dist_eq] at hr'
    obtain ⟨hyU, hyN⟩ := hN y (lt_min_iff.mp hr').1
    let m := lvl q ε y
    have hm : m ≤ N := lvl_le hyN
    have hmx := hy m hm
    rcases hmx.2.eq_or_lt with heq|hlt
    · have hmn : n ≤ N := lvl_le (hN x (by simpa using hr)).2
      have h1 := (abs_lt.mp (lt_min_iff.mp hr').2).1
      have h2 := (abs_lt.mp (lt_min_iff.mp hr').2).2
      rw [wave, if_pos (G.pos _ hyU)]
      change fit F (base m y) (wd m) y = fit F (base n x) (wd n) y
      have hl : (y-base n x)/wd n ≤ 1/10 :=
        (div_le_iff₀ (wd_pos n)).mpr (by linarith [wd_anti hmn])
      have hrr : 9/10 ≤ (y-base m y)/wd m :=
        (le_div_iff₀ (wd_pos m)).mpr (by linarith [wd_anti hm])
      unfold fit
      rw [C.right _ hrr,C.left _ hl,h,heq]
      field_simp [ne_of_gt (wd_pos m), ne_of_gt (wd_pos n)]
      ring
    · obtain ⟨_, h1, h2⟩ := lvl_same G he hyU (show x ∈ Ico (base m y)
        (base m y + wd m) from ⟨hmx.1,hlt⟩)
      rw [wave, if_pos (G.pos _ hyU), h2, h1]
  · filter_upwards [Ioo_mem_nhds h hx2] with y hy
    exact wave_eq F G he hx ⟨hy.1.le,hy.2⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

variable {U : Set ℝ} {q F : ℝ → ℝ} {ε x μ : ℝ}

lemma Cell.size (C : Cell b μ c F) (hx : x ∈ Icc (0:ℝ) 1) : |F x| ≤ 1 := by
  have hz : F 0 = 0 := by rw [C.left 0 (by norm_num)]; ring
  rcases hx.1.eq_or_lt with he|he
  · simp [← he, hz]
  have hh := sec_bound C.diff he.ne' C.bound 0
  rw [sec, zero_add, hz, sub_zero, abs_div, abs_of_pos he, div_le_iff₀ he, one_mul] at hh
  exact hh.trans hx.2

lemma wave_size (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (p : ℝ) :
    |wave F q ε p| ≤ ε*(q p)^2 := by
  rw [wave]
  split_ifs with h
  · have hp : p ∈ U := by by_contra hn; exact h.ne' (G.zero _ hn)
    let n := lvl q ε p
    obtain ⟨hl,hr⟩ := base_mem n p
    have hd := wd_pos n
    have hs : (p - base n p) / wd n ∈ Icc (0:ℝ) 1 :=
      ⟨div_nonneg (sub_nonneg.mpr hl) hd.le, (div_le_one hd).mpr (by linarith)⟩
    rw [fit, abs_mul, abs_of_pos (wd_pos _)]
    exact (mul_le_of_le_one_right hd.le (C.size hs)).trans (lvl_ok G he hp _ ⟨hl,hr.le⟩)
  · rw [abs_zero]; positivity

lemma wave_sec (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε)
    (hh : h ≠ 0) (hq : q p ≤ |h|) : |sec (wave F q ε) p h| ≤ 3*ε := by
  have hl (x : ℝ) : |wave F q ε x| ≤ ε*q x :=
    (wave_size C G he _).trans (mul_le_mul_of_nonneg_left
      (by nlinarith [G.nn x,G.cap x]) he.le)
  have hq' : q (p+h) ≤ 2*|h| := by
    have hh' := G.near (p+h) p
    rw [add_sub_cancel_left] at hh'
    linarith
  rw [sec, abs_div, div_le_iff₀ (abs_pos.mpr hh)]
  apply (abs_sub _ _).trans
  nlinarith only [hl p, hl (p+h), mul_le_mul_of_nonneg_left hq he.le,
    mul_le_mul_of_nonneg_left hq' he.le]

lemma wave_out (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (hx : x ∉ U) :
    HasDerivAt (wave F q ε) 0 x := by
  have hx0 := G.zero x hx
  have hz : wave F q ε x = 0 := by simp [wave,hx0]
  rw [hasDerivAt_iff_tendsto_slope_zero, Metric.tendsto_nhds]
  intro δ hδ
  have hr : 0 < δ/ε := div_pos hδ he
  filter_upwards [mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds (0:ℝ) hr),
    self_mem_nhdsWithin] with h hh hn
  have hne : h ≠ 0 := hn
  have hp := abs_pos.mpr hne
  rw [Metric.mem_ball, Real.dist_eq, sub_zero, lt_div_iff₀ he] at hh
  have hq := G.near (x+h) x
  rw [hx0, zero_add, add_sub_cancel_left] at hq
  rw [Real.dist_eq, sub_zero, smul_eq_mul, hz, sub_zero, abs_mul, abs_inv,
    inv_mul_lt_iff₀ hp]
  apply lt_of_le_of_lt (wave_size C G he _)
  refine lt_of_le_of_lt
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (G.nn _) hq 2) he.le) ?_
  linarith only [mul_lt_mul_of_pos_left hh hp]

lemma wave_der (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U) :
    deriv (wave F q ε) x =
      deriv F ((x - base (lvl q ε x) x) / wd (lvl q ε x)) :=
  (wave_local C G he hx).deriv_eq.trans (C.fit_has (wd_pos _) _ _).deriv

lemma wave_diff (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) :
    Differentiable ℝ (wave F q ε) := by
  intro x
  by_cases hx : x ∈ U
  · exact ((C.fit_has (wd_pos _) _ _).congr_of_eventuallyEq
      (wave_local C G he hx)).differentiableAt
  · exact (wave_out C G he hx).differentiableAt

lemma wave_bound (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (x : ℝ) :
    |deriv (wave F q ε) x| ≤ 1 := by
  by_cases hx : x ∈ U
  · rw [wave_der C G he hx]
    exact C.bound _
  · rw [(wave_out C G he hx).deriv]; norm_num

lemma wave_cont (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (hx : x ∈ U) :
    ContinuousAt (deriv (wave F q ε)) x := by
  have hc (l d : ℝ) (hd : 0 < d) : Continuous (deriv (fit F l d)) := by
    rw [show deriv (fit F l d) = fun y => deriv F ((y-l)/d) from
      funext fun y => (C.fit_has hd l y).deriv]
    exact C.smooth.comp (by fun_prop)
  exact (hc _ _ (wd_pos _)).continuousAt.congr_of_eventuallyEq (wave_local C G he hx).deriv

lemma wave_hit (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (he1 : ε ≤ 1)
    (hx : x ∈ U) (hx' : -μ/2 ≤ deriv (wave F q ε) x) :
    Robust (10*b) (q x) 2 c (err (wave F q ε) x) := by
  let n := lvl q ε x
  let y := (x-base n x)/wd n
  have hd := wd_pos n
  rw [wave_der C G he hx] at hx'
  obtain ⟨hy, hhit⟩ := C.strong y hx'
  have hwd : wd n ≤ q x := by
    have hmem := base_mem n x
    have hsmall := lvl_ok G he hx x ⟨hmem.1,hmem.2.le⟩
    exact hsmall.trans ((mul_le_of_le_one_left (sq_nonneg _) he1).trans
      (by nlinarith [G.nn x,G.cap x]))
  refine hhit.rescale (r := wd n) (k := 1) (d := 0) hd.ne' zero_lt_one
    (by rw [abs_of_pos hd]; linarith) (by norm_num) (by simp) ?_
  intro u hu hub
  rw [err_eq _ _ (mul_ne_zero hd.ne' hu), err_eq _ _ hu, wave_der C G he hx, one_mul]
  have heq : x + wd n*u - base n x = wd n * (y+u) := by
    unfold y; field_simp; ring
  have hin : x + wd n*u ∈ Icc (base n x) (base n x + wd n) := by
    have hy1 : 0 ≤ y+u := by linarith [hy.1,(abs_le.mp hub).1]
    have hy2 : y+u ≤ 1 := by linarith [hy.2,(abs_le.mp hub).2]
    have hh := mul_nonneg hd.le hy1
    have hh' := mul_le_of_le_one_right hd.le hy2
    exact ⟨by linarith,by linarith⟩
  have hfit : wave F q ε (x+wd n*u) = fit F (base n x) (wd n) (x+wd n*u) := by
    have hc := isClosed_eq (wave_diff C G he).continuous
      (show Continuous (fit F (base n x) (wd n)) from
        continuous_iff_continuousAt.mpr fun y => (C.fit_has hd _ _).continuousAt)
    have hh := closure_minimal
      (show Ico (base n x) (base n x + wd n) ⊆
        {y | wave F q ε y = fit F (base n x) (wd n) y} from
          fun _ hy => wave_eq F G he hx hy) hc
    rw [closure_Ico (by linarith : base n x ≠ base n x + wd n)] at hh
    exact hh hin
  have hs : sec (wave F q ε) x (wd n*u) = sec F y u := by
    unfold sec
    rw [hfit, wave_eq F G he hx (base_mem n x), fit, fit, heq, mul_div_cancel_left₀ _ hd.ne']
    change (wd n*F (y+u)-wd n*F y)/(wd n*u) = _
    field_simp
  rw [hs]
  change |(sec F y u - deriv F y) - (sec F y u - deriv F y)| ≤ 0
  simp

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

structure Region (U : Set ℝ) : Prop where
  op : IsOpen U
  thin : (closure U \ U).Countable

structure Nice (f : ℝ → ℝ) : Prop where
  diff : Differentiable ℝ f
  someOpen : ∃ U : Set ℝ, IsOpen U ∧ (Uᶜ).Countable ∧
    ∀ x ∈ U, ContinuousAt (deriv f) x

variable {U : Set ℝ} {q F : ℝ → ℝ} {ε x μ : ℝ}

lemma Nice.add (hf : Nice f) (hg : Nice g) : Nice (f+g) := by
  obtain ⟨S,hS,hS',hs⟩ := hf.someOpen
  obtain ⟨T,hT,hT',ht⟩ := hg.someOpen
  refine ⟨hf.diff.add hg.diff, S ∩ T, hS.inter hT,
    by rw [compl_inter]; exact hS'.union hT', ?_⟩
  rw [show deriv (f+g) = deriv f + deriv g from
      funext fun x => deriv_add (hf.diff x) (hg.diff x)]
  exact fun x hx => (hs x hx.1).add (ht x hx.2)

lemma Nice.scale (hf : Nice f) (a : ℝ) : Nice (fun x => a*f x) := by
  obtain ⟨S,hS,hS',hs⟩ := hf.someOpen
  refine ⟨hf.diff.const_mul _, S, hS, hS', ?_⟩
  rw [show deriv (fun x => a*f x) = fun x => a*deriv f x from
      funext fun x => deriv_const_mul _ (hf.diff x)]
  exact fun x hx => (hs x hx).const_mul a

lemma wave_nice (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε) (D : Region U) :
    Nice (wave F q ε) := by
  refine ⟨wave_diff C G he, U ∪ (closure U)ᶜ, D.op.union isClosed_closure.isOpen_compl,
    D.thin.mono (by grind), ?_⟩
  intro x hx
  rcases hx with hx|hx
  · exact wave_cont C G he hx
  · apply (continuousAt_const (y := (0:ℝ))).congr_of_eventuallyEq
    filter_upwards [isClosed_closure.isOpen_compl.mem_nhds hx] with y hy
    exact (wave_out C G he (fun h => hy (subset_closure h))).deriv

lemma next_region (C : Cell b μ c F) (G : Gauge U q) (he : 0 < ε)
    (D : Region U) : Region {x ∈ U | deriv (wave F q ε) x < -μ/2} := by
  let V := {x ∈ U | deriv (wave F q ε) x < -μ/2}
  have hlevel : {x ∈ U | deriv (wave F q ε) x = -μ/2}.Countable := by
    let E := {p | deriv F p = -μ/2}
    have hs : (⋃ n : ℕ, ⋃ k : ℤ,
        (fun z : ℝ => z * wd n + (k:ℝ)*wd n) '' E).Countable :=
      countable_iUnion fun n => countable_iUnion fun k => C.levels.image _
    apply hs.mono
    rintro x ⟨hx,hx'⟩
    rw [wave_der C G he hx] at hx'
    let n := lvl q ε x
    refine mem_iUnion.mpr ⟨n,mem_iUnion.mpr ⟨⌊x/wd n⌋,_ ,hx',?_⟩⟩
    change (x - base n x)/wd n * wd n + base n x = x
    rw [div_mul_cancel₀ _ (wd_pos n).ne', sub_add_cancel]
  have hv : V ⊆ U := fun _ hx => hx.1
  constructor
  · apply isOpen_iff_mem_nhds.mpr
    rintro x ⟨hx,hx'⟩
    exact inter_mem (D.op.mem_nhds hx) ((wave_cont C G he hx).preimage_mem_nhds
      (gt_mem_nhds hx'))
  · apply (D.thin.union hlevel).mono
    rintro x ⟨hxc,hxn⟩
    by_cases hx : x ∈ U
    · refine Or.inr ⟨hx, le_antisymm ?_ (le_of_not_gt fun h => hxn ⟨hx,h⟩)⟩
      by_contra! hgt
      have hm : ∀ᶠ y in 𝓝 x, -μ/2 < deriv (wave F q ε) y :=
        (wave_cont C G he hx).tendsto.eventually (lt_mem_nhds hgt)
      obtain ⟨y,hy,hy'⟩ := ((mem_closure_iff_frequently.mp hxc).and_eventually hm).exists
      exact hy.2.not_gt hy'
    · exact Or.inl ⟨closure_mono hv hxc,hx⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- At unresolved points the slope error at the original outer radius
grows with every refinement. On each fixed-ratio annulus its variation
stays small, since at most one frequency is changing significantly.
At the other points we save a witness with a decreasing error margin. -/
structure Record (f R : ℝ → ℝ) (S : Set ℝ) (b c μ ε : ℝ) (n : ℕ)
    (U : Set ℝ) (Q : ℝ → ℝ) : Prop where
  nice : Nice Q
  change : ∀ x, |deriv Q x - deriv f x| ≤ n
  val : |Q 0 - f 0| ≤ n
  sub : U ⊆ S
  reg : Region U
  smooth : ∀ x ∈ U, ContinuousAt (deriv Q) x
  gain : ∀ x ∈ U, n * μ/4 - ε ≤ err Q x (R x)
  osc : ∀ x ∈ U, ∀ u v : ℝ, u ≠ 0 → 10*b*|u| ≤ |v| → |v| ≤ |u| →
    |u| ≤ R x → |err Q x u - err Q x v| ≤ 4 + 6*(n:ℝ)*ε
  won : ∀ x ∈ S, x ∉ U → Robust (10*b) (10*b) 2 (c - (3*n+1)*ε) (err Q x)

variable {U S : Set ℝ} {R F Q : ℝ → ℝ} {ε μ : ℝ} {n : ℕ}

lemma record_zero (hf : Nice f) (hS : IsOpen S) (hsc : (Sᶜ).Countable)
    (hs : ∀ x ∈ S, ContinuousAt (deriv f) x)
    (hb : 0 < b) (hb1 : b ≤ 1) (he : 0 < ε) (he1 : ε ≤ 1) (c μ : ℝ) :
    ∃ R, Gauge S R ∧ (∀ x, R x ≤ b) ∧ Record f R S b c μ ε 0 S f := by
  obtain ⟨R,hR,hb',hsmall⟩ := gauges hf.diff hS
    (fun x hx => (hs x hx).continuousWithinAt) he hb hb1
  have h (x : ℝ) (hx : x ∈ S) (u : ℝ) (hu : u ≠ 0) (hr : |u| ≤ R x) :
      |err f x u| ≤ ε :=
    hsmall x hx u hu ((mul_le_of_le_one_left (abs_nonneg _) hb1).trans hr)
  refine ⟨R,hR,hb',hf,by simp,by simp,Subset.rfl,⟨hS,hsc.mono fun _ hx => hx.2⟩,
    hs,?_,?_,fun _ hx hn => (hn hx).elim⟩
  · intro x hx
    have hh := hR.pos _ hx
    simpa using (abs_le.mp (h x hx _ hh.ne' (abs_of_pos hh).le)).1
  · intro x hx u v hu hv hv' hr
    have hv0 : v ≠ 0 := abs_pos.mp
      ((mul_pos (by positivity) (abs_pos.mpr hu)).trans_le hv)
    exact (abs_sub _ _).trans (by push_cast; linarith [h x hx u hu hr, h x hx v hv0 (hv'.trans hr)])

lemma record_step (C : Cell b μ c F) (HB : 0 < b) (hb : b ≤ 1)
    (hR : Gauge S R) (hr : ∀ x, R x ≤ b) (he : 0 < ε) (he1 : ε ≤ 1)
    (he2 : 12*ε ≤ μ) (A : Record f R S b c μ ε n U Q) :
    ∃ V W, Record f R S b c μ ε (n+1) V W := by
  obtain ⟨q', G', _, hsmall⟩ := gauges A.nice.diff A.reg.op
    (fun x hx => (A.smooth x hx).continuousWithinAt) he HB hb
  let q (x : ℝ) := min (q' x) (R x)
  have G : Gauge U q := G'.cut hR A.sub
  have qle (x : ℝ) : q x ≤ R x := min_le_right _ _
  have old (x : ℝ) (hx : x ∈ U) (u : ℝ) (hu : u ≠ 0) (hh : b * |u| ≤ q x) :
      |err Q x u| ≤ ε := hsmall x hx u hu (hh.trans (min_le_left _ _))
  let W := wave F q ε
  have dw : Differentiable ℝ W := wave_diff C G he
  let V := {x ∈ U | deriv W x < -μ/2}
  have hv : V ⊆ U := fun _ hx => hx.1
  have hdQ : deriv (Q+W) = deriv Q + deriv W :=
    funext fun x => deriv_add (A.nice.diff x) (dw x)
  refine ⟨V,Q+W,A.nice.add (wave_nice C G he A.reg),?_,?_,hv.trans A.sub,
    next_region C G he A.reg,?_,?_,?_,?_⟩
  · intro x
    rw [hdQ, Pi.add_apply, add_sub_right_comm]
    push_cast
    exact (abs_add_le _ _).trans (add_le_add (A.change x) (wave_bound C G he _))
  · rw [Pi.add_apply, add_sub_right_comm]
    push_cast
    refine (abs_add_le _ _).trans (add_le_add A.val ?_)
    exact (wave_size C G he _).trans (mul_le_one₀ he1 (sq_nonneg _)
      (by nlinarith [G.cap 0,G.nn 0]))
  · intro x hx
    rw [hdQ]
    exact (A.smooth x hx.1).add (wave_cont C G he hx.1)
  · intro x hx
    have hh := (hR.pos x (A.sub hx.1)).ne'
    have hw : |sec W x (R x)| ≤ 3*ε :=
      wave_sec C G he hh ((qle _).trans (le_abs_self _))
    rw [err_add A.nice.diff dw, err_eq W _ hh]
    push_cast
    linarith only [A.gain x hx.1, (abs_le.mp hw).1, hx.2, he2]
  · intro x hx u v hu hv1 hv2 hr'
    have hp := abs_pos.mpr hu
    have hv0 : v ≠ 0 := abs_pos.mp ((mul_pos (by positivity) hp).trans_le hv1)
    rw [err_add A.nice.diff dw, err_add A.nice.diff dw]
    push_cast
    have hn : 0 ≤ (n:ℝ)*ε := by positivity
    rcases le_total (q x) |v| with hl|hl
    · have hu' : |sec W x u| ≤ 3*ε := wave_sec C G he hu (hl.trans hv2)
      have hv' : |sec W x v| ≤ 3*ε := wave_sec C G he hv0 hl
      rw [err_eq W x hu,err_eq W x hv0]
      have hd := abs_le.mp (A.osc x hx.1 u v hu hv1 hv2 hr')
      exact abs_le.mpr ⟨by linarith only [hd,abs_le.mp hu',abs_le.mp hv'],
        by linarith only [hd,abs_le.mp hu',abs_le.mp hv']⟩
    · have hs : b*|u| ≤ q x := by nlinarith
      have hu' := abs_le.mp (old x hx.1 u hu hs)
      have hv' := abs_le.mp (old x hx.1 v hv0
        ((mul_le_mul_of_nonneg_left hv2 HB.le).trans hs))
      have hw (z : ℝ) (hz : z ≠ 0) : |sec W x z| ≤ 1 :=
        sec_bound dw hz (wave_bound C G he) _
      rw [err_eq W x hu, err_eq W x hv0]
      exact abs_le.mpr ⟨by linarith only [hu',hv',hn,he,abs_le.mp (hw u hu),abs_le.mp (hw v hv0)],
        by linarith only [hu',hv',hn,he,abs_le.mp (hw u hu),abs_le.mp (hw v hv0)]⟩
  · intro x hx hn
    by_cases hx' : x ∈ U
    · have hhit := wave_hit C G he he1 hx' (show -μ/2 ≤ deriv W x from
        le_of_not_gt fun h => hn ⟨hx',h⟩)
      refine hhit.widen ((qle x).trans ((hr x).trans (by linarith))) le_rfl
        (d := ε) (by push_cast; nlinarith [show 0 ≤ (n:ℝ)*ε by positivity]) ?_
      intro u hu hub
      rw [err_add A.nice.diff dw, add_sub_cancel_right]
      exact old x hx' u hu ((mul_le_of_le_one_left (abs_nonneg _) hb).trans hub)
    · refine (A.won x hx hx').widen le_rfl le_rfl (d := 3*ε) (by push_cast; linarith) ?_
      intro u hu _
      rw [err_add A.nice.diff dw, add_sub_cancel_left, err_eq _ _ hu,
        show deriv W x = 0 from (wave_out C G he hx').deriv, sub_zero]
      exact wave_sec C G he hu ((G.zero _ hx').trans_le (abs_nonneg _))

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

variable {U S : Set ℝ} {R F Q : ℝ → ℝ} {ε μ : ℝ} {n : ℕ}

/-- Any point not covered by an individual peak has accumulated
enough drift to cross a large level, with small relative variation. -/
lemma record_finish (C : Cell b μ c F) (hb : 0 < b) (hb' : b < 1/100)
    (hR : Gauge S R) (hr : ∀ x, R x ≤ b) (_he : 0 < ε) (he1 : ε ≤ 1)
    (hc : (3*n + 2 : ℝ)*ε ≤ c) (hn : (n:ℝ)*ε ≤ 1)
    (hbig : 100 ≤ b*(n*μ)) (A : Record f R S b c μ ε n U Q)
    (x : ℝ) (hx : x ∈ S) : Robust (10*b) (10*b) (n+3) ε (err Q x) := by
  by_cases hu : x ∈ U
  · have hm : 100 < (n:ℝ)*μ := by
      nlinarith [show (0:ℝ) ≤ (n:ℝ)*μ from mul_nonneg (by positivity) C.pos.le]
    have hh := hR.pos x hx
    intro Y hY
    have he' : (n:ℝ)*μ/8 < n+3 := by
      linarith [mul_le_mul_of_nonneg_left C.upper (Nat.cast_nonneg (α := ℝ) n),
        Nat.cast_nonneg (α := ℝ) n]
    have hwidth : |R x| ≤ 10*b := by rw [abs_of_pos hh]; linarith [hr x]
    refine ⟨n*μ/8, by linarith, he', R x, hh.ne', hwidth, ?_, ?_⟩
    · linarith [A.gain x hu, (abs_le.mp (hY (R x) hh.ne' hwidth)).1, le_abs_self (Y (R x))]
    · intro u hne hub hhit v hv hv'
      have hv0 : v ≠ 0 := abs_pos.mp
        ((mul_pos (by positivity) (abs_pos.mpr hne)).trans_le hv)
      have h1 := hY u hne (hub.trans hwidth)
      have h2 := hY v hv0 (hv'.trans (hub.trans hwidth))
      have h3 := A.osc x hu u v hne hv hv' (hub.trans (abs_of_pos hh).le)
      have h4 := abs_sub_le (Y u) (err Q x u) (Y v)
      have h5 := abs_sub_le (err Q x u) (err Q x v) (Y v)
      rw [abs_sub_comm (err Q x v)] at h5
      have h6 := abs_sub_abs_le_abs_sub (Y u) (Y v)
      linarith only [h1,h2,h3,h4,h5,h6,hhit,hbig,hn,he1]
  · exact (A.won x hx hu).widen le_rfl (by linarith [Nat.cast_nonneg (α := ℝ) n])
      (d := 0) (by linarith) (by intros; simp)

lemma packet (hb : 0 < b) (hb' : b < 1/100) :
    ∃ n : ℕ, ∃ ε > (0:ℝ), ∀ f : ℝ → ℝ, Nice f →
      ∀ S : Set ℝ, IsOpen S → (Sᶜ).Countable →
      (∀ x ∈ S, ContinuousAt (deriv f) x) →
      ∃ Q, Nice Q ∧ (∀ x, |deriv Q x - deriv f x| ≤ n) ∧ |Q 0 - f 0| ≤ n ∧
        ∀ x ∈ S, Robust (10*b) (10*b) (n+3) ε (err Q x) := by
  obtain ⟨μ,c,F,C⟩ := cell_exists hb hb'
  have hm := C.pos
  have hc := C.margin
  obtain ⟨n,hn⟩ := exists_nat_gt (100/(b*μ))
  have hbig : 100 ≤ b*(n*μ) := by
    rw [div_lt_iff₀ (mul_pos hb hm)] at hn
    linarith
  let ε := min (μ/12) (min (c/(3*n+2)) (1/((n:ℝ)+1)))
  have he : 0 < ε := by unfold ε; positivity
  have he2 : 12*ε ≤ μ := by linarith [(min_le_left (μ/12) (min (c/(3*n+2)) (1/((n:ℝ)+1))) :
    ε ≤ μ/12)]
  have he1 : ε ≤ 1 := by linarith [C.upper]
  have hsm : ε ≤ min (c/(3*n+2)) (1/((n:ℝ)+1)) := min_le_right _ _
  have hsm1 := (le_div_iff₀ (by positivity)).mp (le_min_iff.mp hsm).1
  have hsm2 := (le_div_iff₀ (by positivity)).mp (le_min_iff.mp hsm).2
  refine ⟨n,ε,he,?_⟩
  intro f hf S hS hsc hs
  obtain ⟨R,hR,hr,A⟩ := record_zero hf hS hsc hs hb (by linarith) he he1 c μ
  have all (j : ℕ) : ∃ U Q, Record f R S b c μ ε j U Q := by
    induction j with
    | zero => exact ⟨S,f,A⟩
    | succ j ih =>
      obtain ⟨U,Q,H⟩ := ih
      exact record_step C hb (by linarith) hR hr he he1 he2 H
  obtain ⟨U,Q,H⟩ := all n
  exact ⟨Q,H.nice,H.change,H.val,
    record_finish C hb hb' hR hr he he1 (by linarith) (by linarith) hbig H⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- Control at one point and uniform control of derivatives. -/
structure Close (f g : ℝ → ℝ) (r : ℝ) : Prop where
  val : |g 0 - f 0| ≤ r
  slope : ∀ x, |deriv g x - deriv f x| ≤ r

lemma Close.trans {F : ℝ → ℝ} (H : Close f g a) (K : Close g F b)
    (hk : a+b ≤ c) : Close f F c :=
  ⟨(abs_sub_le _ (g 0) _).trans ((add_le_add K.val H.val).trans (by linarith)),
    fun x => (abs_sub_le _ (deriv g x) _).trans
      ((add_le_add (K.slope x) (H.slope x)).trans (by linarith))⟩

lemma Close.sec (H : Close f g a) (hf : Differentiable ℝ f) (hg : Differentiable ℝ g)
    (p : ℝ) (hh : h ≠ 0) : |Rough.sec g p h - Rough.sec f p h| ≤ a := by
  have hbound : ∀ x, |deriv (g-f) x| ≤ a := by
    intro x
    rw [deriv_sub (hg x) (hf x)]
    exact H.slope x
  rw [show Rough.sec g p h - Rough.sec f p h = Rough.sec (g-f) p h by
    simp only [Rough.sec, Pi.sub_apply]; ring]
  exact sec_bound (hg.sub hf) hh hbound p

lemma Close.err (H : Close f g a) (hf : Differentiable ℝ f) (hg : Differentiable ℝ g)
    (p : ℝ) (hh : h ≠ 0) : |Rough.err g p h - Rough.err f p h| ≤ 2*a := by
  rw [err_eq _ _ hh, err_eq _ _ hh,
    sub_sub_sub_comm, two_mul]
  exact (abs_sub _ _).trans (add_le_add (H.sec hf hg p hh) (H.slope p))

lemma err_scale (hf : Differentiable ℝ f) (k p u : ℝ) :
    err (fun x => k*f x) p u = k*err f p u := by
  unfold err rem
  rw [deriv_const_mul _ (hf p)]
  ring

/-- Rescaling the finite packet makes the cost arbitrarily small. -/
lemma regular_step (hf : Nice f) (hb : 0 < b) (hb' : b < 1/100) (hr : 0 < r) :
    ∃ g, Nice g ∧ Close f g r ∧ ∃ E : Set ℝ, E.Countable ∧ ∃ c > (0:ℝ),
      ∀ x ∉ E, Robust (10*b) (10*b) (10*b) c (err g x) := by
  obtain ⟨n,ε,he,H⟩ := packet hb hb'
  let k := min (10*b) r / (n+3)
  have hk : 0 < k := by unfold k; positivity
  have hk' : k*(n+3) = min (10*b) r := div_mul_cancel₀ _ (by positivity)
  have hk1 : k*(n+3) ≤ 10*b := hk'.trans_le (min_le_left _ _)
  have hk2 : k*n ≤ r := by linarith [min_le_right (10*b) r]
  obtain ⟨S,hS,hS',hs⟩ := (hf.scale k⁻¹).someOpen
  obtain ⟨Q,hQ,hQ',hQ0,hq⟩ := H _ (hf.scale k⁻¹) S hS hS' hs
  have aux (u v : ℝ) (h : |u-k⁻¹*v| ≤ n) : |k*u-v| ≤ r := by
    rw [show k*u-v = k*(u-k⁻¹*v) by field_simp, abs_mul, abs_of_pos hk]
    exact (mul_le_mul_of_nonneg_left h hk.le).trans hk2
  refine ⟨_,hQ.scale k, ⟨aux _ _ hQ0, ?_⟩, Sᶜ,hS',k*ε,mul_pos hk he,?_⟩
  · intro x
    have hh := hQ' x
    rw [deriv_const_mul _ (hf.diff x)] at hh
    rw [deriv_const_mul _ (hQ.diff x)]
    exact aux _ _ hh
  · intro x hx
    apply (hq x (notMem_compl_iff.mp hx)).rescale (r := 1) (d := 0)
      one_ne_zero hk (by simp) hk1 (by simp)
    intro u _ _
    simp [err_scale hQ.diff]

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

/-- Insert one much shorter copy of a peak at a prescribed point.
Here mere differentiability of the old function at p suffices. -/
lemma special_step (hf : Nice f) (p : ℝ) (hb : 0 < b) (hb' : b < 1/100) (hr : 0 < r) :
    ∃ g, Nice g ∧ Close f g r ∧ ∃ c > (0:ℝ),
      Robust (10*b) (10*b) (10*b) c (err g p) := by
  obtain ⟨μ,c,F,C⟩ := cell_exists hb hb'
  obtain ⟨x,_,hx⟩ := exists_deriv_eq_slope F zero_lt_one
    C.diff.continuous.continuousOn C.diff.differentiableOn
  have hx' : deriv F x = 0 := by
    rw [hx,C.left 0 (by norm_num),C.right 1 (by norm_num)]
    norm_num
  have hit := (C.strong x (by linarith [C.pos])).2
  let k := min r b
  have hk : 0 < k := lt_min hr hb
  have hc : 0 < k*c/2 := half_pos (mul_pos hk C.margin)
  obtain ⟨δ,hδ,hsmall⟩ := Metric.continuousAt_iff.mp
    ((err_cont hf.diff p).continuousAt (x := 0)) (k*c/2) hc
  let d := min δ b
  have hd : 0 < d := lt_min hδ hb
  let l := p - d*x
  let W := fit F l d
  let J := fun y => k * (W y - W 0)
  have hJ (y : ℝ) : HasDerivAt J (k*deriv F ((y-l)/d)) y :=
    ((C.fit_has hd l y).sub_const (W 0)).const_mul k
  have nj : Nice J := by
    refine ⟨fun y => (hJ y).differentiableAt, univ,isOpen_univ,by simp,?_⟩
    rw [show deriv J = fun y => k*deriv F ((y-l)/d) from funext fun y => (hJ y).deriv]
    exact fun y _ => (C.smooth.comp ((continuous_id.sub continuous_const).div_const d)
      |>.const_mul k).continuousAt
  refine ⟨_, hf.add nj, ⟨?_,?_⟩, k*c/2, hc, ?_⟩
  · simpa [J] using hr.le
  · intro y
    rw [deriv_add (hf.diff y) (nj.diff y), add_sub_cancel_left, (hJ y).deriv, abs_mul, abs_of_pos hk]
    exact (mul_le_of_le_one_right hk.le (C.bound _)).trans (min_le_left _ _)
  apply hit.rescale (r := d) hd.ne' hk
    (by rw [abs_of_pos hd]; linarith [show d ≤ b from min_le_right _ _])
    (by linarith [show k ≤ b from min_le_right _ _]) (d := k*c/2) (by linarith)
  intro u hu hu'
  have h0 : (p-l)/d = x := by unfold l; field_simp; ring
  have h1 : (p+d*u-l)/d = x+u := by unfold l; field_simp; ring
  have hscale : err J p (d*u) = k*err F x u := by
    rw [err_eq _ _ (mul_ne_zero hd.ne' hu), err_eq _ _ hu, (hJ p).deriv]
    simp only [sec,J,W,fit,h0,h1]
    field_simp
    ring
  rw [err_add hf.diff nj.diff, hscale, add_sub_cancel_right]
  have hd' : d ≤ δ := min_le_left _ _
  have hdu : dist (d*u) 0 < δ := by
    rw [Real.dist_eq,sub_zero,abs_mul,abs_of_pos hd]
    nlinarith
  simpa [Real.dist_eq] using (hsmall hdu).le

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

def acc (n : ℕ) : ℝ := 10 * (wd n / 200)

lemma wd_lim : Tendsto wd atTop (𝓝 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)

structure Stage where
  fn : ℝ → ℝ
  nice : Nice fn
  cost : ℝ
  pos : 0 < cost
  list : ℕ → ℕ → ℝ

/-- Each pair of indices is visited arbitrarily late. -/
def Stage.target (A : Stage) (n : ℕ) : ℝ :=
  A.list n.unpair.1 n.unpair.2.unpair.1

structure Next (n : ℕ) (A B : Stage) : Prop where
  change : Close A.fn B.fn A.cost
  halve : B.cost ≤ A.cost/2
  old : ∀ i < n, B.list i = A.list i
  hits : ∀ x : ℝ, x ∉ range (B.list n) ∨ x = A.target n →
    Robust (acc n) (acc n) (acc n) (4*B.cost) (err B.fn x)

lemma advance (n : ℕ) (A : Stage) : ∃ B, Next n A B := by
  let b := wd n / 200
  have hb : 0 < b := by unfold b; exact div_pos (wd_pos n) (by norm_num)
  have hb' : b < 1/100 := by
    have hu := wd_anti (Nat.zero_le n)
    rw [show wd 0 = 1 by simp [wd]] at hu
    unfold b
    linarith
  have ha := half_pos A.pos
  obtain ⟨g,hg,hfg,c,hc,H⟩ := special_step A.nice (A.target n) hb hb' ha
  let d := min (A.cost/2) (c/4)
  have hd : 0 < d := lt_min ha (by positivity)
  have hd1 : d ≤ A.cost/2 := min_le_left _ _
  have hd2 : d ≤ c/4 := min_le_right _ _
  obtain ⟨F,hF,hgF,E,hE,m,hm,K⟩ := regular_step hg hb hb' hd
  obtain ⟨L,hL⟩ := countable_iff_exists_subset_range.mp hE
  let v := min d (min (m/4) (c/8))
  have hv : 0 < v := by unfold v; positivity
  have hvd : v ≤ d := min_le_left _ _
  have hvm : v ≤ m/4 ∧ v ≤ c/8 := le_min_iff.mp (min_le_right d _)
  let B : Stage := ⟨F,hF,v,hv,Function.update A.list n L⟩
  refine ⟨B,hfg.trans hgF (by linarith), hvd.trans hd1, ?_,?_⟩
  · intro i hi
    exact Function.update_of_ne hi.ne _ _
  · intro x hx
    change x ∉ range (Function.update A.list n L n) ∨ x = _ at hx
    rw [Function.update_self] at hx
    change Robust (10*b) (10*b) (10*b) (4*v) (err F x)
    rcases hx with hx|hx
    · exact (K x (fun h => hx (hL h))).widen le_rfl le_rfl (d := 0) (by linarith [hvm.1])
        (by intros; simp)
    · subst x
      exact H.widen le_rfl le_rfl (d := 2*d) (by linarith [hvm.2])
        (fun _ h _ => hgF.err hg.diff hF.diff _ h)

lemma stages : ∃ S : ℕ → Stage, ∀ n, Next n (S n) (S (n+1)) := by
  have zero : Nice (fun _ : ℝ => (0:ℝ)) :=
    ⟨differentiable_const 0, univ,isOpen_univ,by simp, by simp [continuousAt_const]⟩
  let start : Stage := ⟨_,zero,1,one_pos,fun _ _ => 0⟩
  choose step hstep using advance
  exact ⟨Nat.rec start step,fun n => hstep n _⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

variable {S : ℕ → Stage} (hS : ∀ n, Next n (S n) (S (n+1)))

lemma Close.bound (H : Close f g r) (hf : Differentiable ℝ f) (hg : Differentiable ℝ g)
    (x : ℝ) : |g x - f x| ≤ r * (1+|x|) := by
  by_cases hx : x = 0
  · simpa [hx] using H.val
  have hh := H.sec hf hg 0 hx
  simp only [Rough.sec,zero_add,← sub_div,abs_div] at hh
  rw [div_le_iff₀ (abs_pos.mpr hx)] at hh
  rw [mul_add, mul_one, add_comm]
  rw [sub_sub_sub_comm] at hh
  have h1 := abs_sub_le (g x-f x) (g 0-f 0) 0
  rw [sub_zero,sub_zero] at h1
  exact h1.trans (add_le_add hh H.val)

include hS

lemma cost_lim : Tendsto (fun n => (S n).cost) atTop (𝓝 0) := by
  have bound (n : ℕ) : (S n).cost ≤ (S 0).cost * wd n := by
    induction n with
    | zero => simp [wd]
    | succ n ih =>
      rw [show wd (n+1) = wd n * (1/2) by simp [wd, pow_succ]]
      linarith [(hS n).halve]
  exact squeeze_zero (fun n => (S n).pos.le) bound
    (by simpa using wd_lim.const_mul (S 0).cost)

lemma close_later {m n : ℕ} (hm : m ≤ n) :
    Close (S m).fn (S n).fn (2*(S m).cost) := by
  have h : Close (S m).fn (S n).fn (2*((S m).cost-(S n).cost)) := by
    induction n,hm using Nat.le_induction with
    | base => exact ⟨by simp,by simp⟩
    | succ n _ ih => exact ih.trans (hS n).change (by linarith [(hS n).halve])
  have hle : 2*((S m).cost-(S n).cost) ≤ 2*(S m).cost := by linarith [(S n).pos]
  exact ⟨h.val.trans hle,fun x => (h.slope x).trans hle⟩

/-- An enumeration, once entered, is never overwritten. -/
lemma listed {i n : ℕ} (hi : i < n) : (S n).list i = (S (i+1)).list i := by
  change i+1 ≤ n at hi
  induction n,hi using Nat.le_induction with
  | base => rfl
  | succ n hn ih => exact ((hS n).old i hn).trans ih

lemma frequent (x : ℝ) (m : ℕ) : ∃ n ≥ m,
    Robust (acc n) (acc n) (acc n) (4*(S (n+1)).cost) (err (S (n+1)).fn x) := by
  by_cases hx : ∃ i, x ∈ range ((S (i+1)).list i)
  · obtain ⟨i,j,hj⟩ := hx
    let n := Nat.pair i (Nat.pair j (m+i+1))
    have hn : m+i+1 ≤ n := (Nat.right_le_pair _ _).trans (Nat.right_le_pair _ _)
    refine ⟨n,by omega,(hS n).hits x (Or.inr ?_)⟩
    unfold Stage.target
    simp only [n,Nat.unpair_pair]
    rw [listed hS (i := i) (n := n) (by omega)]
    exact hj.symm
  · exact ⟨m,le_rfl,(hS m).hits x (Or.inl fun h => hx ⟨m,h⟩)⟩

end Rough
end


open Filter Topology Set MeasureTheory OMA.S_mo_350221

noncomputable section
namespace Rough

variable {f g : ℝ → ℝ} {p h e t a b c r : ℝ}

lemma scalar_limit {a r : ℕ → ℝ} (hr : Tendsto r atTop (𝓝 0))
    (hc : ∀ m n, m ≤ n → |a n - a m| ≤ r m) :
    ∃ x, Tendsto a atTop (𝓝 x) ∧ ∀ m, |x - a m| ≤ r m := by
  have h : CauchySeq a := by
    refine Metric.cauchySeq_iff'.mpr fun ε he => ?_
    obtain ⟨m,hm⟩ := (hr.eventually (gt_mem_nhds he)).exists
    exact ⟨m,fun n hn => by rw [Real.dist_eq]; exact (hc m n hn).trans_lt hm⟩
  obtain ⟨x,hx⟩ := cauchySeq_tendsto_of_complete h
  refine ⟨x,hx,fun m => le_of_tendsto (hx.sub_const (a m) |>.abs) ?_⟩
  exact (eventually_ge_atTop m).mono fun n hn => hc m n hn

/-- The errors of all secants persist at the limit, since the
derivatives converge uniformly and the values converge pointwise. -/
lemma stages_limit {S : ℕ → Stage} (hS : ∀ n, Next n (S n) (S (n+1))) :
    ∃ f, Differentiable ℝ f ∧ ∀ n, Close (S n).fn f (2*(S n).cost) := by
  have hc : Tendsto (fun n => 2*(S n).cost) atTop (𝓝 0) := by
    simpa using (cost_lim hS).const_mul 2
  have val (x : ℝ) : ∃ y, Tendsto (fun n => (S n).fn x) atTop (𝓝 y) ∧
      ∀ m, |y - (S m).fn x| ≤ 2*(S m).cost * (1+|x|) := by
    apply scalar_limit (by simpa using hc.mul_const (1+|x|))
    exact fun m n h => (close_later hS h).bound (S m).nice.diff (S n).nice.diff x
  have der (x : ℝ) : ∃ y, Tendsto (fun n => deriv (S n).fn x) atTop (𝓝 y) ∧
      ∀ m, |y - deriv (S m).fn x| ≤ 2*(S m).cost :=
    scalar_limit hc (fun _ _ h => (close_later hS h).slope x)
  choose f hf hF using val
  choose g _ hG using der
  have hu : TendstoUniformly (fun n => deriv (S n).fn) g atTop := by
    refine Metric.tendstoUniformly_iff.mpr fun ε he => ?_
    filter_upwards [hc.eventually (gt_mem_nhds he)] with n hn x
    rw [Real.dist_eq]
    exact (hG x n).trans_lt hn
  have H : ∀ x, HasDerivAt f (g x) x := hasDerivAt_of_tendstoUniformly hu
    (Eventually.of_forall fun n x => ((S n).nice.diff x).hasDerivAt) hf
  refine ⟨f,fun x => (H x).differentiableAt,fun m => ⟨by simpa using hF 0 m,?_⟩⟩
  intro x
  rw [(H x).deriv]
  exact hG x m

theorem build : ∃ f : ℝ → ℝ, Differentiable ℝ f ∧
    ∀ p ∈ Ioo (0:ℝ) 1, roughness f p = 1 := by
  obtain ⟨S,hS⟩ := stages
  obtain ⟨f,hf,ht⟩ := stages_limit hS
  refine ⟨f,hf,fun p hp => full_of_hit hf hp ?_⟩
  intro d hd
  have ha : Tendsto acc atTop (𝓝 0) := by
    unfold acc
    simpa using (wd_lim.div_const 200).const_mul 10
  obtain ⟨m,hm⟩ := eventually_atTop.1 (ha.eventually (gt_mem_nhds hd))
  obtain ⟨n,hn,H⟩ := frequent hS p m
  refine ⟨acc n,by unfold acc; have := wd_pos n; positivity,hm n hn,H _ ?_⟩
  intro u hu _
  exact ((ht (n+1)).err (S (n+1)).nice.diff hf p hu).trans (by linarith)

end Rough
end

theorem OMA.solution : type_of% @OMA.S_mo_350221.main := by
  obtain ⟨f,hf,h⟩ := Rough.build
  exact ⟨f,hf.differentiableOn,h⟩
