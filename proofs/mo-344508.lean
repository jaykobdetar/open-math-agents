import OMAStatements.S_mo_344508

/-!
# Equal mass lattice balls

At each step, center disjoint child balls on an increasingly fine lattice in
each parent. Giving the children equal mass identifies cylinder mass with the
s-power of diameter, and gives the upper bound immediately.

For the reverse bound, take the first level at which the paths hitting a set
split. In units of the parent diameter the set has diameter D at least 1/(4m).
Thickening the hit lattice points to unit cells and applying the Euclidean
isodiametric inequality bounds their proportion by ((mD + 2d)/(m - 2d))^d.
For 1/(4m) ≤ D ≤ 1 the d-th root is at most (1 + o(1)) D^(s/d), uniformly,
because s < d. Only this single level incurs any loss. Thus at sufficiently
small scales an arbitrary cover has cost at least 1/C for every prescribed C > 1.
-/

-- Brunn–Minkowski for compact sets. Reused from the isodiametric stability proof,
-- which credits @bdolan02 (mo-507252) for the Prékopa–Leindler argument.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/4ddae9a7d9f578bacbcf0740d5028b0dbf0acdda/proofs/mo-114369.lean#L24-L693 (via LTS Wiki)
namespace IsoRigidity

open MeasureTheory MeasureTheory.Measure Set Filter Topology Metric TopologicalSpace
open scoped ENNReal Pointwise NNReal Real

/-! ### Part 1: Helper for AntitoneOn measurability, 1D Brunn-Minkowski, Prekopa-Leindler -/

private lemma aestronglyMeasurable_of_antitoneOn_Ioo {f : ℝ → ℝ} {M : ℝ}
    (hf_nn : ∀ y ∈ Ioo (0 : ℝ) 1, 0 ≤ f y)
    (hf_le : ∀ y ∈ Ioo (0 : ℝ) 1, f y ≤ M)
    (hf_anti : AntitoneOn f (Ioo 0 1)) :
    AEStronglyMeasurable f (volume.restrict (Ioo (0 : ℝ) 1)) := by
  let g : ℝ → ℝ := fun y => if y ≤ 0 then max M 0 else if y < 1 then f y else 0
  have hg_anti : Antitone g := by
    intro x y hxy
    simp only [g]
    by_cases hx0 : x ≤ 0
    · rw [if_pos hx0]
      by_cases hy0 : y ≤ 0
      · rw [if_pos hy0]
      · rw [if_neg hy0]
        by_cases hy1 : y < 1
        · rw [if_pos hy1]
          exact (hf_le y ⟨lt_of_not_ge hy0, hy1⟩).trans (le_max_left _ _)
        · rw [if_neg hy1]; exact le_max_right _ _
    · rw [if_neg hx0]
      have hy0 : ¬y ≤ 0 := fun h => hx0 (hxy.trans h)
      rw [if_neg hy0]
      by_cases hx1 : x < 1
      · rw [if_pos hx1]
        by_cases hy1 : y < 1
        · rw [if_pos hy1]
          exact hf_anti ⟨lt_of_not_ge hx0, hx1⟩ ⟨lt_of_not_ge hy0, hy1⟩ hxy
        · rw [if_neg hy1]; exact hf_nn x ⟨lt_of_not_ge hx0, hx1⟩
      · rw [if_neg hx1]
        have hy1 : ¬y < 1 := fun h => hx1 (lt_of_le_of_lt hxy h)
        rw [if_neg hy1]
  have heq : EqOn g f (Ioo 0 1) := by
    intro y hy
    simp only [g, if_neg (not_le.mpr hy.1), if_pos hy.2]
  exact hg_anti.measurable.aestronglyMeasurable.congr
    ((ae_restrict_iff' measurableSet_Ioo).mpr (Eventually.of_forall fun y hy => heq hy))

private lemma volume_image_add_right (U : Set ℝ) (c : ℝ) :
    volume ((fun x => x + c) '' U) = volume U := by
  have h : (fun x => x + c) '' U = (fun x => x + (-c)) ⁻¹' U := by
    ext x
    constructor
    · rintro ⟨u, hu, rfl⟩; simpa using hu
    · intro hx; exact ⟨x + (-c), hx, by ring⟩
  rw [h, measure_preimage_add_right]

private lemma volume_image_add_left (c : ℝ) (V : Set ℝ) :
    volume ((fun y => c + y) '' V) = volume V := by
  have h : (fun y => c + y) '' V = (fun y => (-c) + y) ⁻¹' V := by
    ext x
    constructor
    · rintro ⟨v, hv, rfl⟩; simpa using hv
    · intro hx; exact ⟨(-c) + x, hx, by ring⟩
  rw [h, measure_preimage_add]

private lemma brunn_minkowski_1d {U V W : Set ℝ}
    (hV_meas : MeasurableSet V)
    (hU_ne : U.Nonempty) (hV_ne : V.Nonempty)
    (hU_bdd : Bornology.IsBounded U) (hV_bdd : Bornology.IsBounded V)
    (hsub : ∀ u ∈ U, ∀ v ∈ V, u + v ∈ W) :
    volume U + volume V ≤ volume W := by
  have hU_bddAbove : BddAbove U := hU_bdd.bddAbove
  have hV_bddBelow : BddBelow V := hV_bdd.bddBelow
  have hU_fin : volume U ≠ ⊤ := hU_bdd.measure_lt_top.ne
  have hV_fin : volume V ≠ ⊤ := hV_bdd.measure_lt_top.ne
  by_cases hW_top : volume W = ⊤
  · rw [hW_top]; exact le_top
  rw [← ENNReal.ofReal_toReal hU_fin, ← ENNReal.ofReal_toReal hV_fin,
    ← ENNReal.ofReal_toReal hW_top, ← ENNReal.ofReal_add ENNReal.toReal_nonneg ENNReal.toReal_nonneg]
  apply ENNReal.ofReal_le_ofReal
  apply le_of_forall_pos_le_add
  intro ε hε
  obtain ⟨u₀, hu₀, hlu⟩ := exists_lt_of_lt_csSup hU_ne (by linarith : sSup U - ε / 2 < sSup U)
  obtain ⟨v₀, hv₀, hrv⟩ := exists_lt_of_csInf_lt hV_ne (by linarith : sInf V < sInf V + ε / 2)
  set U' := (fun u => u + v₀) '' U
  set V' := (fun v => u₀ + v) '' V
  have hV'_meas : MeasurableSet V' := by
    have h : V' = (fun x => (-u₀) + x) ⁻¹' V := by
      ext x; constructor
      · rintro ⟨v, hv, rfl⟩; simpa using hv
      · intro hx; exact ⟨(-u₀) + x, hx, by ring⟩
    rw [h]
    exact hV_meas.preimage (measurable_const_add (-u₀))
  have hU'_sub : U' ⊆ W := by
    rintro _ ⟨u, hu, rfl⟩; exact hsub u hu v₀ hv₀
  have hV'_sub : V' ⊆ W := by
    rintro _ ⟨v, hv, rfl⟩; exact hsub u₀ hu₀ v hv
  have hinter_sub : U' ∩ V' ⊆ Icc (u₀ + sInf V) (sSup U + v₀) := by
    rintro x ⟨⟨u, hu, rfl⟩, ⟨v, hv, hxv⟩⟩
    have h1 : sInf V ≤ v := csInf_le hV_bddBelow hv
    have h2 : u ≤ sSup U := le_csSup hU_bddAbove hu
    constructor <;> linarith
  have hvol_U' : volume U' = volume U := volume_image_add_right U v₀
  have hvol_V' : volume V' = volume V := volume_image_add_left u₀ V
  have hvol_inter : volume (U' ∩ V') ≤ ENNReal.ofReal ε := by
    calc volume (U' ∩ V')
        ≤ volume (Icc (u₀ + sInf V) (sSup U + v₀)) := measure_mono hinter_sub
      _ = ENNReal.ofReal ((sSup U + v₀) - (u₀ + sInf V)) := Real.volume_Icc
      _ ≤ ENNReal.ofReal ε := ENNReal.ofReal_le_ofReal (by linarith)
  have hsum : volume U' + volume V' = volume (U' ∪ V') + volume (U' ∩ V') :=
    (measure_union_add_inter U' hV'_meas).symm
  have hle : volume U + volume V ≤ volume W + ENNReal.ofReal ε := by
    rw [← hvol_U', ← hvol_V', hsum]
    exact add_le_add (measure_mono (union_subset hU'_sub hV'_sub)) hvol_inter
  have hle' := ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨hW_top, ENNReal.ofReal_ne_top⟩) hle
  rw [ENNReal.toReal_add hU_fin hV_fin, ENNReal.toReal_add hW_top ENNReal.ofReal_ne_top,
    ENNReal.toReal_ofReal hε.le] at hle'
  exact hle'

private lemma prekopa_leindler_1d {lam B : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hB : 0 < B)
    {f g h : ℝ → ℝ}
    (hf_meas : Measurable f) (hg_meas : Measurable g)
    (hf_nn : ∀ x, 0 ≤ f x) (hg_nn : ∀ y, 0 ≤ g y) (hh_nn : ∀ z, 0 ≤ h z)
    (hf_bdd : ∃ M, ∀ x, f x ≤ M) (hg_bdd : ∃ M, ∀ y, g y ≤ M)
    (hf_supp : ∀ x, x ∉ Icc (-B) B → f x = 0) (hg_supp : ∀ y, y ∉ Icc (-B) B → g y = 0)
    (hh_int : Integrable h volume)
    (hcond : ∀ x y, f x ^ lam * g y ^ (1 - lam) ≤ h (lam * x + (1 - lam) * y)) :
    (∫ x, f x) ^ lam * (∫ y, g y) ^ (1 - lam) ≤ ∫ z, h z := by
  have h1lam : 0 < 1 - lam := sub_pos.mpr hlam1
  have hIcc_int : ∀ c : ℝ, Integrable ((Icc (-B) B).indicator (fun _ => c)) volume := fun c =>
    (integrable_indicator_iff measurableSet_Icc).mpr
      (integrableOn_const (hs := measure_Icc_lt_top.ne))
  have hf_int : Integrable f volume := by
    obtain ⟨Mf, hMf⟩ := hf_bdd
    refine Integrable.mono' (hIcc_int (max Mf 0)) hf_meas.aestronglyMeasurable ?_
    refine Eventually.of_forall fun x => ?_
    rw [Real.norm_of_nonneg (hf_nn x)]
    by_cases hx : x ∈ Icc (-B) B
    · rw [indicator_of_mem hx]; exact (hMf x).trans (le_max_left _ _)
    · rw [indicator_of_notMem hx, hf_supp x hx]
  have hg_int : Integrable g volume := by
    obtain ⟨Mg, hMg⟩ := hg_bdd
    refine Integrable.mono' (hIcc_int (max Mg 0)) hg_meas.aestronglyMeasurable ?_
    refine Eventually.of_forall fun y => ?_
    rw [Real.norm_of_nonneg (hg_nn y)]
    by_cases hy : y ∈ Icc (-B) B
    · rw [indicator_of_mem hy]; exact (hMg y).trans (le_max_left _ _)
    · rw [indicator_of_notMem hy, hg_supp y hy]
  have hIf_nn : 0 ≤ ∫ x, f x := integral_nonneg hf_nn
  have hIg_nn : 0 ≤ ∫ y, g y := integral_nonneg hg_nn
  have hIh_nn : 0 ≤ ∫ z, h z := integral_nonneg hh_nn
  by_cases hIf0 : ∫ x, f x = 0
  · rw [hIf0, Real.zero_rpow hlam0.ne', zero_mul]; exact hIh_nn
  by_cases hIg0 : ∫ y, g y = 0
  · rw [hIg0, Real.zero_rpow h1lam.ne', mul_zero]; exact hIh_nn
  have hIf_pos : 0 < ∫ x, f x := lt_of_le_of_ne hIf_nn (Ne.symm hIf0)
  have hIg_pos : 0 < ∫ y, g y := lt_of_le_of_ne hIg_nn (Ne.symm hIg0)
  set Mf := sSup (range f)
  set Mg := sSup (range g)
  have hf_bddR : BddAbove (range f) := by
    obtain ⟨M, hM⟩ := hf_bdd; exact ⟨M, by rintro _ ⟨x, rfl⟩; exact hM x⟩
  have hg_bddR : BddAbove (range g) := by
    obtain ⟨M, hM⟩ := hg_bdd; exact ⟨M, by rintro _ ⟨y, rfl⟩; exact hM y⟩
  have hMf_ge : ∀ x, f x ≤ Mf := fun x => le_csSup hf_bddR ⟨x, rfl⟩
  have hMg_ge : ∀ y, g y ≤ Mg := fun y => le_csSup hg_bddR ⟨y, rfl⟩
  have hMf_pos : 0 < Mf := by
    by_contra hle; push Not at hle
    have h0 : ∀ x, f x = 0 := fun x => le_antisymm ((hMf_ge x).trans hle) (hf_nn x)
    simp [h0] at hIf_pos
  have hMg_pos : 0 < Mg := by
    by_contra hle; push Not at hle
    have h0 : ∀ y, g y = 0 := fun y => le_antisymm ((hMg_ge y).trans hle) (hg_nn y)
    simp [h0] at hIg_pos
  set Mh := Mf ^ lam * Mg ^ (1 - lam)
  have hMh_pos : 0 < Mh := mul_pos (Real.rpow_pos_of_pos hMf_pos _) (Real.rpow_pos_of_pos hMg_pos _)
  set f' := fun x => f x / Mf
  set g' := fun y => g y / Mg
  set h' := fun z => h z / Mh
  have hf'_int : Integrable f' volume := hf_int.div_const Mf
  have hg'_int : Integrable g' volume := hg_int.div_const Mg
  have hh'_int : Integrable h' volume := hh_int.div_const Mh
  have h_ptwise : ∀ t ∈ Ioo (0 : ℝ) 1,
      lam * volume.real {x | t < f' x} + (1 - lam) * volume.real {y | t < g' y} ≤
        volume.real {z | t < h' z} := by
    intro t ⟨ht0, ht1⟩
    set A := {x | t < f' x}
    set Bset := {y | t < g' y}
    set Cset := {z | t < h' z}
    have hA_ne : A.Nonempty := by
      have hlt : t * Mf < Mf := by nlinarith
      obtain ⟨_, ⟨x, rfl⟩, hx⟩ := exists_lt_of_lt_csSup (range_nonempty f) hlt
      exact ⟨x, (lt_div_iff₀ hMf_pos).mpr hx⟩
    have hB_ne : Bset.Nonempty := by
      have hlt : t * Mg < Mg := by nlinarith
      obtain ⟨_, ⟨y, rfl⟩, hy⟩ := exists_lt_of_lt_csSup (range_nonempty g) hlt
      exact ⟨y, (lt_div_iff₀ hMg_pos).mpr hy⟩
    have hA_sub : A ⊆ Icc (-B) B := by
      intro x hx
      by_contra hnx
      have hfx : f x = 0 := hf_supp x hnx
      simp only [A, f', mem_ofPred_eq, hfx, zero_div] at hx
      linarith
    have hB_sub : Bset ⊆ Icc (-B) B := by
      intro y hy
      by_contra hny
      have hgy : g y = 0 := hg_supp y hny
      simp only [Bset, g', mem_ofPred_eq, hgy, zero_div] at hy
      linarith
    have hA_bdd : Bornology.IsBounded A := (Metric.isBounded_Icc (-B) B).subset hA_sub
    have hB_bdd : Bornology.IsBounded Bset := (Metric.isBounded_Icc (-B) B).subset hB_sub
    have hB_meas : MeasurableSet Bset := measurableSet_lt measurable_const (hg_meas.div_const Mg)
    have hU_ne : (lam • A).Nonempty := hA_ne.smul_set
    have hV_ne : ((1 - lam) • Bset).Nonempty := hB_ne.smul_set
    have hU_bdd : Bornology.IsBounded (lam • A) := by
      refine (Metric.isBounded_Icc (-(lam * B)) (lam * B)).subset ?_
      rintro _ ⟨x, hx, rfl⟩
      have hxb := hA_sub hx
      simp only [smul_eq_mul, mem_Icc]
      constructor <;> nlinarith [hxb.1, hxb.2]
    have hV_bdd : Bornology.IsBounded ((1 - lam) • Bset) := by
      refine (Metric.isBounded_Icc (-((1 - lam) * B)) ((1 - lam) * B)).subset ?_
      rintro _ ⟨y, hy, rfl⟩
      have hyb := hB_sub hy
      simp only [smul_eq_mul, mem_Icc]
      constructor <;> nlinarith [hyb.1, hyb.2]
    have hV_meas : MeasurableSet ((1 - lam) • Bset) := by
      have h : (1 - lam) • Bset = (fun z => (1 - lam)⁻¹ * z) ⁻¹' Bset := by
        ext z; constructor
        · rintro ⟨y, hy, rfl⟩; simp [smul_eq_mul, h1lam.ne', hy]
        · intro hz; exact ⟨(1 - lam)⁻¹ * z, hz, by simp [smul_eq_mul, h1lam.ne']⟩
      rw [h]
      exact hB_meas.preimage (measurable_const_mul _)
    have hsub : ∀ u ∈ lam • A, ∀ v ∈ (1 - lam) • Bset, u + v ∈ Cset := by
      rintro _ ⟨x, hx, rfl⟩ _ ⟨y, hy, rfl⟩
      simp only [Cset, h', mem_ofPred_eq, smul_eq_mul]
      rw [lt_div_iff₀ hMh_pos]
      have hx' : t * Mf < f x := (lt_div_iff₀ hMf_pos).mp hx
      have hy' : t * Mg < g y := (lt_div_iff₀ hMg_pos).mp hy
      have h1 : (t * Mf) ^ lam < f x ^ lam :=
        Real.rpow_lt_rpow (mul_nonneg ht0.le hMf_pos.le) hx' hlam0
      have h2 : (t * Mg) ^ (1 - lam) < g y ^ (1 - lam) :=
        Real.rpow_lt_rpow (mul_nonneg ht0.le hMg_pos.le) hy' h1lam
      have hprod : (t * Mf) ^ lam * (t * Mg) ^ (1 - lam) < f x ^ lam * g y ^ (1 - lam) :=
        mul_lt_mul'' h1 h2 (Real.rpow_nonneg (mul_nonneg ht0.le hMf_pos.le) _)
          (Real.rpow_nonneg (mul_nonneg ht0.le hMg_pos.le) _)
      have hpow : (t * Mf) ^ lam * (t * Mg) ^ (1 - lam) = t * Mh := by
        rw [Real.mul_rpow ht0.le hMf_pos.le, Real.mul_rpow ht0.le hMg_pos.le]
        have htl : t ^ lam * t ^ (1 - lam) = t := by
          rw [← Real.rpow_add ht0, add_sub_cancel, Real.rpow_one]
        calc t ^ lam * Mf ^ lam * (t ^ (1 - lam) * Mg ^ (1 - lam))
            = (t ^ lam * t ^ (1 - lam)) * (Mf ^ lam * Mg ^ (1 - lam)) := by ring
          _ = t * Mh := by rw [htl]
      rw [hpow] at hprod
      exact hprod.trans_le (hcond x y)
    have hbm := brunn_minkowski_1d hV_meas hU_ne hV_ne hU_bdd hV_bdd hsub
    have hvol_U : volume (lam • A) = ENNReal.ofReal lam * volume A := by
      rw [Measure.addHaar_smul, Module.finrank_self, pow_one, abs_of_pos hlam0]
    have hvol_V : volume ((1 - lam) • Bset) = ENNReal.ofReal (1 - lam) * volume Bset := by
      rw [Measure.addHaar_smul, Module.finrank_self, pow_one, abs_of_pos h1lam]
    have hC_fin : volume Cset ≠ ⊤ := (hh'_int.measure_gt_lt_top ht0).ne
    have hA_fin : volume A ≠ ⊤ := hA_bdd.measure_lt_top.ne
    have hB_fin : volume Bset ≠ ⊤ := hB_bdd.measure_lt_top.ne
    rw [hvol_U, hvol_V] at hbm
    have hbm' := ENNReal.toReal_mono hC_fin hbm
    rw [ENNReal.toReal_add (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hA_fin)
        (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hB_fin),
      ENNReal.toReal_mul, ENNReal.toReal_mul,
      ENNReal.toReal_ofReal hlam0.le, ENNReal.toReal_ofReal h1lam.le] at hbm'
    exact hbm'
  have hlayer_f' : ∫ x, f' x = ∫ t in Ioo (0 : ℝ) 1, volume.real {x | t < f' x} := by
    rw [hf'_int.integral_eq_integral_meas_lt (Eventually.of_forall fun x => div_nonneg (hf_nn x) hMf_pos.le)]
    exact setIntegral_eq_of_subset_of_ae_sdiff_eq_zero measurableSet_Ioi.nullMeasurableSet
      Ioo_subset_Ioi_self (Eventually.of_forall fun t ht => by
        have ht1 : 1 ≤ t := by by_contra hlt; push Not at hlt; exact ht.2 ⟨ht.1, hlt⟩
        have hemp : {x | t < f' x} = ∅ := by
          ext x; simp only [mem_ofPred_eq, mem_empty_iff_false, iff_false, not_lt]
          exact ((div_le_one hMf_pos).mpr (hMf_ge x)).trans ht1
        simp [hemp])
  have hlayer_g' : ∫ y, g' y = ∫ t in Ioo (0 : ℝ) 1, volume.real {y | t < g' y} := by
    rw [hg'_int.integral_eq_integral_meas_lt (Eventually.of_forall fun y => div_nonneg (hg_nn y) hMg_pos.le)]
    exact setIntegral_eq_of_subset_of_ae_sdiff_eq_zero measurableSet_Ioi.nullMeasurableSet
      Ioo_subset_Ioi_self (Eventually.of_forall fun t ht => by
        have ht1 : 1 ≤ t := by by_contra hlt; push Not at hlt; exact ht.2 ⟨ht.1, hlt⟩
        have hemp : {y | t < g' y} = ∅ := by
          ext y; simp only [mem_ofPred_eq, mem_empty_iff_false, iff_false, not_lt]
          exact ((div_le_one hMg_pos).mpr (hMg_ge y)).trans ht1
        simp [hemp])
  have hA_le2B : ∀ t ∈ Ioo (0 : ℝ) 1, volume.real {x | t < f' x} ≤ 2 * B := by
    intro t ht
    have hsub : {x | t < f' x} ⊆ Icc (-B) B := by
      intro x hx; by_contra hnx
      simp only [mem_ofPred_eq, f', hf_supp x hnx, zero_div] at hx; linarith [ht.1]
    have hm : volume {x | t < f' x} ≤ ENNReal.ofReal (2 * B) := by
      calc volume {x | t < f' x} ≤ volume (Icc (-B) B) := measure_mono hsub
        _ = ENNReal.ofReal (B - (-B)) := Real.volume_Icc
        _ = ENNReal.ofReal (2 * B) := by ring_nf
    have hm' := ENNReal.toReal_mono ENNReal.ofReal_ne_top hm
    rw [ENNReal.toReal_ofReal (by linarith : (0 : ℝ) ≤ 2 * B)] at hm'
    exact hm'
  have hB_le2B : ∀ t ∈ Ioo (0 : ℝ) 1, volume.real {y | t < g' y} ≤ 2 * B := by
    intro t ht
    have hsub : {y | t < g' y} ⊆ Icc (-B) B := by
      intro y hy; by_contra hny
      simp only [mem_ofPred_eq, g', hg_supp y hny, zero_div] at hy; linarith [ht.1]
    have hm : volume {y | t < g' y} ≤ ENNReal.ofReal (2 * B) := by
      calc volume {y | t < g' y} ≤ volume (Icc (-B) B) := measure_mono hsub
        _ = ENNReal.ofReal (B - (-B)) := Real.volume_Icc
        _ = ENNReal.ofReal (2 * B) := by ring_nf
    have hm' := ENNReal.toReal_mono ENNReal.ofReal_ne_top hm
    rw [ENNReal.toReal_ofReal (by linarith : (0 : ℝ) ≤ 2 * B)] at hm'
    exact hm'
  have hint_A : IntegrableOn (fun t => volume.real {x | t < f' x}) (Ioo (0 : ℝ) 1) volume := by
    have hantiOn : AntitoneOn (fun t : ℝ => volume.real {x | t < f' x}) (Ioo 0 1) := by
      intro t₁ ht₁ t₂ _ hle
      exact ENNReal.toReal_mono (hf'_int.measure_gt_lt_top ht₁.1).ne
        (measure_mono fun x hx => lt_of_le_of_lt hle hx)
    refine Integrable.mono' (g := fun _ => 2 * B) (integrableOn_const (by simp))
      (aestronglyMeasurable_of_antitoneOn_Ioo (fun _ _ => measureReal_nonneg) hA_le2B hantiOn) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with t ht
    rw [Real.norm_of_nonneg measureReal_nonneg]
    exact hA_le2B t ht
  have hint_B : IntegrableOn (fun t => volume.real {y | t < g' y}) (Ioo (0 : ℝ) 1) volume := by
    have hantiOn : AntitoneOn (fun t : ℝ => volume.real {y | t < g' y}) (Ioo 0 1) := by
      intro t₁ ht₁ t₂ _ hle
      exact ENNReal.toReal_mono (hg'_int.measure_gt_lt_top ht₁.1).ne
        (measure_mono fun y hy => lt_of_le_of_lt hle hy)
    refine Integrable.mono' (g := fun _ => 2 * B) (integrableOn_const (by simp))
      (aestronglyMeasurable_of_antitoneOn_Ioo (fun _ _ => measureReal_nonneg) hB_le2B hantiOn) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with t ht
    rw [Real.norm_of_nonneg measureReal_nonneg]
    exact hB_le2B t ht
  have hint_C_Ioi : IntegrableOn (fun t => volume.real {z | t < h' z}) (Ioi (0 : ℝ)) volume := by
    have hC_meas : AEStronglyMeasurable (fun t : ℝ => volume.real {z | t < h' z})
        (volume.restrict (Ioi (0 : ℝ))) := by
      have hm_enn : Measurable (fun t : ℝ => volume {z | t < h' z}) :=
        (show Antitone (fun t : ℝ => volume {z | t < h' z}) from
          fun t₁ t₂ hle => measure_mono fun z hz => lt_of_le_of_lt hle hz).measurable
      exact hm_enn.ennreal_toReal.aestronglyMeasurable
    refine ⟨hC_meas, ?_⟩
    rw [hasFiniteIntegral_iff_norm]
    have hkey := lintegral_eq_lintegral_meas_lt volume
      (Eventually.of_forall fun z => div_nonneg (hh_nn z) hMh_pos.le) hh'_int.aemeasurable
    have hlt : ∫⁻ t in Ioi (0 : ℝ), volume {z | t < h' z} < ⊤ := by
      rw [← hkey]; exact hh'_int.lintegral_lt_top
    refine lt_of_le_of_lt (lintegral_mono_ae ?_) hlt
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    rw [Real.norm_of_nonneg measureReal_nonneg, Measure.real,
      ENNReal.ofReal_toReal (hh'_int.measure_gt_lt_top ht).ne]
  have hint_C : IntegrableOn (fun t => volume.real {z | t < h' z}) (Ioo (0 : ℝ) 1) volume :=
    hint_C_Ioi.mono_set Ioo_subset_Ioi_self
  have hcomb : lam * (∫ x, f' x) + (1 - lam) * (∫ y, g' y) ≤ ∫ z, h' z := by
    rw [hlayer_f', hlayer_g',
      hh'_int.integral_eq_integral_meas_lt
        (Eventually.of_forall fun z => div_nonneg (hh_nn z) hMh_pos.le)]
    calc lam * (∫ t in Ioo (0 : ℝ) 1, volume.real {x | t < f' x}) +
          (1 - lam) * (∫ t in Ioo (0 : ℝ) 1, volume.real {y | t < g' y})
        = ∫ t in Ioo (0 : ℝ) 1,
            (lam * volume.real {x | t < f' x} + (1 - lam) * volume.real {y | t < g' y}) := by
          rw [integral_add (hint_A.const_mul lam) (hint_B.const_mul (1 - lam)),
            integral_const_mul, integral_const_mul]
      _ ≤ ∫ t in Ioo (0 : ℝ) 1, volume.real {z | t < h' z} := by
          refine setIntegral_mono_on ((hint_A.const_mul lam).add (hint_B.const_mul (1 - lam)))
            hint_C measurableSet_Ioo h_ptwise
      _ ≤ ∫ t in Ioi (0 : ℝ), volume.real {z | t < h' z} := by
          refine setIntegral_mono_set hint_C_Ioi (Eventually.of_forall fun _ => measureReal_nonneg)
            Ioo_subset_Ioi_self.eventuallyLE
  have hamgm : (∫ x, f' x) ^ lam * (∫ y, g' y) ^ (1 - lam) ≤
      lam * (∫ x, f' x) + (1 - lam) * (∫ y, g' y) :=
    Real.geom_mean_le_arith_mean2_weighted hlam0.le h1lam.le
      (integral_nonneg fun x => div_nonneg (hf_nn x) hMf_pos.le)
      (integral_nonneg fun y => div_nonneg (hg_nn y) hMg_pos.le)
      (add_sub_cancel lam 1)
  have hnorm : (∫ x, f' x) ^ lam * (∫ y, g' y) ^ (1 - lam) ≤ ∫ z, h' z :=
    hamgm.trans hcomb
  have hf'_eq : ∫ x, f' x = (∫ x, f x) / Mf := integral_div Mf f
  have hg'_eq : ∫ y, g' y = (∫ y, g y) / Mg := integral_div Mg g
  have hh'_eq : ∫ z, h' z = (∫ z, h z) / Mh := integral_div Mh h
  rw [hf'_eq, hg'_eq, hh'_eq, Real.div_rpow hIf_nn hMf_pos.le,
    Real.div_rpow hIg_nn hMg_pos.le, div_mul_div_comm] at hnorm
  exact (div_le_div_iff_of_pos_right hMh_pos).mp hnorm

private lemma prekopa_leindler_fin :
    ∀ (n : ℕ) {lam B M : ℝ}, 0 < lam → lam < 1 → 0 < B → 0 ≤ M →
      ∀ {f g h : (Fin n → ℝ) → ℝ},
        Measurable f → Measurable g → Measurable h →
        (∀ x, 0 ≤ f x) → (∀ y, 0 ≤ g y) → (∀ z, 0 ≤ h z) →
        (∀ x, f x ≤ M) → (∀ y, g y ≤ M) → (∀ z, h z ≤ M) →
        (∀ x, x ∉ Set.pi univ (fun _ => Icc (-B) B) → f x = 0) →
        (∀ y, y ∉ Set.pi univ (fun _ => Icc (-B) B) → g y = 0) →
        (∀ z, z ∉ Set.pi univ (fun _ => Icc (-B) B) → h z = 0) →
        (∀ x y, f x ^ lam * g y ^ (1 - lam) ≤ h (lam • x + (1 - lam) • y)) →
        (∫ x, f x) ^ lam * (∫ y, g y) ^ (1 - lam) ≤ ∫ z, h z := by
  intro n
  induction n with
  | zero =>
    intro lam B M _ _ _ _ f g h _ _ _ _ _ _ _ _ _ _ _ _ hcond
    have hvol : (volume : Measure (Fin 0 → ℝ)) = Measure.dirac default :=
      Measure.volume_pi_eq_dirac default
    rw [hvol, integral_dirac, integral_dirac, integral_dirac]
    have h0 : lam • (default : Fin 0 → ℝ) + (1 - lam) • default = default := Subsingleton.elim _ _
    have hc := hcond default default
    rwa [h0] at hc
  | succ n ih =>
    intro lam B M hlam0 hlam1 hB hM f g h hf_m hg_m hh_m hf_nn hg_nn hh_nn
      hf_le hg_le hh_le hf_s hg_s hh_s hcond
    set e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0
    have he_mp : MeasurePreserving e volume (volume.prod volume) :=
      volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0
    have he_symm_mp : MeasurePreserving e.symm (volume.prod volume) volume := he_mp.symm
    have hcons : ∀ t (x' : Fin n → ℝ), e.symm (t, x') = Fin.cons t x' := by
      intro t x'; ext k; refine Fin.cases ?_ ?_ k <;> simp [e]
    have hlin : ∀ t s (x' y' : Fin n → ℝ),
        lam • Fin.cons t x' + (1 - lam) • Fin.cons s y' =
          Fin.cons (lam * t + (1 - lam) * s) (lam • x' + (1 - lam) • y') := by
      intro t s x' y'
      ext k
      refine Fin.cases ?_ ?_ k
      · simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      · intro j; simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have hbox_meas : MeasurableSet (Set.pi univ (fun _ : Fin n => Icc (-B) B)) :=
      MeasurableSet.univ_pi fun _ => measurableSet_Icc
    have hbox_fin : volume (Set.pi univ (fun _ : Fin n => Icc (-B) B)) < ⊤ := by
      rw [volume_pi_pi]
      exact ENNReal.prod_lt_top fun _ _ => measure_Icc_lt_top
    have hbox_int : ∀ (φ : (Fin (n + 1) → ℝ) → ℝ), Measurable φ → (∀ x, 0 ≤ φ x) →
        (∀ x, φ x ≤ M) → (∀ x, x ∉ Set.pi univ (fun _ => Icc (-B) B) → φ x = 0) →
        Integrable (fun p : ℝ × (Fin n → ℝ) => φ (Fin.cons p.1 p.2)) (volume.prod volume) := by
      intro φ hφm hφnn hφle hφs
      have hprod_fin : (volume.prod volume) (Icc (-B) B ×ˢ Set.pi univ (fun _ : Fin n => Icc (-B) B)) ≠ ⊤ := by
        rw [Measure.prod_prod]
        exact ENNReal.mul_ne_top measure_Icc_lt_top.ne hbox_fin.ne
      have hdom : Integrable
          ((Icc (-B) B ×ˢ Set.pi univ (fun _ : Fin n => Icc (-B) B)).indicator (fun _ => M))
          (volume.prod volume) :=
        (integrable_indicator_iff (measurableSet_Icc.prod hbox_meas)).mpr
          (integrableOn_const (hs := hprod_fin))
      have hmeas_c : Measurable (fun p : ℝ × (Fin n → ℝ) => φ (Fin.cons p.1 p.2)) := by
        have : (fun p : ℝ × (Fin n → ℝ) => φ (Fin.cons p.1 p.2)) = φ ∘ e.symm := by
          funext p; exact congrArg φ (hcons p.1 p.2).symm
        rw [this]; exact hφm.comp e.symm.measurable
      refine Integrable.mono' hdom hmeas_c.aestronglyMeasurable ?_
      refine Eventually.of_forall fun p => ?_
      rw [Real.norm_of_nonneg (hφnn _)]
      by_cases hp : p ∈ Icc (-B) B ×ˢ Set.pi univ (fun _ => Icc (-B) B)
      · rw [indicator_of_mem hp]; exact hφle _
      · rw [indicator_of_notMem hp]
        have hnc : Fin.cons p.1 p.2 ∉ Set.pi univ (fun _ => Icc (-B) B) := by
          intro hc; apply hp
          exact ⟨by simpa using hc 0 (mem_univ 0), fun j _ => by simpa using hc j.succ (mem_univ _)⟩
        rw [hφs _ hnc]
    have hf_prod_int := hbox_int f hf_m hf_nn hf_le hf_s
    have hg_prod_int := hbox_int g hg_m hg_nn hg_le hg_s
    have hh_prod_int := hbox_int h hh_m hh_nn hh_le hh_s
    set F := fun t : ℝ => ∫ x' : Fin n → ℝ, f (Fin.cons t x')
    set G := fun s : ℝ => ∫ y' : Fin n → ℝ, g (Fin.cons s y')
    set H := fun u : ℝ => ∫ z' : Fin n → ℝ, h (Fin.cons u z')
    have hM_bound : ∀ (φ : (Fin (n + 1) → ℝ) → ℝ), Measurable φ → (∀ x, 0 ≤ φ x) →
        (∀ x, φ x ≤ M) → (∀ x, x ∉ Set.pi univ (fun _ => Icc (-B) B) → φ x = 0) →
        ∀ t, ∫ x' : Fin n → ℝ, φ (Fin.cons t x') ≤ M * (2 * B) ^ n := by
      intro φ hφm hφnn hφle hφs t
      have hsub_le : ∀ x', φ (Fin.cons t x') ≤
          (Set.pi univ (fun _ : Fin n => Icc (-B) B)).indicator (fun _ => M) x' := by
        intro x'
        by_cases hx' : x' ∈ Set.pi univ (fun _ => Icc (-B) B)
        · rw [indicator_of_mem hx']; exact hφle _
        · rw [indicator_of_notMem hx']
          have hnc : Fin.cons t x' ∉ Set.pi univ (fun _ => Icc (-B) B) := by
            intro hc; apply hx'; intro j _; simpa using hc j.succ (mem_univ _)
          rw [hφs _ hnc]
      have hint_ind : Integrable
          ((Set.pi univ (fun _ : Fin n => Icc (-B) B)).indicator (fun _ => M)) volume :=
        (integrable_indicator_iff hbox_meas).mpr (integrableOn_const (hs := hbox_fin.ne))
      have hmeas_sl : Measurable (fun x' : Fin n → ℝ => φ (Fin.cons t x')) := by
        have : (fun x' : Fin n → ℝ => φ (Fin.cons t x')) =
            (φ ∘ e.symm) ∘ (fun x' => (t, x')) := by
          funext x'; exact congrArg φ (hcons t x').symm
        rw [this]; exact (hφm.comp e.symm.measurable).comp measurable_prodMk_left
      have hint_slice : Integrable (fun x' => φ (Fin.cons t x')) volume :=
        hint_ind.mono' hmeas_sl.aestronglyMeasurable
          (Eventually.of_forall fun x' => by rw [Real.norm_of_nonneg (hφnn _)]; exact hsub_le x')
      calc ∫ x', φ (Fin.cons t x')
          ≤ ∫ x', (Set.pi univ (fun _ : Fin n => Icc (-B) B)).indicator (fun _ => M) x' :=
            integral_mono hint_slice hint_ind hsub_le
        _ = (volume (Set.pi univ (fun _ : Fin n => Icc (-B) B))).toReal * M := by
            rw [integral_indicator hbox_meas, setIntegral_const, smul_eq_mul, Measure.real]
        _ = M * (2 * B) ^ n := by
            rw [volume_pi_pi, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
            simp only [Real.volume_Icc, sub_neg_eq_add, ← two_mul,
              ENNReal.toReal_pow, ENNReal.toReal_ofReal (by linarith : (0 : ℝ) ≤ 2 * B)]
            ring
    have hsupp_slice : ∀ (φ : (Fin (n + 1) → ℝ) → ℝ),
        (∀ x, x ∉ Set.pi univ (fun _ => Icc (-B) B) → φ x = 0) →
        ∀ t, t ∉ Icc (-B) B → ∫ x' : Fin n → ℝ, φ (Fin.cons t x') = 0 := by
      intro φ hφs t ht
      have h0 : ∀ x' : Fin n → ℝ, φ (Fin.cons t x') = 0 := fun x' =>
        hφs _ fun hc => ht (by simpa using hc 0 (mem_univ 0))
      simp [h0]
    have hF_m : Measurable F := by
      have : F = fun t => ∫ x', (f ∘ e.symm) (t, x') := by
        funext t
        exact integral_congr_ae (Eventually.of_forall fun x' => congrArg f (hcons t x').symm)
      rw [this]
      exact (hf_m.comp e.symm.measurable).stronglyMeasurable.integral_prod_right'.measurable
    have hG_m : Measurable G := by
      have : G = fun s => ∫ y', (g ∘ e.symm) (s, y') := by
        funext s
        exact integral_congr_ae (Eventually.of_forall fun y' => congrArg g (hcons s y').symm)
      rw [this]
      exact (hg_m.comp e.symm.measurable).stronglyMeasurable.integral_prod_right'.measurable
    have hcond1 : ∀ t s, F t ^ lam * G s ^ (1 - lam) ≤ H (lam * t + (1 - lam) * s) := by
      intro t s
      have hm_sl : ∀ (φ : (Fin (n + 1) → ℝ) → ℝ), Measurable φ →
          ∀ r, Measurable (fun x' : Fin n → ℝ => φ (Fin.cons r x')) := by
        intro φ hφm r
        have : (fun x' : Fin n → ℝ => φ (Fin.cons r x')) =
            (φ ∘ e.symm) ∘ (fun x' => (r, x')) := by
          funext x'; exact congrArg φ (hcons r x').symm
        rw [this]; exact (hφm.comp e.symm.measurable).comp measurable_prodMk_left
      refine ih hlam0 hlam1 hB hM (hm_sl f hf_m t) (hm_sl g hg_m s)
        (hm_sl h hh_m (lam * t + (1 - lam) * s))
        (fun x' => hf_nn _) (fun y' => hg_nn _) (fun z' => hh_nn _)
        (fun x' => hf_le _) (fun y' => hg_le _) (fun z' => hh_le _)
        (fun x' hx' => hf_s _ fun hc => hx' fun j _ => by simpa using hc j.succ (mem_univ _))
        (fun y' hy' => hg_s _ fun hc => hy' fun j _ => by simpa using hc j.succ (mem_univ _))
        (fun z' hz' => hh_s _ fun hc => hz' fun j _ => by simpa using hc j.succ (mem_univ _))
        (fun x' y' => ?_)
      rw [← hlin]
      exact hcond (Fin.cons t x') (Fin.cons s y')
    have h1d := prekopa_leindler_1d hlam0 hlam1 hB hF_m hG_m
      (fun t => integral_nonneg fun x' => hf_nn _)
      (fun s => integral_nonneg fun y' => hg_nn _)
      (fun u => integral_nonneg fun z' => hh_nn _)
      ⟨M * (2 * B) ^ n, hM_bound f hf_m hf_nn hf_le hf_s⟩
      ⟨M * (2 * B) ^ n, hM_bound g hg_m hg_nn hg_le hg_s⟩
      (hsupp_slice f hf_s) (hsupp_slice g hg_s)
      hh_prod_int.integral_prod_left hcond1
    have hIf : ∫ x, f x = ∫ t, F t := by
      rw [← he_symm_mp.integral_comp' (g := f)]
      have hcon : (fun p : ℝ × (Fin n → ℝ) => f (e.symm p)) =
          fun p => f (Fin.cons p.1 p.2) := by
        funext p; exact congrArg f (hcons p.1 p.2)
      rw [hcon, integral_prod _ hf_prod_int]
    have hIg : ∫ y, g y = ∫ s, G s := by
      rw [← he_symm_mp.integral_comp' (g := g)]
      have hcon : (fun p : ℝ × (Fin n → ℝ) => g (e.symm p)) =
          fun p => g (Fin.cons p.1 p.2) := by
        funext p; exact congrArg g (hcons p.1 p.2)
      rw [hcon, integral_prod _ hg_prod_int]
    have hIh : ∫ z, h z = ∫ u, H u := by
      rw [← he_symm_mp.integral_comp' (g := h)]
      have hcon : (fun p : ℝ × (Fin n → ℝ) => h (e.symm p)) =
          fun p => h (Fin.cons p.1 p.2) := by
        funext p; exact congrArg h (hcons p.1 p.2)
      rw [hcon, integral_prod _ hh_prod_int]
    rw [hIf, hIg, hIh]
    exact h1d

private lemma brunn_minkowski_pi {ι : Type*} [Fintype ι] {lam B : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hB : 0 < B)
    {A Bset D : Set (ι → ℝ)}
    (hA_meas : MeasurableSet A) (hB_meas : MeasurableSet Bset) (hD_meas : MeasurableSet D)
    (hA_sub : A ⊆ Set.pi univ (fun _ => Icc (-B) B))
    (hB_sub : Bset ⊆ Set.pi univ (fun _ => Icc (-B) B))
    (hD_sub : D ⊆ Set.pi univ (fun _ => Icc (-B) B))
    (hcond : ∀ x ∈ A, ∀ y ∈ Bset, lam • x + (1 - lam) • y ∈ D) :
    volume.real A ^ lam * volume.real Bset ^ (1 - lam) ≤ volume.real D := by
  let σ : Fin (Fintype.card ι) ≃ ι := (Fintype.equivFin ι).symm
  let e : (Fin (Fintype.card ι) → ℝ) ≃ᵐ (ι → ℝ) :=
    MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) σ
  have he_mp : MeasurePreserving e volume volume :=
    volume_measurePreserving_piCongrLeft (fun _ : ι => ℝ) σ
  set A' := e ⁻¹' A
  set B' := e ⁻¹' Bset
  set D' := e ⁻¹' D
  have hA'_meas : MeasurableSet A' := hA_meas.preimage e.measurable
  have hB'_meas : MeasurableSet B' := hB_meas.preimage e.measurable
  have hD'_meas : MeasurableSet D' := hD_meas.preimage e.measurable
  have he_lin : ∀ x y : Fin (Fintype.card ι) → ℝ,
      e (lam • x + (1 - lam) • y) = lam • e x + (1 - lam) • e y := by
    intro x y; ext i
    simp [e, MeasurableEquiv.coe_piCongrLeft, Equiv.piCongrLeft_apply, Pi.add_apply, Pi.smul_apply]
  have hsub' : ∀ (S : Set (ι → ℝ)), S ⊆ Set.pi univ (fun _ => Icc (-B) B) →
      e ⁻¹' S ⊆ Set.pi univ (fun _ => Icc (-B) B) := by
    intro S hS x hx k _
    have := hS hx (σ k) (mem_univ _)
    simpa [e, MeasurableEquiv.coe_piCongrLeft, Equiv.piCongrLeft_apply] using this
  have hPL := prekopa_leindler_fin (Fintype.card ι) hlam0 hlam1 hB zero_le_one
    (measurable_const.indicator hA'_meas)
    (measurable_const.indicator hB'_meas)
    (measurable_const.indicator hD'_meas)
    (fun x => indicator_nonneg (fun _ _ => zero_le_one) x)
    (fun y => indicator_nonneg (fun _ _ => zero_le_one) y)
    (fun z => indicator_nonneg (fun _ _ => zero_le_one) z)
    (fun x => indicator_le_self' (fun _ _ => zero_le_one) x)
    (fun y => indicator_le_self' (fun _ _ => zero_le_one) y)
    (fun z => indicator_le_self' (fun _ _ => zero_le_one) z)
    (fun x hx => indicator_of_notMem (fun h => hx (hsub' A hA_sub h)) _)
    (fun y hy => indicator_of_notMem (fun h => hy (hsub' Bset hB_sub h)) _)
    (fun z hz => indicator_of_notMem (fun h => hz (hsub' D hD_sub h)) _)
    (fun x y => by
      by_cases hx : x ∈ A'
      · by_cases hy : y ∈ B'
        · have hmem : lam • x + (1 - lam) • y ∈ D' := by
            show e (lam • x + (1 - lam) • y) ∈ D
            rw [he_lin]; exact hcond (e x) hx (e y) hy
          simp [indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem hmem]
        · rw [indicator_of_notMem hy, Real.zero_rpow (sub_pos.mpr hlam1).ne', mul_zero]
          exact indicator_nonneg (fun _ _ => zero_le_one) _
      · rw [indicator_of_notMem hx, Real.zero_rpow hlam0.ne', zero_mul]
        exact indicator_nonneg (fun _ _ => zero_le_one) _)
  have hint_eq : ∀ (S : Set (ι → ℝ)), MeasurableSet S →
      ∫ x, (e ⁻¹' S).indicator (fun _ => (1 : ℝ)) x = volume.real S := by
    intro S hSm
    rw [integral_indicator (hSm.preimage e.measurable), setIntegral_const, smul_eq_mul, mul_one,
      Measure.real, Measure.real, he_mp.measure_preimage hSm.nullMeasurableSet]
  rw [hint_eq A hA_meas, hint_eq Bset hB_meas, hint_eq D hD_meas] at hPL
  exact hPL

section

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (μ : Measure E) [μ.IsAddHaarMeasure]

lemma geometric_bm {A B D : Set E} (ha : IsCompact A) (hb : IsCompact B) (hd : IsCompact D)
    {t : ℝ} (ht : 0 < t) (ht' : t < 1)
    (hmid : ∀ a ∈ A, ∀ b ∈ B, t • a + (1 - t) • b ∈ D) :
    μ.real A ^ t * μ.real B ^ (1 - t) ≤ μ.real D := by
  let e := (Module.finBasis ℝ E).equivFunL
  let ν := Measure.map e μ
  haveI : ν.IsAddHaarMeasure := e.isAddHaarMeasure_map μ
  let c := addHaarScalarFactor ν volume
  have hc : 0 < (c : ℝ) := by exact_mod_cast addHaarScalarFactor_pos_of_isAddHaarMeasure ν volume
  have hmass (K : Set E) (hk : IsCompact K) : μ.real K = (c : ℝ) * volume.real (e '' K) := by
    have hmap : ν (e '' K) = μ K := by
      rw [Measure.map_apply e.continuous.measurable (hk.image e.continuous).isClosed.measurableSet,
        Set.preimage_image_eq _ e.injective]
    have hh := measure_isAddInvariant_eq_smul_of_isCompact_closure ν volume
      (hk.image e.continuous).closure
    rw [hmap] at hh
    simpa [Measure.real, c, ENNReal.toReal_mul, ENNReal.smul_def] using congrArg ENNReal.toReal hh
  let W := (e '' A) ∪ (e '' B) ∪ (e '' D)
  have hW : IsCompact W := ((ha.image e.continuous).union (hb.image e.continuous)).union (hd.image e.continuous)
  obtain ⟨R, hR⟩ := (Metric.isBounded_iff_subset_closedBall 0).1 hW.isBounded
  let L := max 1 R
  have hL : 0 < L := zero_lt_one.trans_le (le_max_left _ _)
  have box : W ⊆ Set.pi univ (fun _ => Icc (-L) L) := by
    intro x hx i _
    have hh : ‖x‖ ≤ L := (by simpa using hR hx : ‖x‖ ≤ R).trans (le_max_right _ _)
    exact abs_le.1 ((norm_le_pi_norm x i).trans hh)
  have hg := brunn_minkowski_pi ht ht' hL (ha.image e.continuous).isClosed.measurableSet
    (hb.image e.continuous).isClosed.measurableSet (hd.image e.continuous).isClosed.measurableSet
    ((subset_union_left.trans subset_union_left).trans box)
    ((subset_union_right.trans subset_union_left).trans box) (subset_union_right.trans box) (by
      rintro _ ⟨a, ha, rfl⟩ _ ⟨b, hb, rfl⟩
      exact ⟨_, hmid a ha b hb, by simp⟩)
  rw [hmass A ha, hmass B hb, hmass D hd, Real.mul_rpow hc.le measureReal_nonneg,
    Real.mul_rpow hc.le measureReal_nonneg]
  have hpow : (c : ℝ) ^ t * (c : ℝ) ^ (1 - t) = c := by
    rw [← Real.rpow_add hc, add_sub_cancel, Real.rpow_one]
  calc
    _ = ((c : ℝ) ^ t * (c : ℝ) ^ (1 - t)) *
        (volume.real (e '' A) ^ t * volume.real (e '' B) ^ (1 - t)) := by ring
    _ ≤ _ := by rw [hpow]; exact mul_le_mul_of_nonneg_left hg hc.le

lemma midpoint_bm {A B D : Set E} (ha : IsCompact A) (hb : IsCompact B) (hd : IsCompact D)
    (hmid : ∀ a ∈ A, ∀ b ∈ B, (1 / 2 : ℝ) • (a + b) ∈ D) :
    Real.sqrt (μ.real A * μ.real B) ≤ μ.real D := by
  rw [Real.sqrt_mul measureReal_nonneg, Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
  have h := geometric_bm μ ha hb hd (t := 1 / 2) (by norm_num) (by norm_num) (by
    intro a ha b hb
    convert hmid a ha b hb using 1
    rw [show (1 - (1 / 2 : ℝ)) = 1 / 2 by norm_num, smul_add])
  simpa only [show (1 - (1 / 2 : ℝ)) = 1 / 2 by norm_num] using h

end
end IsoRigidity

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {d m : ℕ}

lemma sep {x y : Space d} (hx : x ∈ grid d m) (hy : y ∈ grid d m)
    (hne : x ≠ y) : 1 ≤ dist x y := by
  rw [dist_eq_norm]
  by_contra! h
  apply hne
  ext i
  obtain ⟨a, ha⟩ := hx.1 i
  obtain ⟨b, hb⟩ := hy.1 i
  have e := lt_of_le_of_lt (PiLp.norm_apply_le (x-y) i) h
  change ‖x i - y i‖ < 1 at e
  rw [ha,hb,Real.norm_eq_abs,← Int.cast_sub] at e
  have h' : |a-b| < (1:ℤ) := by exact_mod_cast e
  have : a = b := by have := abs_lt.mp h'; omega
  rw [ha,hb,this]

lemma grid_fin (d m : ℕ) : (grid d m).Finite := by
  have h : grid d m ⊆ closedBall 0 ((m : ℝ) - d) :=
    fun _ hx => mem_closedBall_zero_iff.mpr hx.2
  obtain ⟨t,ht,hf,hc⟩ := Metric.finite_approx_of_totallyBounded
    ((isCompact_closedBall _ _).totallyBounded.subset h) 1 one_pos
  apply hf.subset
  intro x hx
  obtain ⟨y,hy,hxy⟩ := mem_iUnion₂.mp (hc hx)
  have : x = y := by
    by_contra hn
    exact (sep hx (ht hy) hn).not_gt (mem_ball.mp hxy)
  exact this.symm ▸ hy

lemma grid_pos (hm : d ≤ m) : 0 < ((grid d m).ncard : ℝ) := by
  have h : (0 : Space d) ∈ grid d m :=
    ⟨fun i => ⟨0, by simp⟩, by
      rw [norm_zero]; exact sub_nonneg.mpr (by exact_mod_cast hm)⟩
  exact_mod_cast (Set.ncard_pos (grid_fin d m)).mpr ⟨_, h⟩

def cell (z : Space d) : Set (Space d) := {x | ∀ i, z i ≤ x i ∧ x i < z i + 1}

lemma cell_meas (z : Space d) : MeasurableSet (cell z) := by
  rw [cell, Set.ofPred_forall]
  apply MeasurableSet.iInter
  intro i
  have c : Continuous (fun x : Space d => x i) := PiLp.continuous_apply _ _ _
  exact (measurableSet_le measurable_const c.measurable).inter
    (measurableSet_lt c.measurable measurable_const)

lemma cell_dist (hd : 1 ≤ d) {z x : Space d} (hx : x ∈ cell z) : dist x z ≤ d := by
  have hd' : (1 : ℝ) ≤ d := by exact_mod_cast hd
  rw [dist_eq_norm]
  have hh : ‖x-z‖^2 ≤ (d:ℝ) := by
    rw [EuclideanSpace.norm_sq_eq]
    calc
      _ ≤ ∑ _i : Fin d, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro i _
        change ‖x i - z i‖ ^ 2 ≤ 1
        rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr (hx i).1)]
        nlinarith [(hx i).1, (hx i).2]
      _ = _ := by simp
  nlinarith [norm_nonneg (x-z)]

def tiles (S : Set (Space d)) := ⋃ z ∈ S, cell z

lemma cell_unique {x y z : Space d} (hy : y ∈ grid d m) (hz : z ∈ grid d m)
    (hxy : x ∈ cell y) (hxz : x ∈ cell z) : y = z := by
  ext i
  obtain ⟨a, ha⟩ := hy.1 i
  obtain ⟨b, hb⟩ := hz.1 i
  have h1 : ⌊x i⌋ = a := Int.floor_eq_iff.mpr (ha ▸ hxy i)
  have h2 : ⌊x i⌋ = b := Int.floor_eq_iff.mpr (hb ▸ hxz i)
  rw [ha,hb,← h1,← h2]

lemma cell_vol (z : Space d) : volume (cell z) = volume (cell (0 : Space d)) := by
  have e : cell z = (fun x => x + -z) ⁻¹' cell (0 : Space d) := by
    ext x
    change (∀ i, z i ≤ x i ∧ x i < z i + 1) ↔
      (∀ i, (0 : ℝ) ≤ x i + -z i ∧ x i + -z i < 0 + 1)
    exact forall_congr' fun i => by constructor <;> rintro ⟨h1,h2⟩ <;> constructor <;> linarith
  rw [e,measure_preimage_add_right]
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {d m : ℕ}

def unitVol (d : ℕ) := volume.real (ball (0 : Space d) 1)
def cellVol (d : ℕ) := volume.real (cell (0 : Space d))

lemma unitVol_pos (d : ℕ) : 0 < unitVol d :=
  ENNReal.toReal_pos (Metric.measure_ball_pos volume 0 one_pos).ne'
    (measure_ball_lt_top.ne)

lemma tiles_volume {S : Set (Space d)} (hd : 1 ≤ d) (h : S ⊆ grid d m) :
    volume (tiles S) ≠ ∞ ∧ volume.real (tiles S) = S.ncard * cellVol d := by
  classical
  have f := (grid_fin d m).subset h
  have hb : ∀ z : Space d, volume (cell z) ≠ ∞ := fun z =>
    (measure_mono (show cell z ⊆ closedBall z d from
      fun _ hx => mem_closedBall.mpr (cell_dist hd hx))).trans_lt measure_closedBall_lt_top |>.ne
  have eq : tiles S = ⋃ z ∈ f.toFinset, cell z := by simp [tiles]
  constructor
  · exact measure_biUnion_ne_top f (fun i _ => hb i)
  · rw [eq]
    have hdis : (↑f.toFinset : Set (Space d)).PairwiseDisjoint cell := by
      rw [Finite.coe_toFinset]
      intro x hx y hy hne
      exact Set.disjoint_left.mpr fun _ hx' hy' => hne (cell_unique (h hx) (h hy) hx' hy')
    rw [measureReal_biUnion_finset hdis (fun i _ => cell_meas i) (fun i _ => hb i)]
    have he : ∀ z : Space d, volume.real (cell z) = cellVol d :=
      fun z => congrArg ENNReal.toReal (cell_vol z)
    simp [he, Set.ncard_eq_toFinset_card S f]

lemma lower_grid (hd : 1 ≤ d) (hm : 2 * (d:ℝ) ≤ m) :
    ((m : ℝ) - 2*d)^d * unitVol d ≤ (grid d m).ncard * cellVol d := by
  have hc : closedBall (0 : Space d) ((m:ℝ) - 2*d) ⊆ tiles (grid d m) := by
    intro x hx
    rw [mem_closedBall_zero_iff] at hx
    let z : Space d := WithLp.toLp 2 (fun i => (⌊x i⌋ : ℝ))
    have hc : x ∈ cell z := fun i => ⟨Int.floor_le (x i), Int.lt_floor_add_one (x i)⟩
    have hg : z ∈ grid d m := by
      refine ⟨fun i => ⟨⌊x i⌋, rfl⟩, ?_⟩
      have h := cell_dist hd hc
      rw [dist_comm,dist_eq_norm] at h
      linarith [norm_le_norm_sub_add z x]
    exact mem_iUnion₂.mpr ⟨z,hg,hc⟩
  have hh := tiles_volume hd (Subset.rfl : grid d m ⊆ grid d m)
  have hh' := measureReal_mono hc hh.1
  rwa [hh.2,Measure.addHaar_real_closedBall _ _ (sub_nonneg.mpr hm),
    finrank_euclideanSpace_fin] at hh'

lemma upper_vol (S : Set (Space d)) {R : ℝ} (hr : 0 ≤ R)
    (h : ∀ x ∈ S, ∀ y ∈ S, dist x y ≤ 2 * R) :
    volume.real S ≤ R ^ d * unitVol d := by
  have hb := Metric.isBounded_iff.mpr ⟨2 * R, h⟩
  have hk := Metric.isCompact_of_isClosed_isBounded isClosed_closure hb.closure
  let V : Space d ≃ₗᵢ[ℝ] Space d := LinearIsometryEquiv.neg ℝ
  have e := V.measurePreserving.measure_preimage
    (hk.image V.continuous).isClosed.measurableSet.nullMeasurableSet
  rw [Set.preimage_image_eq _ V.injective] at e
  have ee : volume.real (V '' closure S) = volume.real (closure S) :=
    congrArg ENNReal.toReal e.symm
  have hm := IsoRigidity.midpoint_bm volume hk (hk.image V.continuous)
    (isCompact_closedBall (0 : Space d) R) (by
      rintro x hx _ ⟨y, hy, rfl⟩
      have hxy := Metric.dist_le_diam_of_mem hk.isBounded hx hy
      rw [Metric.diam_closure] at hxy
      have hd := hxy.trans (Metric.diam_le_of_forall_dist_le (by positivity) h)
      rw [dist_eq_norm] at hd
      rw [mem_closedBall_zero_iff]
      change ‖(1/2 : ℝ) • (x-y)‖ ≤ R
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num)]
      linarith)
  rw [ee, Real.sqrt_mul_self measureReal_nonneg,
      Measure.addHaar_real_closedBall _ _ hr, finrank_euclideanSpace_fin] at hm
  exact (measureReal_mono subset_closure hk.measure_lt_top.ne).trans hm
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {d m : ℕ} {s t D : ℝ}

/-- Compare the grid cells hit by a small set to the total grid.
The two errors of order d account for putting cells around lattice points. -/
lemma grid_fraction (hd : 1 ≤ d) (hm : 2 * (d:ℝ) < m) {S : Set (Space d)}
    (hS : S ⊆ grid d m) (hD : 0 ≤ D)
    (h : ∀ x ∈ S, ∀ y ∈ S, dist x y ≤ 2 * m * D + 1) :
    (S.ncard : ℝ) / (grid d m).ncard ≤ ((m*D + 2*d) / (m - 2*(d:ℝ))) ^ d := by
  have hd' : (1:ℝ) ≤ d := by exact_mod_cast hd
  have hn := grid_pos (show d ≤ m by exact_mod_cast (by linarith : (d:ℝ) ≤ m))
  have hu := upper_vol (tiles S) (R := m*D + 2*d) (by positivity) (by
    intro a ha b hb
    obtain ⟨x,hx,hax⟩ := mem_iUnion₂.mp ha
    obtain ⟨y,hy,hby⟩ := mem_iUnion₂.mp hb
    have h1 := cell_dist hd hax
    have h2 := cell_dist hd hby
    rw [dist_comm] at h2
    linarith [dist_triangle a x b,dist_triangle x y b,h x hx y hy])
  rw [(tiles_volume hd hS).2] at hu
  have hl := lower_grid hd hm.le
  rw [div_pow, div_le_div_iff₀ hn (pow_pos (sub_pos.mpr hm) _)]
  apply le_of_mul_le_mul_right _ (unitVol_pos d)
  calc
    _ = S.ncard * (((m : ℝ) - 2*d)^d * unitVol d) := by ring
    _ ≤ S.ncard * ((grid d m).ncard * cellVol d) := mul_le_mul_of_nonneg_left hl (by positivity)
    _ = (S.ncard * cellVol d) * (grid d m).ncard := by ring
    _ ≤ ((m*D + 2*d) ^ d * unitVol d) * (grid d m).ncard :=
      mul_le_mul_of_nonneg_right hu hn.le
    _ = _ := by ring

lemma rpow_dim (hd : 1 ≤ d) (x : ℝ) (hx : 0 ≤ x) :
    (x ^ (s / d : ℝ))^d = x ^ s := by
  have hd0 : (d:ℝ) ≠ 0 := by positivity
  rw [← Real.rpow_mul_natCast hx, div_mul_cancel₀ _ hd0]

def err (d : ℕ) (t : ℝ) (m : ℕ) : ℝ :=
  (4 * (m:ℝ)) ^ t / (m - 2*(d:ℝ))

def factor (d : ℕ) (t : ℝ) (m : ℕ) : ℝ :=
  (m : ℝ) / (m - 2*(d:ℝ)) + 2*d * err d t m

lemma base_limit (d : ℕ) :
    Tendsto (fun m : ℕ => (m : ℝ) / (m - 2*(d:ℝ))) atTop (𝓝 1) := by
  have h : Tendsto (fun m : ℕ => 1 - 2*(d:ℝ) / (m : ℝ)) atTop (𝓝 (1 - 0)) :=
    tendsto_const_nhds.sub (tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop)
  have g := h.inv₀ (by norm_num)
  rw [sub_zero,inv_one] at g
  apply g.congr'
  filter_upwards [eventually_gt_atTop 0] with m hm
  have he : (m:ℝ) ≠ 0 := by positivity
  rw [← div_self he, div_sub_div_same, inv_div]

lemma err_limit (d : ℕ) (ht : t < 1) : Tendsto (err d t) atTop (𝓝 0) := by
  have h := (tendsto_rpow_neg_atTop (sub_pos.mpr ht)).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  have g := (h.const_mul ((4 : ℝ)^t)).mul (base_limit d)
  rw [mul_zero,zero_mul] at g
  apply g.congr'
  filter_upwards [eventually_gt_atTop 0] with m hm
  have he : (0:ℝ) < m := by positivity
  simp only [Function.comp_apply,err,neg_sub,Real.rpow_sub he,Real.rpow_one,
    Real.mul_rpow (by norm_num : (0:ℝ) ≤ 4) he.le]
  rw [mul_assoc, div_mul_div_cancel₀ he.ne', mul_div_assoc]

lemma factor_limit (d : ℕ) (ht : t < 1) : Tendsto (factor d t) atTop (𝓝 1) := by
  have g := (base_limit d).add ((err_limit d ht).const_mul (2*(d:ℝ)))
  rw [mul_zero,add_zero] at g
  exact g
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {d m M : ℕ} {s t D C : ℝ}

lemma ratio_pow (hs : 0 < s) (d m : ℕ) :
    ratio s d m ^ s = 1 / ((grid d m).ncard : ℝ) := by
  rw [ratio,← Real.rpow_mul (by positivity),div_mul_cancel₀ _ hs.ne',Real.rpow_one]

/-- Conditions on a stage of the construction. -/
def Good (s : ℝ) (d m : ℕ) : Prop :=
  1 ≤ d ∧ d ≤ m ∧ 0 < ratio s d m ∧ ratio s d m ≤ 1 / (4 * (m:ℝ))

lemma good_eventually (hd : 1 ≤ d) (hs : 0 < s) (hsd : s < d) :
    ∀ᶠ m : ℕ in atTop, Good s d m := by
  have hd' : (0:ℝ) < d := by positivity
  have ht : s / (d:ℝ) < 1 := (div_lt_one hd').mpr hsd
  have h := ((err_limit d ht).pow d).mul_const (cellVol d)
  rw [zero_pow (by omega : d ≠ 0),zero_mul] at h
  filter_upwards [eventually_gt_atTop (2*d), h.eventually (gt_mem_nhds (unitVol_pos d))]
    with m hm he
  have hm' : 2 * (d:ℝ) < m := by exact_mod_cast hm
  have hm0 : 0 < m := by omega
  have hp := sub_pos.mpr hm'
  have hdm : d ≤ m := by omega
  have hn := grid_pos hdm
  have hr : 0 < ratio s d m := by unfold ratio; positivity
  refine ⟨hd,hdm,hr,?_⟩
  have hN : (4 * (m:ℝ)) ^ s ≤ (grid d m).ncard := by
    have hh : err d (s/d) m ^ d * cellVol d ≤ unitVol d := he.le
    rw [err,div_pow,rpow_dim hd _ (by positivity),div_mul_eq_mul_div,
      div_le_iff₀ (pow_pos hp _),mul_comm (unitVol d)] at hh
    have hc : 0 < cellVol d := pos_of_mul_pos_right
      (lt_of_lt_of_le (mul_pos (pow_pos hp _) (unitVol_pos d)) (lower_grid hd hm'.le)) hn.le
    exact le_of_mul_le_mul_right (hh.trans (lower_grid hd hm'.le)) hc
  apply (Real.rpow_le_rpow_iff hr.le (by positivity) hs).mp
  rw [ratio_pow hs,Real.div_rpow (by norm_num) (by positivity),Real.one_rpow]
  exact one_div_le_one_div_of_le (by positivity) hN

/-- For any constant greater than one a single threshold works for all relative
diameters from the separation scale to infinity. -/
lemma fraction_eventually (hd : 1 ≤ d) (hs : 0 < s) (hsd : s < d) (hC : 1 < C) :
    ∀ᶠ m : ℕ in atTop, ∀ D : ℝ, 1 / (4 * (m:ℝ)) ≤ D →
      ∀ S ⊆ grid d m, (∀ x ∈ S, ∀ y ∈ S, dist x y ≤ 2 * m * D + 1) →
        (S.ncard : ℝ) / (grid d m).ncard ≤ C * D ^ s := by
  have hd' : (0:ℝ) < d := by positivity
  let t := s / (d:ℝ)
  have ht : t < 1 := (div_lt_one hd').mpr hsd
  have ht' : 0 < t := by unfold t; positivity
  have h := (factor_limit d ht).pow d
  rw [one_pow] at h
  filter_upwards [eventually_gt_atTop (2*d),h.eventually (gt_mem_nhds hC)] with m hm hf
  intro D hD S hS hdist
  have hm' : 2 * (d:ℝ) < m := by exact_mod_cast hm
  have hm0 : 0 < (m:ℝ) := by linarith
  have hd0 : 0 < D := lt_of_lt_of_le (by positivity) hD
  by_cases hd1 : 1 ≤ D
  · have hn := grid_pos (show d ≤ m by omega)
    have he : (S.ncard : ℝ) ≤ (grid d m).ncard := by
      exact_mod_cast Set.ncard_le_ncard hS (grid_fin d m)
    refine (div_le_one_of_le₀ he hn.le).trans (one_le_mul_of_one_le_of_one_le hC.le ?_)
    exact Real.one_le_rpow hd1 hs.le
  have he : D ≤ D ^ t := by
    simpa only [Real.rpow_one] using
      Real.rpow_le_rpow_of_exponent_ge hd0 (not_le.mp hd1).le ht.le
  have h1 : 1 ≤ (4 * (m:ℝ)) ^ t * D ^ t := by
    rw [← Real.mul_rpow (by positivity) hd0.le]
    apply Real.one_le_rpow _ ht'.le
    rw [mul_comm]
    exact (div_le_iff₀ (by positivity)).mp hD
  have hp : (m*D + 2*d) / (m - 2*(d:ℝ)) ≤ factor d t m * D ^ t := by
    unfold factor err
    rw [← mul_div_assoc,← add_div,div_mul_eq_mul_div]
    apply div_le_div_of_nonneg_right _ (sub_nonneg.mpr hm'.le)
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * (d:ℝ))
    nlinarith [mul_le_mul_of_nonneg_left he hm0.le]
  refine (grid_fraction hd hm' hS hd0.le hdist).trans ?_
  apply (pow_le_pow_left₀ (div_nonneg (by positivity) (sub_nonneg.mpr hm'.le)) hp d).trans
  rw [mul_pow,show (D ^ t) ^ d = D ^ s from rpow_dim hd D hd0.le]
  exact mul_le_mul_of_nonneg_right (show factor d t m ^ d ≤ C from hf.le) (by positivity)
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))

lemma step_size (s : ℝ) (d M n : ℕ) :
    size s d M (n+1) = size s d M n * ratio s d (M+n) :=
  Finset.prod_range_succ _ _

lemma step_center (s : ℝ) (p : Branch d M) (n : ℕ) :
    center s p (n+1) = center s p n + (size s d M n / (2 * ((M+n:ℕ) : ℝ))) • (p n).val :=
  Finset.sum_range_succ _ _

lemma center_eq {p q : Branch d M} {n : ℕ} (h : ∀ i < n, p i = q i) :
    center s p n = center s q n := by
  unfold OMA.S_mo_344508.center
  apply Finset.sum_congr rfl
  intro i hi
  rw [h i (Finset.mem_range.mp hi)]

include G
lemma m_one (n : ℕ) : (1:ℝ) ≤ ((M+n:ℕ) : ℝ) := by
  exact_mod_cast (G n).1.trans (G n).2.1

lemma size_pos (n : ℕ) : 0 < size s d M n :=
  Finset.prod_pos fun i _ => (G i).2.2.1

lemma half_step (n : ℕ) : size s d M (n+1) ≤ size s d M n * (1/2 : ℝ) := by
  rw [step_size]
  apply mul_le_mul_of_nonneg_left _ (size_pos G n).le
  exact (G n).2.2.2.trans (one_div_le_one_div_of_le (by norm_num) (by linarith [m_one G n]))

lemma size_limit : Tendsto (size s d M) atTop (𝓝 0) := by
  refine tendsto_const_nhds.squeeze
    (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1/2:ℝ)) (by norm_num) (by norm_num))
    (fun n => (size_pos G n).le) ?_
  intro n
  induction n with
  | zero => simp [size]
  | succ n h =>
    change _ ≤ (1/2:ℝ) ^ (n+1)
    rw [pow_succ]
    exact (half_step G n).trans (mul_le_mul_of_nonneg_right h (by norm_num))

lemma step_bound (n : ℕ) :
    size s d M (n+1) ≤ size s d M n / (4 * ((M+n:ℕ) : ℝ)) := by
  rw [step_size,div_eq_mul_one_div (size s d M n)]
  exact mul_le_mul_of_nonneg_left (G n).2.2.2 (size_pos G n).le

lemma nesting (p : Branch d M) (n : ℕ) :
    closedBall (center s p (n+1)) (size s d M (n+1)/2) ⊆
      closedBall (center s p n) (size s d M n/2) := by
  intro x hx
  have hv := (p n).property.2
  have hd : (1:ℝ) ≤ d := by exact_mod_cast (G n).1
  have hm := m_one G n
  have hm0 : 0 < ((M+n:ℕ) : ℝ) := by linarith
  have hz := size_pos G n
  have h1 : dist (center s p (n+1)) (center s p n) ≤
      size s d M n / 2 - size s d M n / (2 * ((M+n:ℕ) : ℝ)) := by
    rw [step_center,dist_eq_norm,add_sub_cancel_left,norm_smul,Real.norm_eq_abs,
      abs_of_pos (by positivity)]
    apply le_trans (mul_le_mul_of_nonneg_left (hv.trans (sub_le_sub_left hd _))
      (by positivity))
    exact le_of_eq (by field_simp)
  rw [mem_closedBall] at hx ⊢
  have h2 : size s d M n / (4 * ((M+n:ℕ) : ℝ)) ≤
      size s d M n / (2 * ((M+n:ℕ) : ℝ)) :=
    div_le_div_of_nonneg_left hz.le (by positivity) (by linarith)
  apply (dist_triangle x (center s p (n+1)) _).trans
  linarith [step_bound G n,size_pos G (n+1)]

lemma limit_exists (p : Branch d M) :
    ∃ x : Space d, ∀ n, dist x (center s p n) ≤ size s d M n / 2 := by
  obtain ⟨x,hx⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed
    (fun n => closedBall (center s p n) (size s d M n/2))
    (nesting G p) (fun n => ⟨_,mem_closedBall_self (half_pos (size_pos G n)).le⟩)
    (isCompact_closedBall _ _) (fun n => isClosed_closedBall)
  exact ⟨x,fun n => mem_closedBall.mp (mem_iInter.mp hx n)⟩

def point (p : Branch d M) := (limit_exists G p).choose

lemma near (p : Branch d M) (n : ℕ) : dist (point G p) (center s p n) ≤ size s d M n / 2 :=
  (limit_exists G p).choose_spec n

lemma dust_eq_range : dust s d M = Set.range (point G) := by
  ext x
  constructor
  · rintro ⟨p,hp⟩
    refine ⟨p,dist_le_zero.mp (ge_of_tendsto' (size_limit G) (fun n => ?_))⟩
    linarith [near G p n,hp n,dist_triangle_right (point G p) x (center s p n)]
  · rintro ⟨p,rfl⟩
    exact ⟨p,near G p⟩

lemma dust_compact : IsCompact (dust s d M) := by
  let _ : ∀ i : ℕ, Fintype ↥(grid d (M+i)) := fun i => (grid_fin d _).fintype
  have h : TendstoUniformly (fun n p => center s p n) (point G) atTop := by
    rw [Metric.tendstoUniformly_iff]
    intro ε hε
    filter_upwards [(size_limit G).eventually (gt_mem_nhds hε)] with n hn
    intro p
    exact (near G p n).trans_lt (by linarith [show size s d M n < ε from hn])
  rw [dust_eq_range G]
  refine isCompact_range (h.continuous (Eventually.frequently (Eventually.of_forall ?_)))
  intro n
  unfold OMA.S_mo_344508.center
  apply continuous_finsetSum
  intro i _
  have c : Continuous (fun p : Branch d M => p i) := continuous_apply i
  exact (continuous_const (y := size s d M i / (2 * ((M+i : ℕ) : ℝ)))).smul c.subtype_val
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))

abbrev Nodes (d M n : ℕ) := ∀ i : Fin n, ↥(grid d (M + i.val))

def takeN (p : Branch d M) (n : ℕ) : Nodes d M n := fun i => p i

lemma size_pow (hs : 0 < s) (d M n : ℕ) :
    size s d M n ^ s = ∏ i ∈ Finset.range n, (1 / ((grid d (M+i)).ncard : ℝ)) := by
  induction n with
  | zero => simp [size]
  | succ n ih =>
    have hn (i : ℕ) : 0 ≤ ratio s d (M+i) := by unfold ratio; positivity
    rw [step_size, Finset.prod_range_succ,Real.mul_rpow
      (show 0 ≤ size s d M n from Finset.prod_nonneg fun i _ => hn i) (hn n),
      ih, ratio_pow hs]

include G
lemma nodes_cost (hs : 0 < s) (n : ℕ) :
    ((Nat.card (Nodes d M n)) : ℝ) * size s d M n ^ s = 1 := by
  classical
  let _ : ∀ i : ℕ, Fintype ↥(grid d (M+i)) := fun i => (grid_fin d _).fintype
  have hcard : Nat.card (Nodes d M n) = ∏ i ∈ Finset.range n, (grid d (M+i)).ncard := by
    rw [Nat.card_eq_fintype_card, Fintype.card_pi,
        ← Fin.prod_univ_eq_prod_range (fun i => (grid d (M+i)).ncard)]
    apply Finset.prod_congr rfl
    intro i _
    exact Set.fintypeCard_eq_ncard _
  rw [hcard,Nat.cast_prod,size_pow hs, ← Finset.prod_mul_distrib]
  apply Finset.prod_eq_one
  intro i _
  rw [one_div,mul_inv_cancel₀ (grid_pos (G i).2.1).ne']

/-- The obvious covers have total cost at most one. -/
lemma upper_H (hs : 0 < s) : μH[s] (dust s d M) ≤ 1 := by
  classical
  let _ : ∀ i : ℕ, Fintype ↥(grid d (M+i)) := fun i => (grid_fin d _).fintype
  let T := fun (n : ℕ) (u : Nodes d M n) => {x | ∃ p : Branch d M, takeN p n = u ∧ x = point G p}
  have ht : ∀ n u, Metric.ediam (T n u) ≤ ENNReal.ofReal (size s d M n) := by
    intro n u
    apply Metric.ediam_le_of_forall_dist_le
    rintro _ ⟨p,hp,rfl⟩ _ ⟨q,hq,rfl⟩
    have hc : center s p n = center s q n :=
      center_eq fun i hi => congrFun (hp.trans hq.symm) ⟨i, hi⟩
    have hh := near G p n
    rw [hc] at hh
    linarith [near G q n,dist_triangle_right (point G p) (point G q) (center s q n)]
  have hcov : ∀ n, dust s d M ⊆ ⋃ u, T n u := by
    rw [dust_eq_range G]
    rintro n _ ⟨p,rfl⟩
    exact mem_iUnion.mpr ⟨takeN p n,p,rfl,rfl⟩
  have hr : Tendsto (fun n => ENNReal.ofReal (size s d M n)) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal (size_limit G)
  apply (Measure.hausdorffMeasure_le_liminf_sum s (dust s d M) _ hr T
    (Eventually.of_forall ht) (Eventually.of_forall hcov)).trans
  refine liminf_le_of_le (h := ?_)
  intro b hb
  obtain ⟨n,hn⟩ := hb.exists
  apply hn.trans
  calc
    _ ≤ ∑ _ : Nodes d M n, (ENNReal.ofReal (size s d M n)) ^ s :=
      Finset.sum_le_sum fun i _ => ENNReal.rpow_le_rpow (ht n i) hs.le
    _ = 1 := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Nat.card_eq_fintype_card,
        ENNReal.ofReal_rpow_of_nonneg (size_pos G n).le hs.le, ← ENNReal.ofReal_natCast,
        ← ENNReal.ofReal_mul (by positivity), nodes_cost G hs, ENNReal.ofReal_one]
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))

def digits (S : Set (Branch d M)) (i : ℕ) : Set (grid d (M+i)) :=
  (fun p => p i) '' S

def separatedAt (S : Set (Branch d M)) (k : ℕ) : Prop :=
  ∃ p ∈ S, ∃ q ∈ S, p k ≠ q k

lemma digits_single {S : Set (Branch d M)} (hne : S.Nonempty) {k : ℕ}
    (hh : ¬separatedAt S k) : (digits S k).ncard = 1 := by
  obtain ⟨p,hp⟩ := hne
  have h : digits S k = {p k} := by
    ext u
    constructor
    · rintro ⟨q,hq,rfl⟩
      exact show q k = p k by by_contra hn; exact hh ⟨q,hq,p,hp,hn⟩
    · rintro rfl
      exact ⟨p,hp,rfl⟩
  rw [h,Set.ncard_singleton]

def Law (μ : Measure (Branch d M)) : Prop :=
  μ Set.univ = 1 ∧ ∀ (S : Set (Branch d M)) (n : ℕ),
    μ S ≤ ENNReal.ofReal (∏ i ∈ Finset.range n,
      ((digits S i).ncard : ℝ) / (grid d (M+i)).ncard)

/- Use the product of the uniform laws on the finite grids. Only upper
bounds on arbitrary sets by measurable cylinders are needed. -/
include G in
lemma law_exists : ∃ μ : Measure (Branch d M), Law μ := by
  classical
  let _ : ∀ i : ℕ, Fintype ↥(grid d (M+i)) := fun i => (grid_fin d _).fintype
  have he (i : ℕ) : Nonempty ↥(grid d (M+i)) := by
    have h := grid_pos (G i).2.1
    have h' : 0 < (grid d (M+i)).ncard := by exact_mod_cast h
    exact Set.nonempty_coe_sort.mpr ((Set.ncard_pos (grid_fin d _)).mp h')
  let ν := fun i : ℕ => ProbabilityTheory.uniformOn (Set.univ : Set (grid d (M+i)))
  have hν (i : ℕ) : IsProbabilityMeasure (ν i) := by
    let _ := he i
    unfold ν
    infer_instance
  let _ : ∀ i, IsProbabilityMeasure (ν i) := hν
  refine ⟨Measure.infinitePi ν,measure_univ,?_⟩
  intro S n
  have hc : S ⊆ Set.pi (↑(Finset.range n) : Set ℕ) (digits S) :=
    fun p hp _ _ => ⟨p,hp,rfl⟩
  apply (measure_mono hc).trans
  rw [Measure.infinitePi_pi ν (fun i _ => (Set.toFinite (digits S i)).measurableSet)]
  have hu (i : ℕ) :
      ν i (digits S i) = ENNReal.ofReal (((digits S i).ncard : ℝ) / (grid d (M+i)).ncard) := by
    have hf := Set.toFinite (digits S i)
    unfold ν
    rw [ProbabilityTheory.uniformOn_univ, Measure.count_apply_finite _ hf,
      ENNReal.ofReal_div_of_pos (grid_pos (G i).2.1), ENNReal.ofReal_natCast,
      ENNReal.ofReal_natCast,Set.fintypeCard_eq_ncard,Set.ncard_eq_toFinset_card _ hf]
  apply le_of_eq
  clear hc
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.prod_range_succ, Finset.prod_range_succ, ih, hu,
      ENNReal.ofReal_mul (Finset.prod_nonneg (fun _ _ => by positivity))]

variable {μ : Measure (Branch d M)} {S : Set (Branch d M)}

lemma mass_step (hs : 0 < s) (hμ : Law μ) (hne : S.Nonempty)
    {k : ℕ} (hk : ∀ i < k, ¬separatedAt S i) :
    μ S ≤ ENNReal.ofReal (size s d M k ^ s * ((digits S k).ncard / ((grid d (M+k)).ncard : ℝ))) := by
  have h := hμ.2 S (k+1)
  rw [Finset.prod_range_succ] at h
  apply h.trans
  apply le_of_eq
  rw [size_pow hs]
  congr 2
  apply Finset.prod_congr rfl
  intro i hi
  rw [digits_single hne (hk i (Finset.mem_range.mp hi)), Nat.cast_one]

include G in
lemma mass_zero (hs : 0 < s) (hμ : Law μ) (hne : S.Nonempty)
    (hh : ¬ ∃ i, separatedAt S i) : μ S = 0 := by
  have ht : Tendsto (fun n => ENNReal.ofReal (size s d M n ^ s)) atTop (𝓝 0) := by
    have h := ENNReal.tendsto_ofReal ((size_limit G).rpow_const (Or.inr hs.le))
    rwa [Real.zero_rpow hs.ne',ENNReal.ofReal_zero] at h
  apply le_zero_iff.mp
  apply ge_of_tendsto' ht
  intro n
  apply (hμ.2 S n).trans
  apply le_of_eq
  rw [size_pow hs]
  congr 1
  apply Finset.prod_congr rfl
  intro i _
  rw [digits_single hne (fun h => hh ⟨i,h⟩),Nat.cast_one]
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))
variable {T : Set (Space d)} {k : ℕ}

include G

lemma thresholds : Antitone (fun i : ℕ => size s d M i / (4 * ((M+i:ℕ):ℝ))) := by
  apply antitone_nat_of_succ_le
  intro n
  have hm : 0 < ((M+n:ℕ) : ℝ) := by linarith [m_one G n]
  refine div_le_div₀ (size_pos G n).le ?_ (by positivity) ?_
  · linarith [half_step G n,size_pos G n]
  · push_cast
    linarith

/-- At the first differing index the distance of the next centers is exactly the
lattice distance times the mesh. -/
lemma center_gap {p q : Branch d M} (he : ∀ i < k, p i = q i) :
    dist (center s p (k+1)) (center s q (k+1)) =
      size s d M k / (2 * ((M+k:ℕ):ℝ)) * dist (p k).val (q k).val := by
  have hm : 0 < ((M+k:ℕ) : ℝ) := by linarith [m_one G k]
  have hz := size_pos G k
  rw [step_center,step_center,center_eq he,dist_add_left,dist_smul₀,
    Real.norm_eq_abs,abs_of_pos (by positivity)]

lemma mesh_bound (hb : Bornology.IsBounded T)
    {p q : Branch d M} (hp : point G p ∈ T) (hq : point G q ∈ T)
    (he : ∀ i < k, p i = q i) :
    size s d M k / (2 * ((M+k:ℕ):ℝ)) * dist (p k).val (q k).val ≤
      Metric.diam T + size s d M k / (4 * ((M+k:ℕ):ℝ)) := by
  rw [← center_gap G he]
  have h := near G p (k+1)
  rw [dist_comm] at h
  linarith [dist_triangle4 (center s p (k+1)) (point G p) (point G q) (center s q (k+1)),
    Metric.dist_le_diam_of_mem hb hp hq,near G q (k+1),step_bound G k]

lemma first_split (hb : Bornology.IsBounded T)
    (hk : ∀ i < k, ¬separatedAt (point G ⁻¹' T) i)
    (h : separatedAt (point G ⁻¹' T) k) :
    size s d M k / (4 * ((M+k:ℕ):ℝ)) ≤ Metric.diam T := by
  obtain ⟨p,hp,q,hq,hne⟩ := h
  have hm : 0 < ((M+k:ℕ) : ℝ) := by linarith [m_one G k]
  have hz := size_pos G k
  have he : ∀ i < k, p i = q i :=
    fun i hi => by by_contra hn; exact hk i hi ⟨p,hp,q,hq,hn⟩
  have hh := mesh_bound G hb hp hq he
  have hsep := sep (p k).property (q k).property (fun h => hne (Subtype.ext h))
  have hmul := mul_le_mul_of_nonneg_left hsep
    (by positivity : 0 ≤ size s d M k / (2 * ((M+k:ℕ):ℝ)))
  have e : size s d M k / (2 * ((M+k:ℕ):ℝ)) =
      2 * (size s d M k / (4 * ((M+k:ℕ):ℝ))) := by ring
  linarith

lemma split_diam (hb : Bornology.IsBounded T)
    (hk : ∀ i < k, ¬separatedAt (point G ⁻¹' T) i) :
    ∀ x ∈ Subtype.val '' digits (point G ⁻¹' T) k,
    ∀ y ∈ Subtype.val '' digits (point G ⁻¹' T) k,
    dist x y ≤ 2 * ((M+k:ℕ):ℝ) * (Metric.diam T / size s d M k) + 1 := by
  rintro _ ⟨_,⟨p,hp,rfl⟩,rfl⟩ _ ⟨_,⟨q,hq,rfl⟩,rfl⟩
  have hm : 0 < ((M+k:ℕ) : ℝ) := by linarith [m_one G k]
  have hz := size_pos G k
  have he : ∀ i < k, p i = q i :=
    fun i hi => by by_contra hn; exact hk i hi ⟨p,hp,q,hq,hn⟩
  have hh := mesh_bound G hb hp hq he
  apply le_of_mul_le_mul_left _ (by positivity : 0 < size s d M k / (2 * ((M+k:ℕ):ℝ)))
  apply hh.trans
  rw [mul_add,mul_one]
  have hx : size s d M k / (2 * ((M+k:ℕ):ℝ)) *
      (2 * ((M+k:ℕ):ℝ) * (Metric.diam T / size s d M k)) = Metric.diam T := by field_simp
  rw [hx]
  exact add_le_add_right (div_le_div_of_nonneg_left hz.le (by positivity) (by linarith)) _
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s C : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))
variable {μ : Measure (Branch d M)}

include G

/-- The mass distribution estimate tends to the sharp constant 1. -/
lemma mass_estimate (hs : 0 < s) (hsd : s < d) (hC : 1 < C) (hμ : Law μ) :
    ∃ ε : ℝ≥0∞, 0 < ε ∧ ∀ T : Set (Space d), Metric.ediam T ≤ ε →
      μ (point G ⁻¹' T) ≤ ENNReal.ofReal C * (Metric.ediam T) ^ s := by
  classical
  obtain ⟨n,hn⟩ := eventually_atTop.mp (fraction_eventually (G 0).1 hs hsd hC)
  let R := size s d M n / (4 * ((M+n:ℕ):ℝ))
  have hR : 0 < R := div_pos (size_pos G n) (by linarith [m_one G n])
  refine ⟨ENNReal.ofReal (R/2),ENNReal.ofReal_pos.mpr (half_pos hR),?_⟩
  intro T hT
  have hf : Metric.ediam T ≠ ∞ := (hT.trans_lt ENNReal.ofReal_lt_top).ne
  have hb := Metric.isBounded_iff_ediam_ne_top.mpr hf
  have hdiam : ENNReal.ofReal (Metric.diam T) = Metric.ediam T := ENNReal.ofReal_toReal hf
  let S := point G ⁻¹' T
  change μ S ≤ _
  rcases S.eq_empty_or_nonempty with h|h
  · simp [h]
  by_cases hh : ∃ i, separatedAt S i
  case neg => rw [mass_zero G hs hμ h hh]; exact bot_le
  let k := Nat.find hh
  have hk : ∀ i < k, ¬separatedAt S i := fun i hi => Nat.find_min hh hi
  have hfirst := first_split G hb hk (Nat.find_spec hh)
  have hnk : n ≤ k := by
    by_contra! hkn
    have ht : R ≤ Metric.diam T := (thresholds G hkn.le).trans hfirst
    rw [← hdiam,ENNReal.ofReal_le_ofReal_iff (half_pos hR).le] at hT
    linarith
  have hz := size_pos G k
  have hm : 0 < ((M+k:ℕ):ℝ) := by linarith [m_one G k]
  have hD : 1 / (4 * ((M+k:ℕ):ℝ)) ≤ Metric.diam T / size s d M k := by
    rw [le_div_iff₀ hz,div_mul_eq_mul_div,one_mul]
    exact hfirst
  have hv := hn (M+k) (by omega) _ hD (Subtype.val '' digits S k)
    (by rintro _ ⟨x,_,rfl⟩; exact x.property) (split_diam G hb hk)
  rw [Set.ncard_image_of_injective _ Subtype.val_injective] at hv
  apply (mass_step hs hμ h hk).trans
  rw [← hdiam,ENNReal.ofReal_rpow_of_nonneg Metric.diam_nonneg hs.le,
    ← ENNReal.ofReal_mul (by linarith : 0 ≤ C)]
  apply ENNReal.ofReal_le_ofReal
  apply le_trans (mul_le_mul_of_nonneg_left hv (Real.rpow_nonneg hz.le _))
  rw [Real.div_rpow Metric.diam_nonneg hz.le]
  exact le_of_eq (by have hz' := Real.rpow_pos_of_pos hz s; field_simp)
end
end LatticeBall

namespace LatticeBall
open OMA.S_mo_344508 MeasureTheory Set Real Filter Topology Metric
open scoped Real ENNReal
noncomputable section

variable {s C : ℝ} {d M : ℕ} (G : ∀ i, Good s d (M+i))

include G
lemma lower_cost (hs : 0 < s) (hsd : s < d) (hC : 1 < C) :
    ENNReal.ofReal (1/C) ≤ μH[s] (dust s d M) := by
  have hC0 : 0 < C := by linarith
  obtain ⟨μ,hμ⟩ := law_exists G
  obtain ⟨ε,hε,he⟩ := mass_estimate G hs hsd hC hμ
  rw [Measure.hausdorffMeasure_apply]
  apply le_iSup_of_le ε
  apply le_iSup_of_le hε
  refine le_iInf fun T => le_iInf fun hcov => le_iInf fun hd => ?_
  rw [ENNReal.ofReal_div_of_pos hC0,ENNReal.ofReal_one,
    ENNReal.div_le_iff' (ENNReal.ofReal_pos.mpr hC0).ne' ENNReal.ofReal_ne_top,
    ← ENNReal.tsum_mul_left]
  have h : Set.univ ⊆ ⋃ n, point G ⁻¹' T n := by
    intro p _
    obtain ⟨n,hn⟩ := mem_iUnion.mp (hcov (show point G p ∈ dust s d M from ⟨p,near G p⟩))
    exact mem_iUnion.mpr ⟨n,hn⟩
  apply le_trans (b := μ Set.univ) hμ.1.ge
  apply (measure_mono h).trans
  apply (measure_iUnion_le _).trans
  apply ENNReal.tsum_le_tsum
  intro n
  rcases (T n).eq_empty_or_nonempty with ht|ht
  · simp [ht]
  · simpa only [iSup_pos ht] using he (T n) (hd n)

lemma lower_H (hs : 0 < s) (hsd : s < d) : 1 ≤ μH[s] (dust s d M) := by
  have h : Tendsto (fun C : ℝ => ENNReal.ofReal (1/C)) (𝓝[>] 1) (𝓝 1) := by
    have h' : Tendsto (fun C : ℝ => 1/C) (𝓝[>] 1) (𝓝 (1/1:ℝ)) :=
      tendsto_const_nhds.div nhdsWithin_le_nhds (by norm_num)
    simpa only [div_one, ENNReal.ofReal_one] using ENNReal.tendsto_ofReal h'
  apply le_of_tendsto h
  filter_upwards [self_mem_nhdsWithin] with C hC
  exact lower_cost G hs hsd hC

lemma answer (hs : 0 < s) (hsd : s < d) :
    IsCompact (dust s d M) ∧ μH[s] (dust s d M) = 1 :=
  ⟨dust_compact G,le_antisymm (upper_H G hs) (lower_H G hs hsd)⟩

omit G in
lemma all_large (s : ℝ) (hs : 1 < s) :
    ∀ᶠ M : ℕ in atTop, IsCompact (dust s (⌊s⌋₊ + 1) M) ∧
        μH[s] (dust s (⌊s⌋₊ + 1) M) = 1 := by
  have h0 : 0 < s := by linarith
  have hsd : s < ((⌊s⌋₊ + 1 : ℕ):ℝ) := by
    push_cast
    exact Nat.lt_floor_add_one s
  obtain ⟨n,hn⟩ := eventually_atTop.mp (good_eventually (by omega) h0 hsd)
  filter_upwards [eventually_ge_atTop n] with M hM
  exact answer (fun i => hn (M+i) (by omega)) h0 hsd
end
end LatticeBall

theorem OMA.solution : type_of% @OMA.S_mo_344508.main := by
  intro s hs _
  exact LatticeBall.all_large s hs

