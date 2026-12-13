import OMAStatements.S_mo_413124

/-!
# Equal area, perimeter and diameter do not force a common optimum

One disk has a deep pair of opposite cuts along the real axis, the other along the
imaginary axis. Both have two shallower pairs of cuts at the same oblique angles.
Aligning just the shallow cuts beats alignment of the deep cuts for area. For perimeter
the inequality reverses. The comparisons below apply to *all* rigid motions.

The counterexample here uses only chords, with no external vertices. For the related
construction using both cuts and spikes, and the central symmetrization argument,
credit to @jdnsjxhbsjdhj on the problem board.
-/
-- uses note #1250353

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

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

/-- Width in direction t, divided by two. -/
def rad (S : Set ℂ) (t : ℝ) := Metric.diam (proj t '' S) / 2

lemma vol_image (U : ℂ ≃ₗᵢ[ℝ] ℂ) {S : Set ℂ} (h : IsCompact S) :
    volume (U '' S) = volume S := by
  have e := U.measurePreserving.measure_preimage
    (h.image U.continuous).isClosed.measurableSet.nullMeasurableSet
  rwa [Set.preimage_image_eq _ U.injective, eq_comm] at e

lemma bm_diff {S T : Set ℂ} (hS : IsCompact S) (hT : IsCompact T)
    (hm : ∀ x ∈ S, ∀ y ∈ S, (1/2 : ℝ) • (x-y) ∈ T) :
    volume.real S ≤ volume.real T := by
  let V : ℂ ≃ₗᵢ[ℝ] ℂ := LinearIsometryEquiv.neg ℝ
  have h := IsoRigidity.midpoint_bm volume hS (hS.image V.continuous) hT (by
    rintro x hx _ ⟨y, hy, rfl⟩
    exact hm x hx y hy)
  have e : volume.real (V '' S) = volume.real S :=
    congrArg ENNReal.toReal (vol_image V hS)
  rwa [e, Real.sqrt_mul_self measureReal_nonneg] at h

lemma rad_diff {S T : Set ℂ} (hT : IsCompact T)
    (hm : ∀ x ∈ S, ∀ y ∈ S, (1/2 : ℝ) • (x-y) ∈ T) (t : ℝ) :
    rad S t ≤ rad T t := by
  apply div_le_div_of_nonneg_right _ (by norm_num : (0:ℝ) ≤ 2)
  apply Metric.diam_le_of_forall_dist_le Metric.diam_nonneg
  rintro _ ⟨x,hx,rfl⟩ _ ⟨y,hy,rfl⟩
  have hb := (hT.image (f := proj t) (by unfold proj; fun_prop)).isBounded
  have hg := Metric.dist_le_diam_of_mem hb (mem_image_of_mem _ (hm x hx y hy))
    (mem_image_of_mem _ (hm y hy x hx))
  rw [Real.dist_eq] at hg ⊢
  convert hg using 2
  simp only [proj, Complex.smul_re, Complex.smul_im, Complex.sub_re, Complex.sub_im,
    smul_eq_mul]
  ring

lemma perim_diff {S T : Set ℂ} (hT : IsCompact T)
    (hm : ∀ x ∈ S, ∀ y ∈ S, (1/2 : ℝ) • (x-y) ∈ T)
    (hi : IntervalIntegrable (rad T) volume (-π) π) :
    perimeter S ≤ perimeter T := by
  change (∫ x in -π..π, rad S x) ≤ ∫ x in -π..π, rad T x
  have hp : -π ≤ π := by linarith [pi_pos]
  by_cases hh : IntervalIntegrable (rad S) volume (-π) π
  · exact intervalIntegral.integral_mono_on hp hh hi fun x _ => rad_diff hT hm x
  · rw [intervalIntegral.integral_undef hh]
    exact intervalIntegral.integral_nonneg hp fun x _ =>
      div_nonneg Metric.diam_nonneg (by norm_num)

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

def E (t : ℝ) : ℂ := ⟨cos t, sin t⟩
def dp (x y : ℂ) := x.re*y.re + x.im*y.im
def det (x y : ℂ) := x.re*y.im - x.im*y.re

lemma sq (z : ℂ) : ‖z‖^2 = z.re^2 + z.im^2 := by
  rw [Complex.sq_norm, Complex.normSq_apply]; ring

lemma unit {z : ℂ} (h : z.re^2 + z.im^2 = 1) : ‖z‖ = 1 := by
  nlinarith [sq z, norm_nonneg z]

@[simp] lemma unitE (t : ℝ) : ‖E t‖ = 1 := unit (cos_sq_add_sin_sq t)

lemma asE {x : ℂ} (hx : ‖x‖ = 1) : E x.arg = x := by
  have h : x ≠ 0 := by intro e; rw [e, norm_zero] at hx; norm_num at hx
  apply Complex.ext <;> simp [E, Complex.cos_arg h, Complex.sin_arg, hx]

lemma dp_sq (x y : ℂ) :
    ‖x-y‖^2 = ‖x‖^2 + ‖y‖^2 - 2*dp x y := by
  simp only [sq, Complex.sub_re, Complex.sub_im, dp]; ring

lemma dp_comm (x y : ℂ) : dp x y = dp y x := by unfold dp; ring
lemma dp_neg (x y : ℂ) : dp x (-y) = -dp x y := by simp [dp]; ring
lemma neg_dp (x y : ℂ) : dp (-x) y = -dp x y := by simp [dp]; ring
lemma dp_sub (x y z : ℂ) : dp x (y-z) = dp x y - dp x z := by simp [dp]; ring

lemma dp_self (x : ℂ) : dp x x = ‖x‖^2 := by rw [sq]; unfold dp; ring

lemma dp_map (U : ℂ ≃ₗᵢ[ℝ] ℂ) (x y : ℂ) : dp (U x) (U y) = dp x y := by
  have h := dp_sq (U x) (U y)
  rw [← map_sub, U.norm_map, U.norm_map, U.norm_map, dp_sq] at h
  linarith

lemma pyth {x : ℂ} (hx : ‖x‖ = 1) (z : ℂ) :
    dp x z ^ 2 + det x z ^ 2 = ‖z‖^2 := by
  rw [← one_mul (‖z‖^2), ← show ‖x‖^2 = 1 by rw [hx]; norm_num, sq, sq]
  unfold dp det; ring

lemma dp_le {x : ℂ} (hx : ‖x‖ = 1) (z : ℂ) : dp x z ≤ ‖z‖ := by
  nlinarith [pyth hx z, sq_nonneg (det x z), norm_nonneg z]

lemma split_dp {x : ℂ} (hx : ‖x‖ = 1) (u v : ℂ) :
    dp u v = dp x u * dp x v + det x u * det x v := by
  calc
    _ = (x.re^2+x.im^2)*dp u v := by rw [← sq, hx]; norm_num
    _ = _ := by unfold dp det; ring

lemma near {x z : ℂ} (hx : ‖x‖ = 1) (hz : ‖z‖ ≤ 1)
    (h : 999999/1000000 ≤ dp x z) : ‖x-z‖ < 1/500 := by
  nlinarith [dp_sq x z, norm_nonneg z]

def turn (x : ℂ) (hx : ‖x‖ = 1) : ℂ ≃ₗᵢ[ℝ] ℂ where
  toFun := fun z => x * z
  map_add' := fun _ _ => mul_add _ _ _
  map_smul' := fun c z => by simp only [RingHom.id_apply, mul_smul_comm]
  invFun := fun z => z / x
  left_inv := fun z => mul_div_cancel_left₀ z (by intro h; simp [h] at hx)
  right_inv := fun z => mul_div_cancel₀ z (by intro h; simp [h] at hx)
  norm_map' := fun z => by simp [hx]

lemma turn_one {x : ℂ} (hx : ‖x‖ = 1) : turn x hx 1 = x := mul_one x

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

abbrev Cut := ℂ × ℝ

def Small (a : ℝ) := 0 < a ∧ a < π/2 ∧ 999999/1000000 ≤ cos a
def Valid (c : Cut) := ‖c.1‖ = 1 ∧ Small c.2
def Spaced (c d : Cut) := dp c.1 d.1 ≤ 9999/10000
def Good (L : List Cut) := (∀ c ∈ L, Valid c) ∧ L.Pairwise Spaced
def disk : Set ℂ := {z | ‖z‖ ≤ 1}
def cap (c : Cut) : Set ℂ := {z | z ∈ disk ∧ cos c.2 < dp c.1 z}
def trim (L : List Cut) : Set ℂ :=
  {z | z ∈ disk ∧ ∀ c ∈ L, dp c.1 z ≤ cos c.2}

lemma disk_eq : disk = Metric.closedBall 0 1 := by
  ext z; simp [disk, Metric.mem_closedBall]

lemma disk_comp : IsCompact disk := by rw [disk_eq]; exact isCompact_closedBall _ _
lemma disk_cvx : Convex ℝ disk := by rw [disk_eq]; exact convex_closedBall _ _

lemma trim_comp (L : List Cut) : IsCompact (trim L) := by
  apply disk_comp.inter_right (t := {z | ∀ c ∈ L, dp c.1 z ≤ cos c.2})
  simp only [setOf_forall]
  exact isClosed_iInter fun c => isClosed_iInter fun _ =>
    isClosed_le (by unfold dp; fun_prop) continuous_const

lemma trim_cvx (L : List Cut) : Convex ℝ (trim L) := by
  rintro x ⟨hx,hx'⟩ y ⟨hy,hy'⟩ a b ha hb hab
  refine ⟨disk_cvx hx hy ha hb hab, fun c hc => ?_⟩
  calc
    _ = a * dp c.1 x + b * dp c.1 y := by
        simp only [dp, Complex.add_re, Complex.add_im, Complex.smul_re, Complex.smul_im,
          smul_eq_mul]; ring
    _ ≤ a * cos c.2 + b * cos c.2 := add_le_add (mul_le_mul_of_nonneg_left (hx' c hc) ha)
        (mul_le_mul_of_nonneg_left (hy' c hc) hb)
    _ = _ := by rw [← add_mul, hab, one_mul]

lemma trim_body {L : List Cut} (h : Good L) : Body (trim L) := by
  refine ⟨trim_cvx L, trim_comp L, 0, mem_interior_iff_mem_nhds.mpr ?_⟩
  refine Filter.mem_of_superset (Metric.ball_mem_nhds (0 : ℂ)
    (show (0:ℝ) < 1/2 by norm_num)) ?_
  intro z hz
  have h' : ‖z‖ < 1/2 := by simpa [Metric.mem_ball] using hz
  refine ⟨show ‖z‖ ≤ 1 by linarith, fun c hc => ?_⟩
  exact (dp_le (h.1 c hc).1 z).trans (by linarith [(h.1 c hc).2.2.2])

lemma spaced_symm {c d : Cut} (h : Spaced c d) : Spaced d c := by
  unfold Spaced at *; rwa [dp_comm]

lemma apart {c d : Cut} (hc : Valid c) (hd : Valid d) (hs : Spaced c d)
    {z : ℂ} (hz : z ∈ disk) (he : cos c.2 ≤ dp c.1 z) : dp d.1 z ≤ cos d.2 := by
  by_contra! h
  have h₁ := near hc.1 hz (hc.2.2.2.trans he)
  have h₂ := near hd.1 hz (hd.2.2.2.trans h.le)
  rw [norm_sub_rev d.1 z] at h₂
  have h₃ : ‖c.1-d.1‖ < 1/100 := by linarith [norm_sub_le_norm_sub_add_norm_sub c.1 z d.1]
  unfold Spaced at hs
  nlinarith [dp_sq c.1 d.1, hc.1, hd.1, norm_nonneg (c.1-d.1)]

lemma cons_good {c : Cut} {L : List Cut} (h : Good (c :: L)) :
    Valid c ∧ (∀ d ∈ L, Spaced c d) ∧ Good L := by
  rw [Good, List.pairwise_cons] at h
  exact ⟨h.1 c (by simp), h.2.1, fun d hd => h.1 d (List.mem_cons_of_mem _ hd), h.2.2⟩

lemma remove_cap {c : Cut} {L : List Cut} (h : Good (c :: L)) :
    cap c ⊆ trim L ∧ trim (c :: L) = trim L \ cap c := by
  obtain ⟨hc, hs, hL⟩ := cons_good h
  constructor
  · rintro z ⟨hz, he⟩
    exact ⟨hz, fun d hd => apart hc (hL.1 d hd) (hs d hd) hz he.le⟩
  · ext z
    simp only [trim, cap, mem_setOf_eq, List.forall_mem_cons, mem_sdiff]
    grind

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

/-- Area and perimeter deficits of one circular segment. -/
def A (a : ℝ) := a - sin a * cos a
def P (a : ℝ) := 2 * (a - sin a)

lemma cap_ms (c : Cut) : MeasurableSet (cap c) :=
  disk_comp.isClosed.measurableSet.inter
    (measurableSet_lt (measurable_const (a := cos c.2))
      (show Measurable (fun z => dp c.1 z) by unfold dp; fun_prop))

lemma cap_rot (c : Cut) (hc : Valid c) :
    volume (cap c) = volume (cap (1,c.2)) := by
  let U := turn c.1 hc.1
  have e : U ⁻¹' cap c = cap (1,c.2) := by
    ext z
    change ‖U z‖ ≤ 1 ∧ cos c.2 < dp c.1 (U z) ↔ ‖z‖ ≤ 1 ∧ cos c.2 < dp 1 z
    have e : dp c.1 (U z) = dp 1 z := by
      simpa only [U, turn_one] using dp_map U 1 z
    rw [U.norm_map, e]
  rw [← e, U.measurePreserving.measure_preimage (cap_ms c).nullMeasurableSet]

lemma cap_integral {a : ℝ} (ha : Small a) :
    (∫ x in cos a..1, 2 * √(1 - x^2)) = A a := by
  let g (x : ℝ) := 2 * √(1 - x^2)
  have e := intervalIntegral.integral_comp_mul_deriv (a := 0) (b := a)
    (f := cos) (f' := fun t => -sin t) (g := g)
    (fun t _ => hasDerivAt_cos t) (by fun_prop) (by unfold g; fun_prop)
  rw [cos_zero] at e
  rw [intervalIntegral.integral_symm, ← show (∫ x in 1..cos a, g x) =
    ∫ x in 1..cos a, 2 * √(1 - x^2) from rfl, ← e]
  have e' : (∫ x in (0:ℝ)..a, (g ∘ cos) x * -sin x) =
      ∫ x in (0:ℝ)..a, (-2:ℝ) * sin x ^ 2 := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le ha.1.le] at hx
    have hs := sin_nonneg_of_nonneg_of_le_pi hx.1 (by linarith [hx.2,ha.2.1,pi_pos])
    change 2 * √(1 - cos x ^ 2) * -sin x = _
    rw [show 1 - cos x ^ 2 = sin x ^ 2 by linarith [sin_sq_add_cos_sq x], sqrt_sq hs]
    ring
  rw [e', intervalIntegral.integral_const_mul, integral_sin_sq, sin_zero]
  unfold A; ring

def sliceCap (a : ℝ) := Complex.measurableEquivRealProd.symm ⁻¹' cap (1,a)

lemma slice_iff (x y a : ℝ) :
    (x,y) ∈ sliceCap a ↔ x^2 + y^2 ≤ 1 ∧ cos a < x := by
  let z := Complex.measurableEquivRealProd.symm (x,y)
  have e : ‖z‖^2 = x^2 + y^2 := sq z
  have e' : dp 1 z = x := by simp [dp,z]
  change ‖z‖ ≤ 1 ∧ cos a < dp 1 z ↔ _
  rw [e']
  exact and_congr (by constructor <;> intro h <;> nlinarith [norm_nonneg z]) Iff.rfl

lemma slice_val {a : ℝ} (ha : Small a) (x : ℝ) :
    (∫ y : ℝ, (sliceCap a).indicator (1 : ℝ × ℝ → ℝ) (x,y)) =
      (Ioc (cos a) 1).indicator (fun x => 2 * √(1-x^2)) x := by
  by_cases hx : x ∈ Ioc (cos a) 1
  · have h : 0 ≤ 1-x^2 := by nlinarith [hx.1,hx.2,ha.2.2]
    let r := √(1-x^2)
    have hr : 0 ≤ r := sqrt_nonneg _
    have hr' : r^2 = 1-x^2 := sq_sqrt h
    have e (y : ℝ) : (x,y) ∈ sliceCap a ↔ y ∈ Icc (-r) r := by
      rw [slice_iff, and_iff_left hx.1, mem_Icc]
      constructor
      · intro hy; constructor <;> nlinarith
      · rintro ⟨h₁,h₂⟩; nlinarith
    have eq : (fun y : ℝ => (sliceCap a).indicator (1 : ℝ × ℝ → ℝ) (x,y)) =
        (Icc (-r) r).indicator (1 : ℝ → ℝ) := by
      funext y
      simp only [indicator, e, Pi.one_apply]
    rw [indicator_of_mem hx, eq, integral_indicator_one measurableSet_Icc, Real.volume_real_Icc,
      max_eq_left (by linarith)]
    unfold r; ring
  · have hn (y : ℝ) : (x,y) ∉ sliceCap a := by
      rw [slice_iff]
      exact fun h => hx ⟨h.2, by nlinarith [h.1, sq_nonneg y]⟩
    simp only [indicator_of_notMem hx, indicator_of_notMem (hn _), integral_zero]

lemma area_cap (c : Cut) (hc : Valid c) : volume.real (cap c) = A c.2 := by
  let a := c.2
  have h := Complex.volume_preserving_equiv_real_prod.symm Complex.measurableEquivRealProd
  have e : volume (sliceCap a) = volume (cap c) := by
    rw [cap_rot c hc]
    exact h.measure_preimage_equiv (cap (1,a))
  have ms : MeasurableSet (sliceCap a) := (cap_ms _).preimage h.measurable
  have hf : volume (sliceCap a) ≠ ⊤ := by
    rw [e]
    exact ne_top_of_le_ne_top disk_comp.measure_ne_top (measure_mono fun _ hx => hx.1)
  have hi : Integrable ((sliceCap a).indicator (1 : ℝ × ℝ → ℝ)) volume :=
    (integrableOn_const (C := (1:ℝ)) hf).integrable_indicator ms
  have e' : volume.real (cap c) = volume.real (sliceCap a) := congrArg ENNReal.toReal e.symm
  rw [e', ← integral_indicator_one ms, Measure.volume_eq_prod, integral_prod _ hi]
  rw [← cap_integral hc.2, intervalIntegral.integral_of_le (cos_le_one _),
    ← integral_indicator measurableSet_Ioc]
  exact integral_congr_ae (Filter.Eventually.of_forall (slice_val hc.2))

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

lemma area_trim (L : List Cut) (h : Good L) :
    volume.real (trim L) = volume.real disk - (L.map (fun c => A c.2)).sum := by
  induction L with
  | nil => simp [show trim [] = disk by ext; simp [trim]]
  | cons c L ih =>
    obtain ⟨hc,_,hl⟩ := cons_good h
    rw [(remove_cap h).2, measureReal_sdiff (remove_cap h).1 (cap_ms c)
      (trim_comp L).measure_ne_top, ih hl, area_cap c hc, List.map_cons, List.sum_cons]
    ring

def loss (c : Cut) (u : ℂ) : ℝ :=
  if dp c.1 u ≤ cos c.2 then 0
  else 1 - (cos c.2 * dp c.1 u + sin c.2 * |det c.1 u|)

lemma small_sin {a : ℝ} (h : Small a) : 0 < sin a :=
  sin_pos_of_pos_of_lt_pi h.1 (by linarith [h.2.1,pi_pos])

lemma cut_bound {c : Cut} (hc : Valid c) {u : ℂ} (hu : ‖u‖ = 1)
    (ha : cos c.2 < dp c.1 u) {z : ℂ} (hz : z ∈ disk)
    (hz' : dp c.1 z ≤ cos c.2) :
    dp u z ≤ cos c.2 * dp c.1 u + sin c.2 * |det c.1 u| := by
  have hn : ‖z‖ ≤ 1 := hz
  have hi := small_sin hc.2
  have hp : 0 < cos c.2 := by linarith [hc.2.2.2]
  have heu := pyth hc.1 u
  rw [hu] at heu
  have hv : |det c.1 u| ≤ sin c.2 := by
    nlinarith [sin_sq_add_cos_sq c.2, sq_abs (det c.1 u)]
  have hg : cos c.2 * dp c.1 z + sin c.2 * |det c.1 z| ≤ 1 := by
    nlinarith [pyth hc.1 z, sq_abs (det c.1 z), sin_sq_add_cos_sq c.2,
      sq_nonneg (cos c.2 - dp c.1 z), sq_nonneg (sin c.2 - |det c.1 z|), norm_nonneg z]
  rw [split_dp hc.1 u z]
  have h := le_abs_self (det c.1 u * det c.1 z)
  rw [abs_mul] at h
  have h' := mul_nonneg (sub_nonneg.mpr ha.le) (sub_nonneg.mpr hz')
  by_cases hm : sin c.2 ≤ |det c.1 z|
  · nlinarith [sin_sq_add_cos_sq c.2, mul_nonneg (sub_nonneg.mpr hv) (sub_nonneg.mpr hm)]
  · have hk := mul_nonneg (abs_nonneg (det c.1 u)) (sub_nonneg.mpr (le_of_not_ge hm))
    nlinarith [mul_nonneg hp.le (sub_nonneg.mpr hz')]

lemma endpt {c : Cut} (hc : Valid c) (u : ℂ) :
    ∃ z ∈ disk, dp c.1 z = cos c.2 ∧
      dp u z = cos c.2 * dp c.1 u + sin c.2 * |det c.1 u| := by
  let r := if 0 ≤ det c.1 u then sin c.2 else -sin c.2
  let z := turn c.1 hc.1 (⟨cos c.2,r⟩ : ℂ)
  have hz : ‖z‖ = 1 := by
    rw [show z = _ from rfl, LinearIsometryEquiv.norm_map]
    apply unit
    change cos c.2 ^ 2 + r^2 = 1
    unfold r; split <;> nlinarith [cos_sq_add_sin_sq c.2]
  have hx : dp c.1 z = cos c.2 := by
    have h := dp_map (turn c.1 hc.1) 1 (⟨cos c.2,r⟩ : ℂ)
    rw [turn_one] at h
    exact h.trans (by simp [dp])
  refine ⟨z,hz.le,hx,?_⟩
  change dp u (c.1 * (⟨cos c.2,r⟩ : ℂ)) = _
  have he : dp u (c.1 * (⟨cos c.2,r⟩ : ℂ)) =
      cos c.2 * dp c.1 u + r * det c.1 u := by
    simp only [dp,det,Complex.mul_re,Complex.mul_im]; ring
  rw [he]
  unfold r
  split
  · next h => rw [abs_of_nonneg h]
  · next h => rw [abs_of_neg (lt_of_not_ge h)]; ring

lemma sum_zero {L : List Cut} {u : ℂ} (hn : ∀ d ∈ L, dp d.1 u ≤ cos d.2) :
    (L.map (fun d => loss d u)).sum = 0 := by
  induction L with
  | nil => rfl
  | cons c L ih =>
    rw [List.forall_mem_cons] at hn
    rw [List.map_cons,List.sum_cons,ih hn.2,add_zero,loss,if_pos hn.1]

lemma single_loss {L : List Cut} (h : Good L) {u : ℂ} (hu : ‖u‖ = 1)
    {c : Cut} (hc : c ∈ L) (he : cos c.2 < dp c.1 u) :
    (L.map (fun d => loss d u)).sum = loss c u := by
  induction L with
  | nil => simp at hc
  | cons d L ih =>
    obtain ⟨hd,hs,hL⟩ := cons_good h
    rw [List.map_cons,List.sum_cons]
    rcases List.mem_cons.mp hc with rfl | hc
    · rw [sum_zero (fun e ee => apart hd (hL.1 e ee) (hs e ee) hu.le he.le), add_zero]
    · have h' := apart (hL.1 c hc) hd (spaced_symm (hs c hc)) hu.le he.le
      rw [ih hL hc, loss, if_pos h', zero_add]

def height (L : List Cut) (u : ℂ) := 1 - (L.map (fun c => loss c u)).sum

lemma support (L : List Cut) (h : Good L) (u : ℂ) (hu : ‖u‖ = 1) :
    (∀ z ∈ trim L, dp u z ≤ height L u) ∧ ∃ z ∈ trim L, dp u z = height L u := by
  unfold height
  by_cases hh : ∀ d ∈ L, dp d.1 u ≤ cos d.2
  · rw [sum_zero hh, sub_zero]
    exact ⟨fun z hz => (dp_le hu z).trans hz.1, u, ⟨hu.le,hh⟩, by rw [dp_self,hu]; norm_num⟩
  push Not at hh
  obtain ⟨c,hc,he⟩ := hh
  rw [single_loss h hu hc he, loss, if_neg (not_le_of_gt he), sub_sub_cancel]
  obtain ⟨z,hz,e,e'⟩ := endpt (h.1 c hc) u
  refine ⟨fun w hw => cut_bound (h.1 c hc) hu he hw.1 (hw.2 c hc), z, ⟨hz,?_⟩, e'⟩
  intro d hd
  by_cases hd' : c = d
  · subst d; exact e.le
  let _ : Std.Symm Spaced := ⟨fun _ _ => spaced_symm⟩
  exact apart (h.1 c hc) (h.1 d hd) (h.2.forall hc hd hd') hz e.ge

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

def bump (a t : ℝ) : ℝ :=
  if cos t ≤ cos a then 0 else 1 - (cos a * cos t + sin a * |sin t|)

lemma loss_bump (c : Cut) (hc : Valid c) (t : ℝ) :
    loss c (E t) = bump c.2 (t - c.1.arg) := by
  have h : dp c.1 (E t) = cos (t - c.1.arg) := by
    conv_lhs => rw [← asE hc.1]
    simp only [dp, E, cos_sub]; ring
  have h' : det c.1 (E t) = sin (t - c.1.arg) := by
    conv_lhs => rw [← asE hc.1]
    simp only [det, E, sin_sub]; ring
  rw [loss, h, h']; rfl

lemma bump_cont {a : ℝ} (ha : Small a) : Continuous (bump a) := by
  unfold bump
  refine continuous_if_le continuous_cos continuous_const continuousOn_const (by fun_prop) ?_
  intro t ht
  have e : |sin t| = sin a := by
    nlinarith [sq_abs (sin t), sin_sq_add_cos_sq t, sin_sq_add_cos_sq a, congrArg (fun x => x^2) ht,
      small_sin ha, abs_nonneg (sin t)]
  rw [e,ht]
  nlinarith [sin_sq_add_cos_sq a]

lemma bump_pos_half {a : ℝ} (ha : Small a) :
    (∫ t in (0:ℝ)..π, bump a t) = a - sin a := by
  have h₁ : (∫ t in (0:ℝ)..a, bump a t) = ∫ t in (0:ℝ)..a, (1 - cos (a-t)) := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le ha.1.le] at hx
    rcases hx.2.eq_or_lt with rfl | h
    · simp [bump]
    · have hp : a ≤ π := by linarith [ha.2.1,pi_pos]
      have ht := cos_lt_cos_of_nonneg_of_le_pi hx.1 hp h
      change bump a x = 1 - cos (a-x)
      rw [bump, if_neg (not_le_of_gt ht), abs_of_nonneg
        (sin_nonneg_of_nonneg_of_le_pi hx.1 (h.le.trans hp)), cos_sub]
  have h₂ : (∫ t in a..π, bump a t) = 0 := by
    have hp : a ≤ π := by linarith [ha.2.1,pi_pos]
    rw [show (∫ t in a..π, bump a t) = ∫ _t in a..π, (0:ℝ) from ?_]
    · simp
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le hp] at hx
    exact if_pos (cos_le_cos_of_nonneg_of_le_pi ha.1.le hx.2 hx.1)
  rw [← intervalIntegral.integral_add_adjacent_intervals
    ((bump_cont ha).intervalIntegrable (0:ℝ) a) ((bump_cont ha).intervalIntegrable a π),
    h₁,h₂, add_zero, intervalIntegral.integral_sub
      (intervalIntegrable_const) ((show Continuous fun x => cos (a-x) by fun_prop).intervalIntegrable _ _),
    intervalIntegral.integral_const, intervalIntegral.integral_comp_sub_left cos a, integral_cos]
  simp

lemma integral_bump {a : ℝ} (ha : Small a) :
    (∫ t in -π..π, bump a t) = P a := by
  have he : (∫ t in -π..0, bump a t) = a - sin a := by
    rw [← bump_pos_half ha]
    have h := intervalIntegral.integral_comp_neg (a:=0) (b:=π) (bump a)
    rw [neg_zero] at h
    rw [← h]
    apply intervalIntegral.integral_congr
    intro x _
    simp [bump]
  rw [← intervalIntegral.integral_add_adjacent_intervals
    ((bump_cont ha).intervalIntegrable (-π) 0) ((bump_cont ha).intervalIntegrable 0 π),
    he,bump_pos_half ha,P]; ring

lemma int_loss (c : Cut) (hc : Valid c) :
    (∫ t in -π..π, loss c (E t)) = P c.2 := by
  have h : Function.Periodic (bump c.2) (2*π) := by
    intro t
    simp only [bump, cos_add_two_pi, sin_add_two_pi]
  have e := h.intervalIntegral_add_eq (-π - c.1.arg) (-π)
  rw [show -π - c.1.arg + 2 * π = π - c.1.arg by ring,
    show -π + 2 * π = π by ring] at e
  simp_rw [loss_bump c hc]
  rw [intervalIntegral.integral_comp_sub_right (bump c.2) _, e, integral_bump hc.2]

lemma cont_loss (c : Cut) (hc : Valid c) : Continuous (fun t => loss c (E t)) := by
  simp_rw [loss_bump c hc]
  exact (bump_cont hc.2).comp (continuous_id.sub continuous_const)

lemma continuous_ht (L : List Cut) (h : Good L) : Continuous fun t => height L (E t) := by
  induction L with
  | nil => simp [height, continuous_const]
  | cons c l ih =>
    have e (t : ℝ) : height (c::l) (E t) = height l (E t) - loss c (E t) := by
      simp only [height,List.map_cons,List.sum_cons]; ring
    simp_rw [e]
    exact (ih (cons_good h).2.2).sub (cont_loss c (cons_good h).1)

lemma int_ht (L : List Cut) (h : Good L) :
    (∫ t in -π..π, height L (E t)) = 2*π - (L.map (fun c => P c.2)).sum := by
  induction L with
  | nil => simp [height,intervalIntegral.integral_const]; ring
  | cons c l ih =>
    obtain ⟨hc,_,hl⟩ := cons_good h
    have e (t : ℝ) : height (c::l) (E t) = height l (E t) - loss c (E t) := by
      simp only [height,List.map_cons,List.sum_cons]; ring
    simp_rw [e]
    rw [intervalIntegral.integral_sub ((continuous_ht l hl).intervalIntegrable _ _)
        ((cont_loss c hc).intervalIntegrable _ _), ih hl, int_loss c hc, List.map_cons,List.sum_cons]
    ring

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

def Far (x y : ℂ) := |dp x y| ≤ 9999/10000
def Nice (L : List Cut) := (∀ c ∈ L, Valid c) ∧ L.Pairwise (fun c d => Far c.1 d.1)
def mirror (c : Cut) : Cut := (-c.1, c.2)
def both (L : List Cut) := L.flatMap (fun c => [c,mirror c])
def lens (L : List Cut) := trim (both L)

lemma far_symm {x y : ℂ} (h : Far x y) : Far y x := by
  unfold Far at *; rwa [dp_comm]

lemma valid_mirror (c : Cut) (hc : Valid c) : Valid (mirror c) :=
  ⟨(norm_neg _).trans hc.1,hc.2⟩

lemma both_good {L : List Cut} (h : Nice L) : Good (both L) := by
  constructor
  · intro d hd
    obtain ⟨c,hc,hd⟩ := List.mem_flatMap.mp hd
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hd
    rcases hd with rfl|rfl
    · exact h.1 _ hc
    · exact valid_mirror _ (h.1 _ hc)
  · induction L with
    | nil => exact List.Pairwise.nil
    | cons c l ih =>
      rcases h with ⟨hv,hw⟩
      rw [List.forall_mem_cons] at hv
      rw [List.pairwise_cons] at hw
      change List.Pairwise Spaced (c :: mirror c :: both l)
      have bothsep (d : Cut) (hd : d ∈ both l) :
          Spaced c d ∧ Spaced (mirror c) d := by
        obtain ⟨e,he,hd⟩ := List.mem_flatMap.mp hd
        obtain ⟨hl,hr⟩ := abs_le.mp (hw.1 e he)
        simp only [List.mem_cons,List.not_mem_nil,or_false] at hd
        rcases hd with rfl|rfl <;> simp only [Spaced,mirror,dp_neg,neg_dp] <;>
          constructor <;> linarith
      rw [List.pairwise_cons, List.forall_mem_cons, List.pairwise_cons]
      refine ⟨⟨?_,fun d hd => (bothsep d hd).1⟩,
        fun d hd => (bothsep d hd).2, ih ⟨hv.2,hw.2⟩⟩
      simp only [Spaced,mirror,dp_neg,dp_self,hv.1.1]; norm_num

lemma mem_lens {z : ℂ} (L : List Cut) :
    z ∈ lens L ↔ ‖z‖ ≤ 1 ∧ ∀ c ∈ L, |dp c.1 z| ≤ cos c.2 := by
  change (‖z‖ ≤ 1 ∧ ∀ d ∈ both L, dp d.1 z ≤ cos d.2) ↔ _
  refine and_congr_right fun _ => ⟨?_,?_⟩
  · intro h c hc
    have hl := h (mirror c) (List.mem_flatMap.mpr ⟨c,hc,by simp⟩)
    simp only [mirror,neg_dp] at hl
    exact abs_le.mpr ⟨by linarith, h c (List.mem_flatMap.mpr ⟨c,hc,by simp⟩)⟩
  · intro h d hd
    obtain ⟨c,hc,hd⟩ := List.mem_flatMap.mp hd
    obtain ⟨hl,hr⟩ := abs_le.mp (h c hc)
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hd
    rcases hd with rfl | rfl
    · exact hr
    · simp only [mirror,neg_dp]; linarith

lemma lens_neg {L : List Cut} {z : ℂ} (h : z ∈ lens L) : -z ∈ lens L := by
  simpa only [mem_lens,norm_neg,dp_neg,abs_neg] using h

lemma lens_comp (L : List Cut) : IsCompact (lens L) := trim_comp _
lemma lens_body {L : List Cut} (h : Nice L) : Body (lens L) := trim_body (both_good h)

lemma rad_lens {L : List Cut} (h : Nice L) (t : ℝ) :
    rad (lens L) t = height (both L) (E t) := by
  obtain ⟨hb,z,hz,he⟩ := support _ (both_good h) _ (unitE t)
  have h1 (x : ℂ) (hx : x ∈ lens L) : proj t x ≤ height (both L) (E t) := hb x hx
  have h2 (x : ℂ) (hx : x ∈ lens L) : -proj t x ≤ height (both L) (E t) := by
    change -dp (E t) x ≤ _
    rw [← dp_neg]
    exact hb _ (lens_neg hx)
  have ht : 0 ≤ height (both L) (E t) := by linarith [h1 z hz,h2 z hz]
  unfold rad
  apply le_antisymm
  · apply (div_le_iff₀ (by norm_num : (0:ℝ) < 2)).mpr
    apply Metric.diam_le_of_forall_dist_le (by positivity)
    rintro _ ⟨x,hx,rfl⟩ _ ⟨y,hy,rfl⟩
    rw [Real.dist_eq, abs_le]
    constructor <;> linarith [h1 x hx,h1 y hy,h2 x hx,h2 y hy]
  · have hbb := ((lens_comp L).image (f := proj t) (by unfold proj; fun_prop)).isBounded
    have hd := Metric.dist_le_diam_of_mem hbb (mem_image_of_mem _ hz)
      (mem_image_of_mem _ (lens_neg hz))
    have e1 : proj t z = height (both L) (E t) := he
    have e2 : proj t (-z) = -proj t z := dp_neg (E t) z
    rw [Real.dist_eq,e2,e1,abs_of_nonneg (by linarith)] at hd
    linarith

lemma rad_int {L : List Cut} (h : Nice L) :
    IntervalIntegrable (rad (lens L)) volume (-π) π := by
  rw [show rad (lens L) = fun t => height (both L) (E t) from funext (rad_lens h)]
  exact (continuous_ht _ (both_good h)).intervalIntegrable _ _

def cost (f : ℝ → ℝ) (L : List Cut) := (L.map (fun c => f c.2)).sum

lemma both_cost (f : ℝ → ℝ) (L : List Cut) : cost f (both L) = 2 * cost f L := by
  unfold cost
  induction L with
  | nil => simp [both]
  | cons c l ih =>
    rw [show both (c::l) = c :: mirror c :: both l from rfl]
    simp only [List.map_cons,List.sum_cons,ih,mirror]
    ring

lemma perim_lens {L : List Cut} (h : Nice L) :
    perimeter (lens L) = 2*π - 2 * cost P L := by
  change (∫ t in -π..π, rad (lens L) t) = _
  simp_rw [rad_lens h]
  rw [int_ht _ (both_good h), ← both_cost P L]; rfl

lemma area_lens {L : List Cut} (h : Nice L) :
    volume.real (lens L) = volume.real disk - 2 * cost A L := by
  rw [lens, area_trim _ (both_good h), ← both_cost A L]; rfl

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

open Filter Topology

/-
Choose the deep angle b, first arranging that its perimeter cost is *exactly*
twice that of a shallower angle a. The derivative ratio A'/P' is 1 + cos,
strictly decreasing, so its area cost is less than twice as large. A slight
decrease of a now gives both strict inequalities.
-/
lemma cos_gap {x : ℝ} (hx : 0 < x) (hy : x ≤ π) : 0 < 1 - cos x := by
  simpa only [cos_zero,sub_pos] using cos_lt_cos_of_nonneg_of_le_pi le_rfl hy hx

lemma derP (x : ℝ) : HasDerivAt P (2 * (1 - cos x)) x := by
  exact ((hasDerivAt_id' x).sub (hasDerivAt_sin x)).const_mul 2

def H (a x : ℝ) := A x - (1 + cos a) * P x

lemma derH (a x : ℝ) :
    deriv (H a) x = 2 * (1 - cos x) * (cos x - cos a) := by
  have h := ((hasDerivAt_id' x).sub ((hasDerivAt_sin x).mul (hasDerivAt_cos x))).sub
    ((derP x).const_mul (1 + cos a))
  refine h.deriv.trans ?_
  nlinarith [sin_sq_add_cos_sq x]

lemma cross : ∃ a b : ℝ, Small a ∧ Small b ∧ 2 * P a < P b ∧ A b < 2 * A a := by
  have hi : {x | 999999/1000000 < cos x} ∈ 𝓝[>] (0:ℝ) := by
    apply nhdsWithin_le_nhds
    exact (isOpen_lt continuous_const continuous_cos).mem_nhds (by simp; norm_num)
  obtain ⟨b,hb,hb'⟩ := (Filter.inter_mem (Ioo_mem_nhdsGT (half_pos pi_pos)) hi
    |> Filter.nonempty_of_mem)
  have hb0 := hb.1
  have hbπ : b ≤ π := by linarith [hb.2,pi_pos]
  have hmono : StrictMonoOn P (Icc 0 b) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (by unfold P; fun_prop) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(derP x).deriv]
    exact mul_pos (by norm_num) (cos_gap hx.1 (hx.2.le.trans hbπ))
  have hp : 0 < P b := mul_pos (by norm_num) (sub_pos.mpr (sin_lt hb0))
  have hzero : P 0 = 0 := by simp [P]
  obtain ⟨a,ha,ha'⟩ := intermediate_value_Ioo hb0.le
    (f := P) (by unfold P; fun_prop)
    (show P b/2 ∈ Ioo (P 0) (P b) from ⟨by linarith,by linarith⟩)
  have hinc : StrictMonoOn (H a) (Icc 0 a) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (by unfold H A P; fun_prop) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [derH]
    have hh := ha.2.le.trans hbπ
    exact mul_pos (mul_pos (by norm_num) (cos_gap hx.1 (hx.2.le.trans hh)))
      (sub_pos.mpr (cos_lt_cos_of_nonneg_of_le_pi hx.1.le hh hx.2))
  have hdec : StrictAntiOn (H a) (Icc a b) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (by unfold H A P; fun_prop) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [derH]
    have hh := hx.2.le.trans hbπ
    exact mul_neg_of_pos_of_neg
      (mul_pos (by norm_num) (cos_gap (ha.1.trans hx.1) hh))
      (sub_neg.mpr (cos_lt_cos_of_nonneg_of_le_pi ha.1.le hh hx.1))
  have hv := hinc (left_mem_Icc.mpr ha.1.le) (right_mem_Icc.mpr ha.1.le) ha.1
  have hw := hdec (left_mem_Icc.mpr ha.2.le) (right_mem_Icc.mpr ha.2.le) ha.2
  have hx : A b < 2 * A a := by
    have h0 : H a 0 = 0 := by simp [H, A, hzero]
    rw [h0] at hv
    unfold H at hv hw
    rw [ha'] at hv hw
    linarith
  have ht : {x | A b < 2 * A x} ∈ 𝓝[<] a := by
    apply nhdsWithin_le_nhds
    exact (isOpen_lt continuous_const (by unfold A; fun_prop :
      Continuous (fun x => 2 * A x))).mem_nhds hx
  obtain ⟨s,hs,hs'⟩ := (Filter.inter_mem (Ioo_mem_nhdsLT ha.1) ht
    |> Filter.nonempty_of_mem)
  have hsb := hs.2.trans ha.2
  have hsp := hmono ⟨hs.1.le,hsb.le⟩ ⟨ha.1.le,ha.2.le⟩ hs.2
  have hbc : 999999/1000000 ≤ cos b := le_of_lt hb'
  refine ⟨s,b,⟨hs.1, hsb.trans hb.2, hbc.trans
    (cos_le_cos_of_nonneg_of_le_pi hs.1.le hbπ hsb.le)⟩,⟨hb.1,hb.2,hbc⟩,?_,hs'⟩
  linarith

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

def spin (U : ℂ ≃ₗᵢ[ℝ] ℂ) (L : List Cut) : List Cut :=
  L.map (fun c => (U c.1, c.2))

lemma spin_lens (U : ℂ ≃ₗᵢ[ℝ] ℂ) (L : List Cut) : U '' lens L = lens (spin U L) := by
  ext z
  obtain ⟨z,rfl⟩ := U.surjective z
  rw [U.injective.mem_set_image,mem_lens,mem_lens,U.norm_map]
  simp only [spin, List.forall_mem_map, dp_map]

lemma lens_append (K L : List Cut) : lens (K ++ L) = lens K ∩ lens L := by
  ext z
  simp only [mem_lens, mem_inter_iff, List.forall_mem_append]
  tauto

lemma lens_sub {J L : List Cut} (h : ∀ c ∈ J, c ∈ L) : lens L ⊆ lens J := by
  intro z hz
  rw [mem_lens] at hz ⊢
  exact ⟨hz.1, fun c hc => hz.2 c (h c hc)⟩

lemma placed {K L J : List Cut} {U : ℂ ≃ₗᵢ[ℝ] ℂ}
    (h : ∀ c, c ∈ K ++ spin U L ↔ c ∈ J) :
    overlap (lens K) (lens L) U 0 = lens J := by
  have e : lens (K ++ spin U L) = lens J :=
    Subset.antisymm (lens_sub fun c hc => (h c).mpr hc) (lens_sub fun c hc => (h c).mp hc)
  rw [← e,lens_append,← spin_lens,overlap]
  simp

lemma lens_mid {x y : ℂ} {L : List Cut} (hx : x ∈ lens L) (hy : y ∈ lens L) :
    (1/2:ℝ) • (x-y) ∈ lens L := by
  have h : Convex ℝ (lens L) := trim_cvx _
  rw [sub_eq_add_neg, smul_add]
  exact h hx (lens_neg hy) (by norm_num) (by norm_num) (by norm_num)

lemma recenter {K L J : List Cut} {U : ℂ ≃ₗᵢ[ℝ] ℂ} {t : ℂ}
    (h : ∀ c ∈ J, c ∈ K ++ spin U L)
    (x : ℂ) (hx : x ∈ overlap (lens K) (lens L) U t)
    (y : ℂ) (hy : y ∈ overlap (lens K) (lens L) U t) :
    (1/2:ℝ) • (x-y) ∈ lens J := by
  apply lens_sub h
  rw [lens_append,← spin_lens]
  refine ⟨lens_mid hx.1 hy.1,?_⟩
  rcases hx.2 with ⟨w,hw,rfl⟩
  rcases hy.2 with ⟨v,hv,rfl⟩
  exact ⟨_,lens_mid hw hv,by simp only [map_smul,map_sub,add_sub_add_right_eq_sub]⟩

lemma ov_comp (K L : List Cut) (U : ℂ ≃ₗᵢ[ℝ] ℂ) (t : ℂ) :
    IsCompact (overlap (lens K) (lens L) U t) :=
  (lens_comp K).inter ((lens_comp L).image (U.continuous.add continuous_const))

lemma area_upper {K L J : List Cut} {U : ℂ ≃ₗᵢ[ℝ] ℂ} (t : ℂ)
    (hn : Nice J) (hs : ∀ c ∈ J, c ∈ K ++ spin U L) :
    volume.real (overlap (lens K) (lens L) U t) ≤ volume.real disk - 2 * cost A J := by
  rw [← area_lens hn]
  exact bm_diff (ov_comp _ _ _ _) (lens_comp _) (recenter hs)

lemma perim_upper {K L J : List Cut} {U : ℂ ≃ₗᵢ[ℝ] ℂ} (t : ℂ)
    (hn : Nice J) (hs : ∀ c ∈ J, c ∈ K ++ spin U L) :
    perimeter (overlap (lens K) (lens L) U t) ≤ 2 * π - 2 * cost P J := by
  rw [← perim_lens hn]
  exact perim_diff (lens_comp _) (recenter hs) (rad_int hn)

lemma lens_diam {L : List Cut} {u : ℂ} (hu : ‖u‖ = 1) (he : u ∈ lens L) :
    Metric.diam (lens L) = 2 := by
  apply le_antisymm
  · apply Metric.diam_le_of_forall_dist_le (by norm_num)
    intro x hx y hy
    rw [dist_eq_norm]
    linarith [(mem_lens _).mp hx |>.1,(mem_lens _).mp hy |>.1,norm_sub_le x y]
  · have h := Metric.dist_le_diam_of_mem (lens_comp L).isBounded he (lens_neg he)
    rwa [dist_eq_norm, sub_neg_eq_add, ← two_smul ℝ u, norm_smul, hu,
      Real.norm_eq_abs, abs_of_pos (by norm_num : (0:ℝ) < 2), mul_one] at h

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

lemma nearby_aux {x y z : ℂ} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1)
    (h : 9999/10000 < dp x y) : |dp x z| ≤ |dp y z| + 1/50 := by
  have h₀ : ‖x-y‖ < 1/50 := by nlinarith [dp_sq x y]
  have h₁ := dp_le hz (x-y)
  have h₂ := dp_le hz (y-x)
  rw [dp_sub,dp_comm z x,dp_comm z y] at h₁
  rw [dp_sub,dp_comm z x,dp_comm z y,norm_sub_rev] at h₂
  rw [abs_le]
  constructor <;> linarith [le_abs_self (dp y z),neg_le_abs (dp y z)]

lemma nearby {x y z : ℂ} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1)
    (h : ¬ Far x y) : |dp x z| ≤ |dp y z| + 1/50 := by
  unfold Far at h
  rcases lt_abs.mp (lt_of_not_ge h) with h | h
  · exact nearby_aux hx hy hz h
  · have hv : 9999/10000 < dp x (-y) := by rw [dp_neg];linarith
    simpa only [neg_dp,abs_neg] using nearby_aux hx ((norm_neg _).trans hy) hz hv

/-- Two near coincidences cannot bridge the gap between our shallow-axis
correlations with the real and imaginary axes. -/
lemma mismatch {x y s t : ℂ} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hs : ‖s‖ = 1)
    (ht : ‖t‖ = 1) (h₁ : 4/5 ≤ |dp x s|) (h₂ : |dp y t| ≤ 3/5)
    (h : ¬ Far x y) : Far s t := by
  by_contra hn
  have hv := nearby hx hy hs h
  have hw := nearby hs ht hy hn
  rw [dp_comm s y, dp_comm t y] at hw
  linarith

def p : ℂ := ⟨12/13,5/13⟩
def q : ℂ := ⟨4/5,3/5⟩
def y : ℂ := Complex.I
def shallow (a : ℝ) : List Cut := [(p,a),(q,a)]
def K (a b : ℝ) : List Cut := (1,b) :: shallow a
def L (a b : ℝ) : List Cut := (y,b) :: shallow a

@[simp] lemma np : ‖p‖ = 1 := unit (by norm_num [p])
@[simp] lemma nq : ‖q‖ = 1 := unit (by norm_num [q])
@[simp] lemma ny : ‖y‖ = 1 := Complex.norm_I

lemma pq : Far p q := by norm_num [p,q,Far,dp]
lemma xp : Far 1 p := by norm_num [p,Far,dp]
lemma xq : Far 1 q := by norm_num [q,Far,dp]
lemma yp : Far y p := by norm_num [y,p,Far,dp]
lemma yq : Far y q := by norm_num [y,q,Far,dp]
lemma xy : Far 1 y := by norm_num [y,Far,dp]
lemma hp : 4/5 ≤ |dp 1 p| := by norm_num [p,dp]
lemma hq : 4/5 ≤ |dp 1 q| := by norm_num [q,dp]
lemma lp : |dp y p| ≤ 3/5 := by norm_num [p,y,dp]
lemma lq : |dp y q| ≤ 3/5 := by norm_num [q,y,dp]

lemma niceK {a b : ℝ} (ha : Small a) (hb : Small b) : Nice (K a b) := by
  simp [K,shallow,Nice,Valid,ha,hb,xp,xq,pq]

lemma niceL {a b : ℝ} (ha : Small a) (hb : Small b) : Nice (L a b) := by
  simp [L,shallow,Nice,Valid,ha,hb,yp,yq,pq]

lemma diamK {a b : ℝ} (ha : Small a) (hb : Small b) : Metric.diam (lens (K a b)) = 2 := by
  apply lens_diam ny
  simp only [mem_lens, K, shallow, List.forall_mem_cons, List.not_mem_nil,
    IsEmpty.forall_iff, implies_true, and_true]
  norm_num [y,dp,p,q]
  all_goals first | exact le_rfl | (repeat' apply And.intro) <;> linarith [ha.2.2,hb.2.2]

lemma diamL {a b : ℝ} (ha : Small a) (hb : Small b) : Metric.diam (lens (L a b)) = 2 := by
  apply lens_diam (norm_one : ‖(1:ℂ)‖ = 1)
  simp only [mem_lens, L, shallow, List.forall_mem_cons, List.not_mem_nil,
    IsEmpty.forall_iff, implies_true, and_true]
  norm_num [y,dp,p,q]
  all_goals first | exact le_rfl | (repeat' apply And.intro) <;> linarith [ha.2.2,hb.2.2]

end
end Chord

namespace Chord
open OMA.S_mo_413124 MeasureTheory Set Real
open scoped Real ENNReal
noncomputable section

abbrev Motion := ℂ ≃ₗᵢ[ℝ] ℂ
def four (a b : ℝ) (v s t : ℂ) : List Cut := [(1,b),(v,b),(s,a),(t,a)]
def five (a b : ℝ) (U : Motion) : List Cut := [(1,b),(p,a),(q,a),(U p,a),(U q,a)]

lemma farU (U : Motion) {v w : ℂ} (h : Far v w) : Far (U v) (U w) := by
  unfold Far at *; rwa [dp_map]

lemma nice4 {a b : ℝ} (ha : Small a) (hb : Small b) {v s t : ℂ}
    (hv : ‖v‖ = 1) (hs : ‖s‖ = 1) (ht : ‖t‖ = 1)
    (h1 : Far 1 v) (h2 : Far 1 s) (h3 : Far 1 t)
    (h4 : Far v s) (h5 : Far v t) (h6 : Far s t) :
    Nice (four a b v s t) := by
  simp [Nice, four, Valid, ha,hb,hv,hs,ht,h1,h2,h3,h4,h5,h6]

lemma five_nice {a b : ℝ} (ha : Small a) (hb : Small b) {U : Motion}
    (hu : ¬Far 1 (U y)) : Nice (five a b U) := by
  have h (s t : ℂ) (hs : ‖s‖ = 1) (ht : ‖t‖ = 1)
      (h₁ : 4/5 ≤ |dp 1 s|) (h₂ : |dp y t| ≤ 3/5) : Far s (U t) :=
    mismatch norm_one (by simp) hs (by simp [ht]) h₁ (by rwa [dp_map]) hu
  have h₀ : (4:ℝ)/5 ≤ |dp 1 1| := by norm_num [dp]
  simp [Nice, five, Valid, ha,hb,xp,xq,pq, farU U pq, h 1 p norm_one np h₀ lp,
    h 1 q norm_one nq h₀ lq, h p p np np hp lp, h p q np nq hp lq,
    h q p nq np hq lp, h q q nq nq hq lq]

def shift : Motion := turn (-y) (by simp)

lemma shift_y : shift y = 1 := by
  change -Complex.I * Complex.I = 1
  rw [neg_mul, Complex.I_mul_I, neg_neg]

lemma centered_area (a b : ℝ) :
    overlap (lens (K a b)) (lens (L a b)) (LinearIsometryEquiv.refl ℝ ℂ) 0 =
    lens (four a b y p q) := by
  apply placed
  intro c
  simp [K,L,spin,shallow,four]; tauto

lemma centered_perim (a b : ℝ) :
    overlap (lens (K a b)) (lens (L a b)) shift 0 = lens (five a b shift) := by
  apply placed
  intro c
  simp [K,L,spin,shallow,five,shift_y]; tauto

lemma near_area {a b : ℝ} (ha : Small a) (hb : Small b)
    (hc : A b < 2*A a) {U : Motion} (hu : ¬Far 1 (U y)) (z : ℂ) :
    volume.real (overlap (lens (K a b)) (lens (L a b)) U z) <
    volume.real (overlap (lens (K a b)) (lens (L a b)) (LinearIsometryEquiv.refl ℝ ℂ) 0) := by
  have hv := area_upper (K := K a b) (L := L a b) (U := U) z (five_nice ha hb hu) (by
    intro c hc
    simp only [K,L,spin,shallow,five,List.map_cons,List.map_nil,List.mem_append,
      List.mem_cons,List.not_mem_nil] at hc ⊢
    tauto)
  rw [centered_area,area_lens (nice4 ha hb ny np nq xy xp xq yp yq pq)]
  simp only [cost,five,four,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil] at hv ⊢
  linarith

lemma far_perim {a b : ℝ} (ha : Small a) (hb : Small b)
    (hc : 2*P a < P b) {U : Motion} (hu : Far 1 (U y)) (z : ℂ) :
    perimeter (overlap (lens (K a b)) (lens (L a b)) U z) <
    perimeter (overlap (lens (K a b)) (lens (L a b)) shift 0) := by
  have hsh : ¬Far 1 (shift y) := by rw [shift_y]; norm_num [Far,dp]
  rw [centered_perim, perim_lens (five_nice ha hb hsh)]
  have aux (s t : ℂ) (hn : Nice (four a b (U y) s t))
      (hs : ∀ c ∈ four a b (U y) s t, c ∈ K a b ++ spin U (L a b)) :
      perimeter (overlap (lens (K a b)) (lens (L a b)) U z) <
        2*π - 2*cost P (five a b shift) := by
    have hv := perim_upper z hn hs
    simp only [cost,five,four,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil] at hv ⊢
    linarith
  by_cases h : Far (U y) p ∧ Far (U y) q
  · apply aux p q (nice4 ha hb (by simp) np nq hu xp xq h.1 h.2 pq)
    intro c he
    simp only [four,K,L,shallow,spin,List.mem_cons,List.not_mem_nil,List.map_cons,List.map_nil,
      List.mem_append] at he ⊢
    tauto
  have hh (t : ℂ) (ht : ‖t‖ = 1) (hlt : |dp y t| ≤ 3/5) : Far 1 (U t) := by
    by_contra he
    have hm (s : ℂ) (hs : ‖s‖ = 1) (hs' : 4/5 ≤ |dp 1 s|) : Far (U y) s :=
      far_symm (mismatch norm_one (by simp [ht]) hs (by simp) hs' (by
        rw [dp_map,dp_comm]; exact hlt) he)
    exact h ⟨hm p np hp,hm q nq hq⟩
  apply aux (U p) (U q) (nice4 ha hb (by simp) (by simp) (by simp) hu
    (hh p np lp) (hh q nq lq) (farU U yp) (farU U yq) (farU U pq))
  intro c he
  simp only [four,K,L,shallow,spin,List.mem_cons,List.not_mem_nil,List.map_cons,List.map_nil,
    List.mem_append] at he ⊢
  tauto

end
end Chord

open OMA.S_mo_413124 MeasureTheory Chord in
theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_413124.main) := by
  intro claim
  obtain ⟨a,b,ha,hb,hp',ha'⟩ := cross
  have hk := niceK ha hb
  have hl := niceL ha hb
  have hv : volume (lens (K a b)) = volume (lens (L a b)) := by
    apply (ENNReal.toReal_eq_toReal_iff' (lens_comp _).measure_ne_top
      (lens_comp _).measure_ne_top).mp
    change volume.real (lens (K a b)) = volume.real (lens (L a b))
    rw [area_lens hk, area_lens hl]; rfl
  have he : perimeter (lens (K a b)) = perimeter (lens (L a b)) := by
    rw [perim_lens hk, perim_lens hl]; rfl
  obtain ⟨U,z,h₁,h₂⟩ := claim _ _ (lens_body hk) (lens_body hl) hv he
    ((diamK ha hb).trans (diamL ha hb).symm)
  by_cases h : Far 1 (U y)
  · exact (far_perim ha hb hp' h z).not_ge (h₂ shift 0)
  · exact (near_area ha hb ha' h z).not_ge
      (ENNReal.toReal_mono (ov_comp _ _ U z).measure_ne_top
        (h₁ (LinearIsometryEquiv.refl ℝ ℂ) 0))

