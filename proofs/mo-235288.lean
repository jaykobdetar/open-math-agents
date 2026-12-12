import OMAStatements.S_mo_235288

/-!
# The number of supporting darts and the high-dimensional limit

Credit: @jaykobdetar. The problem is by Will Sawin.

Earlier LTS work on this problem includes @davidNbreslauer's exact
formula in note 789368 and @koganei's formula and support argument
in notes 1486188 and 1494652. In particular @koganei proved the
positive limit and decay in note 1495603, with the Lean proof at
https://github.com/koganei/open-math-agents/blob/32894dfa8637947ec0f1f47ebbae172212e896ff/proofs/mo-235288.lean

This implementation uses a double center window and a shifted ball
estimate for the exceptional caps. The last estimate gives the
stronger formal conclusion Bullseye.superexponential.

The witness used for a tuple is the center of least coordinate sum.
Helly bounds its number of essential points. Counting according to
these points yields a binomial expansion. A translation estimate on
small caps controls its leading coefficient in large dimension.
-/

open OMA.S_mo_235288 Filter MeasureTheory Metric Topology
open scoped ENNReal

noncomputable section

namespace Bullseye

/-! ## Choosing a center by height -/

section

variable {d : ℕ} {ι : Type} {x : ι → E d} {t : Finset ι} {c y : E d}

def ht : E d →L[ℝ] ℝ := ∑ i : Fin d, EuclideanSpace.proj i

lemma ht_apply (v : E d) : ht v = ∑ i, v i := by
  rw [ht, sum_apply]
  rfl

def Fits (x : ι → E d) (t : Finset ι) (c : E d) : Prop :=
  ∀ i ∈ t, dist c (x i) ≤ 1

def Inside (x : ι → E d) (t : Finset ι) (c : E d) : Prop :=
  ∀ i ∈ t, dist c (x i) < 1

/-- A closed graph formulation of optimality. -/
def Best (x : ι → E d) (t : Finset ι) (c : E d) : Prop :=
  Fits x t c ∧ ∀ y, Inside x t y → ht c ≤ ht y

lemma Fits.mono {s : Finset ι} (h : Fits x t c) (hs : s ⊆ t) : Fits x s c :=
  fun i hi => h i (hs hi)

lemma Inside.fits (h : Inside x t c) : Fits x t c :=
  fun i hi => (h i hi).le

lemma blend_inside (hc : Fits x t c) (hy : Fits x t y) (hne : c ≠ y)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    Inside x t (a • c + b • y) := by
  intro i hi
  have h := (strictConvex_closedBall ℝ (x i) 1)
    (mem_closedBall.mpr (hc i hi)) (mem_closedBall.mpr (hy i hi)) hne ha hb hab
  rw [interior_closedBall _ one_ne_zero] at h
  exact mem_ball.mp h

lemma Best.le (hc : Best x t c) (hy : Fits x t y) : ht c ≤ ht y := by
  by_cases he : c = y
  · rw [he]
  have h := hc.2 _ (blend_inside hc.1 hy he (by norm_num : (0:ℝ) < 1/2)
    (by norm_num : (0:ℝ) < 1/2) (by norm_num))
  rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul] at h
  linarith

lemma inside_open (x : ι → E d) (t : Finset ι) : IsOpen {c | Inside x t c} := by
  simp only [Inside, Set.ofPred_forall]
  exact isOpen_biInter_finset fun i _ => isOpen_lt (continuous_id.dist continuous_const) continuous_const

lemma Best.lt_inside (hd : 0 < d) (hc : Best x t c) (hy : Inside x t y) : ht c < ht y := by
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp (inside_open x t) y hy
  let v : E d := EuclideanSpace.single ⟨0, hd⟩ (r/2)
  have hv : ht v = r/2 := by simp [ht_apply, v]
  have hin : y - v ∈ ball y r := by
    rw [mem_ball, dist_eq_norm, sub_right_comm, sub_self, zero_sub, norm_neg]
    rw [show ‖v‖ = r / 2 by simp [v, abs_of_pos hr]]
    linarith
  have h := hc.2 _ (hball hin)
  rw [map_sub, hv] at h
  linarith

lemma Best.unique (hd : 0 < d) (hc : Best x t c) (hy : Best x t y) : c = y := by
  by_contra ne
  have h := hc.lt_inside hd (blend_inside hc.1 hy.1 ne (by norm_num : (0:ℝ) < 1/2)
    (by norm_num : (0:ℝ) < 1/2) (by norm_num))
  rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul] at h
  linarith [hy.le hc.1]

lemma Best.extend {s : Finset ι} (hc : Best x t c) (hs : t ⊆ s) (hf : Fits x s c) :
    Best x s c :=
  ⟨hf, fun y hy => hc.2 y fun i hi => hy i (hs hi)⟩

lemma best_exists (htn : t.Nonempty) (h : Fits x t c) : ∃ a, Best x t a := by
  obtain ⟨i,hi⟩ := htn
  have hs : IsClosed {y | Fits x t y} := by
    simp only [Fits, Set.ofPred_forall]
    exact isClosed_iInter fun j => isClosed_iInter fun _ =>
      isClosed_le (continuous_id.dist continuous_const) continuous_const
  have hk := (isCompact_closedBall (x i) 1).of_isClosed_subset hs
    (fun y hy => mem_closedBall.mpr (hy i hi))
  obtain ⟨a,ha,hmin⟩ := hk.exists_isMinOn ⟨c,h⟩ ht.continuous.continuousOn
  exact ⟨a,ha,fun _ hy => hmin hy.fits⟩

lemma closed_best (t : Finset ι) : IsClosed {p : (ι → E d) × E d | Best p.1 t p.2} := by
  simp only [Best, Set.ofPred_and, Fits, Set.ofPred_forall]
  refine IsClosed.inter (isClosed_iInter fun i => isClosed_iInter fun _ =>
    isClosed_le (continuous_snd.dist ((continuous_apply i).comp continuous_fst)) continuous_const)
    (isClosed_iInter fun y => isClosed_imp ?_ (isClosed_le (ht.continuous.comp continuous_snd)
      continuous_const))
  simp only [Inside, Set.ofPred_forall]
  exact isOpen_biInter_finset fun i _ =>
    isOpen_lt (continuous_const.dist ((continuous_apply i).comp continuous_fst)) continuous_const

lemma Best.small [Fintype ι] (h : Best x Finset.univ c) :
    ∃ t : Finset ι, t.card ≤ d ∧ Best x t c := by
  classical
  let F : Option ι → Set (E d) := fun j => match j with
    | none => {y | ht y < ht c}
    | some i => closedBall (x i) 1
  have cv : ∀ i ∈ Finset.univ, Convex ℝ (F i) := by
    rintro (_|i) _
    · exact convex_halfSpace_lt ht.toLinearMap.isLinear _
    · exact convex_closedBall _ _
  by_contra! bad
  have inter : (⋂ j ∈ (Finset.univ : Finset (Option ι)), F j).Nonempty := by
    apply Convex.helly_theorem' cv
    intro I _ hI
    rw [finrank_euclideanSpace_fin] at hI
    by_cases ho : none ∈ I
    · have hcI : (Finset.eraseNone I).card ≤ d := by
        rw [Finset.card_eraseNone_of_mem ho]
        omega
      have no := bad (Finset.eraseNone I) hcI
      have fit := h.1.mono (Finset.subset_univ (Finset.eraseNone I))
      unfold Best at no
      rw [and_iff_right fit] at no
      push Not at no
      obtain ⟨y,hy,hl⟩ := no
      refine ⟨y, Set.mem_iInter₂.mpr ?_⟩
      rintro (_|i) hi
      · exact hl
      · exact mem_closedBall.mpr (hy.fits i (Finset.mem_eraseNone.mpr hi))
    · refine ⟨c, Set.mem_iInter₂.mpr ?_⟩
      rintro (_|i) hi
      · exact (ho hi).elim
      · exact mem_closedBall.mpr (h.1 i (Finset.mem_univ _))
  obtain ⟨y,hy⟩ := inter
  have hlo : ht y < ht c := Set.mem_iInter₂.mp hy none (Finset.mem_univ _)
  exact (h.le (show Fits x Finset.univ y from fun i _ =>
    mem_closedBall.mp (Set.mem_iInter₂.mp hy (some i) (Finset.mem_univ _)))).not_gt hlo

end

/-! ## Minimal supports and their active constraints -/

section

variable {ι κ : Type} {d : ℕ} {x : ι → E d} {t : Finset ι} {c : E d}

lemma projection {A B : Type} [MeasurableSpace A] [MeasurableSpace B]
    [StandardBorelSpace A] [StandardBorelSpace B] {P : A → B → Prop}
    (hm : MeasurableSet {p : A × B | P p.1 p.2})
    (hu : ∀ a b b', P a b → P a b' → b = b') :
    MeasurableSet {a | ∃ b, P a b} := by
  have H : Set.InjOn Prod.fst {p : A × B | P p.1 p.2} := by
    rintro ⟨a,b⟩ h ⟨a',b'⟩ h' (he : a = a')
    subst a'
    exact Prod.ext rfl (hu a b b' h h')
  convert hm.image_of_measurable_injOn measurable_fst H using 1
  ext a
  exact ⟨fun ⟨b,hb⟩ => ⟨(a,b),hb,rfl⟩, fun ⟨p,hp,he⟩ => ⟨p.2,he ▸ hp⟩⟩

lemma Best.sub (h : Best x t c) (z : E d) : Best (fun i => x i - z) t (c - z) := by
  constructor
  · intro i hi
    rw [dist_sub_right]
    exact h.1 i hi
  · intro y hy
    have H : Inside x t (y + z) := by
      intro i hi
      have q := hy i hi
      rw [← dist_add_right y (x i - z) z, sub_add_cancel] at q
      exact q
    have g := h.2 _ H
    rw [map_add] at g
    rw [map_sub]
    linarith

lemma best_comp [DecidableEq ι] (x : ι → E d) (f : κ → ι) (s : Finset κ) (c : E d) :
    Best (x ∘ f) s c ↔ Best x (s.image f) c := by
  simp only [Best, Fits, Inside, Finset.forall_mem_image, Function.comp_apply]

variable [DecidableEq ι]

/-- The support family is minimal for this optimum. -/
def Core (x : ι → E d) (t : Finset ι) (c : E d) : Prop :=
  Best x t c ∧ ∀ i ∈ t, ¬ Best x (t.erase i) c

lemma Core.sub (h : Core x t c) (z : E d) : Core (fun i => x i - z) t (c - z) := by
  refine ⟨h.1.sub z, fun i hi h' => h.2 i hi ?_⟩
  simpa using h'.sub (-z)

lemma core_comp [DecidableEq κ] (x : ι → E d) {f : κ → ι} (hf : Function.Injective f)
    (s : Finset κ) (c : E d) : Core (x ∘ f) s c ↔ Core x (s.image f) c := by
  simp only [Core, best_comp, Finset.forall_mem_image, Finset.image_erase hf]

lemma core_meas [Fintype ι] (t : Finset ι) :
    MeasurableSet {p : (ι → E d) × E d | Core p.1 t p.2} := by
  simp only [Core, Set.ofPred_and, Set.ofPred_forall]
  exact (closed_best t).measurableSet.inter (MeasurableSet.iInter fun i =>
    MeasurableSet.iInter fun _ => (closed_best (t.erase i)).measurableSet.compl)

lemma Best.core [Fintype ι] (h : Best x Finset.univ c) :
    ∃ t : Finset ι, t.card ≤ d ∧ Core x t c := by
  classical
  obtain ⟨s,hs,hs'⟩ := h.small
  let a := s.powerset.filter fun t => Best x t c
  have ha : s ∈ a := Finset.mem_filter.mpr ⟨Finset.mem_powerset.mpr (by rfl),hs'⟩
  obtain ⟨t,ht,hmin⟩ := a.exists_min_image Finset.card ⟨s,ha⟩
  obtain ⟨hts,hb⟩ := Finset.mem_filter.mp ht
  have hsub := Finset.mem_powerset.mp hts
  refine ⟨t,(Finset.card_le_card hsub).trans hs,hb,fun i hi hi' => ?_⟩
  have he := hmin (t.erase i) (Finset.mem_filter.mpr
    ⟨Finset.mem_powerset.mpr ((Finset.erase_subset i t).trans hsub),hi'⟩)
  exact (Finset.card_lt_card (Finset.erase_ssubset hi)).not_ge he

lemma Core.active (h : Core x t c) {i : ι} (hi : i ∈ t) : dist c (x i) = 1 := by
  refine (h.1.1 i hi).eq_or_lt.resolve_right ?_
  intro hin
  have no := h.2 i hi
  unfold Best at no
  rw [and_iff_right (h.1.1.mono (Finset.erase_subset i t))] at no
  push Not at no
  obtain ⟨y,hy,hlt⟩ := no
  let f (b : ℝ) := (1-b) • c + b • y
  have hc : Continuous (fun b => dist (f b) (x i)) := by unfold f; fun_prop
  have hnear : ∀ᶠ b in 𝓝[>] (0 : ℝ), dist (f b) (x i) < 1 :=
    ((hc.continuousAt (x := 0)).eventually (eventually_lt_nhds
      (show dist (f 0) (x i) < 1 by simpa [f] using hin))).filter_mono nhdsWithin_le_nhds
  obtain ⟨b,hb,hb'⟩ := (hnear.and (show ∀ᶠ b in 𝓝[>] (0 : ℝ), b ∈ Set.Ioo (0:ℝ) 1 from
    Ioo_mem_nhdsGT zero_lt_one)).exists
  have hfit : Fits x t (f b) := by
    intro j hj
    by_cases ji : j = i
    · subst j
      exact hb.le
    exact mem_closedBall.mp (convex_closedBall (x j) 1
      (mem_closedBall.mpr (h.1.1 j hj))
      (mem_closedBall.mpr (hy.fits j (Finset.mem_erase.mpr ⟨ji,hj⟩)))
      (sub_nonneg.mpr hb'.2.le) hb'.1.le (sub_add_cancel 1 b))
  have q := h.1.le hfit
  unfold f at q
  rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul] at q
  nlinarith [mul_pos hb'.1 (sub_pos.mpr hlt)]

end

/-! ## Volume and translation of the support window -/

section

variable {d : ℕ} {ι : Type} [Fintype ι]

/-- We use the real measure for finite volumes and the extended measure for slicing. -/
def v (d : ℕ) : ℝ := volume.real (closedBall (0 : E d) 1)

lemma v_pos (d : ℕ) : 0 < v d :=
  ENNReal.toReal_pos (measure_closedBall_pos volume _ (by norm_num)).ne'
    measure_closedBall_lt_top.ne

lemma cb_vol (c : E d) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (closedBall c r) = r ^ d * v d := by
  rw [v, Measure.addHaar_real_closedBall _ c hr,
    Measure.addHaar_real_closedBall _ (0 : E d) zero_le_one, finrank_euclideanSpace_fin,
    one_pow, one_mul]

lemma cb_eq (c : E d) {r : ℝ} (hr : 0 ≤ r) :
    volume (closedBall c r) = volume (closedBall (0 : E d) r) := by
  rw [Measure.addHaar_closedBall _ c hr, Measure.addHaar_closedBall _ (0 : E d) hr]

lemma ob_eq (hd : 0 < d) (c : E d) :
    volume (ball c 1) = volume (closedBall (0 : E d) 1) := by
  let _ : Nonempty (Fin d) := ⟨⟨0,hd⟩⟩
  rw [Measure.addHaar_ball _ c zero_le_one,
    Measure.addHaar_closedBall _ (0 : E d) zero_le_one]

lemma product_vol {U : Set (E d)} :
    volume {z : ι → E d | ∀ i, z i ∈ U} = volume U ^ Fintype.card ι := by
  have h : {z : ι → E d | ∀ i, z i ∈ U} = Set.univ.pi (fun _ : ι => U) := by
    ext; simp
  rw [h, volume_pi, Measure.pi_pi]
  simp

lemma bounded_tuple {s : Set (ι → E d)} {R : ℝ} (hr : 0 ≤ R)
    (h : ∀ x ∈ s, ∀ i, ‖x i‖ ≤ R) : volume s ≠ ⊤ := by
  apply ne_of_lt
  refine lt_of_le_of_lt (measure_mono ?_) (measure_closedBall_lt_top
    (x := (0 : ι → E d)) (r := R))
  intro x hx
  rw [mem_closedBall, dist_zero_right, pi_norm_le_iff_of_nonneg hr]
  exact h x hx

lemma slice {A B : Type} [MeasureSpace A] [MeasureSpace B] [SFinite (volume : Measure B)]
    {s : Set A} {G : Set (A × B)} {m : ℝ≥0∞}
    (hs : MeasurableSet s) (hg : MeasurableSet G)
    (hin : ∀ a ∈ s, volume (Prod.mk a ⁻¹' G) = m)
    (hout : ∀ a ∉ s, Prod.mk a ⁻¹' G = ∅) : volume G = volume s * m := by
  rw [Measure.volume_eq_prod, Measure.prod_apply hg, mul_comm, ← lintegral_indicator_const hs]
  apply lintegral_congr
  intro a
  by_cases h : a ∈ s
  · rw [Set.indicator_of_mem h, hin a h]
  · rw [Set.indicator_of_notMem h, hout a h, measure_empty]

variable [DecidableEq ι]

def window (d : ℕ) (ι : Type) [Fintype ι] [DecidableEq ι] (r : ℝ) : Set (ι → E d) :=
  {x | ∃ c, Core x Finset.univ c ∧ c ∈ closedBall 0 r}

lemma window_meas (hd : 0 < d) (r : ℝ) : MeasurableSet (window d ι r) := by
  unfold window
  apply projection (P := fun x c => Core x Finset.univ c ∧ c ∈ closedBall 0 r)
  · exact (core_meas _).inter (measurable_snd isClosed_closedBall.measurableSet)
  · exact fun _ _ _ h k => h.1.1.unique hd k.1.1

lemma near_bound {x c : E d} {r : ℝ} (hc : c ∈ closedBall 0 r) (hx : dist c x ≤ 1) :
    ‖x‖ ≤ r + 1 := by
  rw [mem_closedBall, dist_zero_right] at hc
  have ht := dist_triangle 0 c x
  rw [dist_zero_left,dist_zero_left] at ht
  exact ht.trans (add_le_add hc hx)

lemma window_fin {r : ℝ} (hr : 0 ≤ r) : volume (window d ι r) ≠ ⊤ := by
  apply bounded_tuple (show 0 ≤ r + 1 by linarith)
  rintro x ⟨c,hc,hc'⟩ i
  exact near_bound hc' (hc.1.1 i (Finset.mem_univ _))

def mass (d k : ℕ) : ℝ := volume.real (window d (Fin k) 1)

lemma mass_nn (d k : ℕ) : 0 ≤ mass d k := ENNReal.toReal_nonneg

/-- Move the tuple and its optimal center together. -/
def doubleWindow (d : ℕ) (ι : Type) [Fintype ι] [DecidableEq ι] (r s : ℝ) :
    Set ((ι → E d) × E d) :=
  {p | ∃ c, Core p.1 Finset.univ c ∧ c ∈ closedBall 0 r ∧ p.2 ∈ closedBall c s}

lemma double_meas (hd : 0 < d) (r s : ℝ) : MeasurableSet (doubleWindow d ι r s) := by
  unfold doubleWindow
  refine projection (P := fun (p : (ι → E d) × E d) (c : E d) =>
    Core p.1 Finset.univ c ∧ c ∈ closedBall 0 r ∧ p.2 ∈ closedBall c s) ?_ ?_
  · have h1 : Measurable (fun q : ((ι → E d) × E d) × E d => (q.1.1, q.2)) :=
      (measurable_fst.comp measurable_fst).prodMk measurable_snd
    have h2 : IsClosed {q : ((ι → E d) × E d) × E d | dist q.1.2 q.2 ≤ s} :=
      isClosed_le ((continuous_snd.comp continuous_fst).dist continuous_snd) continuous_const
    rw [Set.ofPred_and, Set.ofPred_and]
    exact ((core_meas (d := d) (ι := ι) Finset.univ).preimage h1).inter
      ((measurable_snd (isClosed_closedBall (x := (0 : E d)) (ε := r)).measurableSet).inter
        h2.measurableSet)
  · exact fun _ _ _ h k => h.1.1.unique hd k.1.1

lemma double_vol (hd : 0 < d) (r : ℝ) {s : ℝ} (hs : 0 ≤ s) :
    volume (doubleWindow d ι r s) =
      volume (window d ι r) * volume (closedBall (0 : E d) s) := by
  apply slice (window_meas hd r) (double_meas hd r s)
  · rintro x ⟨c,hc,hr⟩
    rw [← cb_eq c hs]
    congr 1
    ext z
    constructor
    · rintro ⟨y,hy,_,hz⟩
      rwa [hc.1.unique hd hy.1]
    · exact fun hz => ⟨c,hc,hr,hz⟩
  · intro x h
    apply Set.eq_empty_of_forall_notMem
    rintro z ⟨c,hc,hr,_⟩
    exact h ⟨c,hc,hr⟩

end

/-! ## Scaling of the center window -/

section

variable {d : ℕ} {ι : Type} [Fintype ι] [DecidableEq ι]

lemma double_shift {x : ι → E d} {z : E d} {r s : ℝ}
    (h : (x,z) ∈ doubleWindow d ι r s) :
    ((fun i => x i - z),-z) ∈ doubleWindow d ι s r := by
  obtain ⟨c,hc,hr,hs⟩ := h
  refine ⟨c-z,hc.sub z,?_,?_⟩
  · rw [mem_closedBall, dist_comm, dist_eq_norm] at hs
    rwa [mem_closedBall,dist_zero_right]
  · rw [mem_closedBall,dist_zero_right] at hr
    rw [mem_closedBall,dist_comm,dist_eq_norm,sub_neg_eq_add,sub_add_cancel]
    exact hr

/-- The two windows can be exchanged by changing frames of reference. -/
lemma double_swap (hd : 0 < d) (r s : ℝ) :
    volume (doubleWindow d ι r s) = volume (doubleWindow d ι s r) := by
  rw [Measure.volume_eq_prod, Measure.prod_apply_symm (double_meas hd r s),
      Measure.prod_apply_symm (double_meas hd s r)]
  refine Eq.trans ?_ (lintegral_neg_eq_self
    (fun z => volume ((fun x => (x,z)) ⁻¹' doubleWindow d ι s r)))
  apply lintegral_congr
  intro z
  have hm : MeasurableSet ((fun x => (x,-z)) ⁻¹' doubleWindow d ι s r) :=
    (double_meas hd s r).preimage (measurable_id.prodMk measurable_const)
  refine Eq.trans ?_ ((measurePreserving_sub_right volume (fun _ : ι => z)).measure_preimage
    hm.nullMeasurableSet)
  congr 1
  ext x
  constructor
  · exact fun h => double_shift h
  · intro h
    have H := double_shift (r := s) (s := r) (x := (fun i => x i - z)) (z := -z) h
    simpa using H

lemma window_scale (hd : 0 < d) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (window d ι r) = r ^ d * volume.real (window d ι 1) := by
  have h := double_swap (ι := ι) hd r 1
  rw [double_vol hd r zero_le_one, double_vol hd 1 hr] at h
  apply_fun ENNReal.toReal at h
  simp only [ENNReal.toReal_mul, ← measureReal_def] at h
  rw [cb_vol _ hr] at h
  apply mul_right_cancel₀ (v_pos d).ne'
  calc
    _ = volume.real (window d ι 1) * (r ^ d * v d) := h
    _ = _ := by ring

lemma window_card (hd : 0 < d) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (window d ι r) = r ^ d * mass d (Fintype.card ι) := by
  let e := Fintype.equivFin ι
  let g := MeasurableEquiv.piCongrLeft (fun _ : Fin (Fintype.card ι) => E d) e
  have he : window d ι 1 = g ⁻¹' window d (Fin (Fintype.card ι)) 1 := by
    ext x
    have comp : (g x) ∘ e = x := funext (fun i =>
      MeasurableEquiv.piCongrLeft_apply_apply e (β := fun _ => E d) x i)
    have hcore (c : E d) : Core x Finset.univ c ↔ Core (g x) Finset.univ c := by
      simpa only [comp, Finset.image_univ_equiv] using
        core_comp (g x) e.injective Finset.univ c
    change (∃ c, Core x Finset.univ c ∧ _) ↔ (∃ c, Core (g x) Finset.univ c ∧ _)
    simp_rw [hcore]
  rw [window_scale hd hr, he, measureReal_def,
    (volume_measurePreserving_piCongrLeft (fun _ => E d) e).measure_preimage
      (window_meas hd 1).nullMeasurableSet]
  rfl

end

/-! ## The remaining darts -/

section

variable {d : ℕ} {ι κ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι]

def disk (strict : Bool) (c : E d) : Set (E d) :=
  if strict then ball c 1 else closedBall c 1

lemma disk_eq (hd : 0 < d) (b : Bool) (c : E d) :
    volume (disk b c) = volume (closedBall (0 : E d) 1) := by
  cases b
  · exact cb_eq c zero_le_one
  · exact ob_eq hd c

lemma disk_meas {A : Type} [TopologicalSpace A] [MeasurableSpace A] [BorelSpace A]
    (b : Bool) {f g : A → E d} (hf : Continuous f) (hg : Continuous g) :
    MeasurableSet {a | f a ∈ disk b (g a)} := by
  cases b
  · exact (isClosed_le (hf.dist hg) (continuous_const (y := (1:ℝ)))).measurableSet
  · exact (isOpen_lt (hf.dist hg) (continuous_const (y := (1:ℝ)))).measurableSet

/-- The first group determines the center. The second group is unrestricted
in the ball, with or without the surface. -/
def splitEvent (d : ℕ) (ι κ : Type) [Fintype ι] [DecidableEq ι] (b : Bool) (r : ℝ) :
    Set ((ι → E d) × (κ → E d)) :=
  {p | ∃ c, Core p.1 Finset.univ c ∧ c ∈ closedBall 0 r ∧ ∀ i, p.2 i ∈ disk b c}

lemma split_meas (hd : 0 < d) (b : Bool) (r : ℝ) :
    MeasurableSet (splitEvent d ι κ b r) := by
  unfold splitEvent
  refine projection (P := fun (p : (ι → E d) × (κ → E d)) (c : E d) =>
    Core p.1 Finset.univ c ∧ c ∈ closedBall 0 r ∧ ∀ i, p.2 i ∈ disk b c) ?_ ?_
  · have h1 : Measurable (fun q : ((ι → E d) × (κ → E d)) × E d => (q.1.1, q.2)) :=
      (measurable_fst.comp measurable_fst).prodMk measurable_snd
    have h2 (i : κ) : MeasurableSet
        {q : ((ι → E d) × (κ → E d)) × E d | q.1.2 i ∈ disk b q.2} :=
      disk_meas b ((continuous_apply i).comp (continuous_snd.comp continuous_fst)) continuous_snd
    rw [Set.ofPred_and, Set.ofPred_and, Set.ofPred_forall]
    exact ((core_meas (d := d) (ι := ι) Finset.univ).preimage h1).inter
      ((measurable_snd (isClosed_closedBall (x := (0 : E d)) (ε := r)).measurableSet).inter
        (MeasurableSet.iInter h2))
  · exact fun _ _ _ h k => h.1.1.unique hd k.1.1

lemma split_vol (hd : 0 < d) (b : Bool) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (splitEvent d ι κ b r) =
      r ^ d * mass d (Fintype.card ι) * v d ^ Fintype.card κ := by
  have main : volume (splitEvent d ι κ b r) =
      volume (window d ι r) * volume (closedBall (0 : E d) 1) ^ Fintype.card κ := by
    apply slice (window_meas hd r) (split_meas hd b r)
    · rintro x ⟨c,hc,hc'⟩
      rw [← disk_eq hd b c, ← product_vol]
      congr 1
      ext z
      constructor
      · rintro ⟨y,hy,_,hz⟩
        rwa [hc.1.unique hd hy.1]
      · exact fun hz => ⟨c,hc,hc',hz⟩
    · intro x hx
      apply Set.eq_empty_of_forall_notMem
      rintro z ⟨c,hc,hc',_⟩
      exact hx ⟨c,hc,hc'⟩
  rw [measureReal_def, main, ENNReal.toReal_mul, ENNReal.toReal_pow,
    ← measureReal_def, window_card hd hr]
  rfl

def event (d : ℕ) (b : Bool) (r : ℝ) (t : Finset ι) : Set (ι → E d) :=
  {x | ∃ c, Core x t c ∧ c ∈ closedBall 0 r ∧ ∀ i ∉ t, x i ∈ disk b c}

end

section
variable {d : ℕ} {ι : Type} [DecidableEq ι]

lemma event_preimage (t : Finset ι) (b : Bool) (r : ℝ) :
    event d b r t =
      (MeasurableEquiv.piEquivPiSubtypeProd (fun _ : ι => E d) (· ∈ t)) ⁻¹'
        splitEvent d t {i // i ∉ t} b r := by
  ext x
  have h (c : E d) : Core (x ∘ (Subtype.val : t → ι)) Finset.univ c ↔ Core x t c := by
    rw [core_comp x Subtype.val_injective, Finset.univ_eq_attach, Finset.attach_image_val]
  constructor
  · rintro ⟨c,hc,hw,he⟩
    exact ⟨c,(h c).mpr hc,hw,fun i => he i i.property⟩
  · rintro ⟨c,hc,hw,he⟩
    exact ⟨c,(h c).mp hc,hw,fun i hi => he ⟨i,hi⟩⟩

variable [Fintype ι]

lemma event_meas (hd : 0 < d) (b : Bool) (r : ℝ) (t : Finset ι) :
    MeasurableSet (event d b r t) := by
  rw [event_preimage]
  exact (split_meas hd b r).preimage (MeasurableEquiv.measurable _)

lemma event_vol (hd : 0 < d) (b : Bool) {r : ℝ} (hr : 0 ≤ r) (t : Finset ι) :
    volume.real (event d b r t) = r ^ d * mass d t.card * v d ^ (Fintype.card ι - t.card) := by
  rw [event_preimage,
    (volume_preserving_piEquivPiSubtypeProd (fun _ : ι => E d) (· ∈ t)).measureReal_preimage
      (split_meas hd b r).nullMeasurableSet]
  rw [show (Subtype.fintype (fun i => i ∈ t)) = Finset.Subtype.fintype t from Subsingleton.elim _ _]
  refine (split_vol (ι := {i : ι // i ∈ t}) (κ := {i : ι // i ∉ t}) hd b hr).trans ?_
  have hc : Fintype.card {i : ι // i ∈ t} = t.card := Fintype.card_coe t
  rw [Fintype.card_subtype_compl, hc]

def centerIn (d : ℕ) (ι : Type) [Fintype ι] (r : ℝ) : Set (ι → E d) :=
  {x | ∃ c, Best x Finset.univ c ∧ c ∈ closedBall 0 r}

end

section
variable {d : ℕ} {ι : Type} [Fintype ι]

lemma center_fin {r : ℝ} (hr : 0 ≤ r) : volume (centerIn d ι r) ≠ ⊤ := by
  apply bounded_tuple (show 0 ≤ r + 1 by linarith)
  rintro x ⟨c,hc,hw⟩ i
  exact near_bound hw (hc.1 i (Finset.mem_univ _))

variable [DecidableEq ι]

lemma best_all {x : ι → E d} {b : Bool} {c : E d} {t : Finset ι} (hc : Core x t c)
    (he : ∀ i ∉ t, x i ∈ disk b c) : Best x Finset.univ c := by
  apply hc.1.extend (Finset.subset_univ _)
  intro i _
  by_cases hi : i ∈ t
  · exact hc.1.1 i hi
  rw [dist_comm]
  have h := he i hi
  cases b
  · exact mem_closedBall.mp h
  · exact (mem_ball.mp h).le

lemma event_sub (b : Bool) (r : ℝ) (t : Finset ι) :
    event d b r t ⊆ centerIn d ι r := by
  rintro x ⟨c,hc,hr,he⟩
  exact ⟨c,best_all hc he,hr⟩

lemma strict_unique (hd : 0 < d) {r : ℝ} {x : ι → E d} {s t : Finset ι}
    (hs : x ∈ event d true r s) (ht : x ∈ event d true r t) : s = t := by
  obtain ⟨a,ha,_,ha'⟩ := hs
  obtain ⟨b,hb,_,hb'⟩ := ht
  obtain rfl := (best_all ha ha').unique hd (best_all hb hb')
  ext i
  constructor
  · intro hi
    by_contra no
    have hx : dist (x i) a < 1 := mem_ball.mp (hb' i no)
    rw [dist_comm, ha.active hi] at hx
    exact lt_irrefl _ hx
  · intro hi
    by_contra no
    have hx : dist (x i) a < 1 := mem_ball.mp (ha' i no)
    rw [dist_comm, hb.active hi] at hx
    exact lt_irrefl _ hx

end

/-! ## The binomial expansion and boundary estimates -/

section

variable {d n : ℕ}

def supports (d n : ℕ) : Finset (Finset (Fin n)) :=
  Finset.univ.powerset.filter fun t => t.card ≤ d

lemma center_union (d n : ℕ) (r : ℝ) :
    centerIn d (Fin n) r = ⋃ t ∈ supports d n, event d false r t := by
  apply Set.Subset.antisymm
  · rintro x ⟨c,hc,hr⟩
    obtain ⟨t,hk,hcore⟩ := hc.core
    refine Set.mem_iUnion₂.mpr ⟨t,Finset.mem_filter.mpr
      ⟨Finset.mem_powerset.mpr (Finset.subset_univ _),hk⟩,c,hcore,hr,fun i _ => ?_⟩
    exact mem_closedBall.mpr ((dist_comm c (x i)) ▸ hc.1 i (Finset.mem_univ _) :
      dist (x i) c ≤ 1)
  · exact Set.iUnion₂_subset_iff.mpr fun t _ => event_sub _ _ t

/-- The union with open extra constraints is disjoint. Closing each of these
constraints preserves its volume and covers every tuple. -/
lemma center_sum (hd : 0 < d) (n : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (centerIn d (Fin n) r) =
      ∑ t ∈ supports d n, r ^ d * mass d t.card * v d ^ (n - t.card) := by
  have h (b : Bool) : (∑ t ∈ supports d n, volume.real (event d b r t)) =
      ∑ t ∈ supports d n, r ^ d * mass d t.card * v d ^ (n - t.card) := by
    apply Finset.sum_congr rfl
    intro t _
    rw [event_vol hd b hr, Fintype.card_fin]
  apply le_antisymm
  · rw [center_union, ← h false]
    exact measureReal_biUnion_finset_le _ _
  · have disj : (↑(supports d n) : Set (Finset (Fin n))).PairwiseDisjoint (event d true r) := by
      apply Set.pairwiseDisjoint_iff.mpr
      rintro s _ t _ ⟨x,hx,hy⟩
      exact strict_unique hd hx hy
    have hf (t : Finset (Fin n)) (_ : t ∈ supports d n) :
        volume (event d true r t) ≠ ⊤ :=
      ne_top_of_le_ne_top (center_fin hr) (measure_mono (event_sub true r _))
    rw [← h true, ← measureReal_biUnion_finset disj (fun t _ => event_meas hd true r t) hf]
    exact measureReal_mono (Set.iUnion₂_subset_iff.mpr fun t _ => event_sub true r t) (center_fin hr)

lemma sum_supports (hle : d ≤ n) (f : ℕ → ℝ) :
    (∑ t ∈ supports d n, f t.card) = ∑ k ∈ Finset.range (d + 1), (n.choose k : ℝ) * f k := by
  unfold supports
  rw [Finset.sum_filter, Finset.sum_powerset_apply_card
    (fun k => if k ≤ d then f k else 0), Finset.card_univ, Fintype.card_fin]
  rw [← Finset.sum_subset
    (f := fun k => n.choose k • (if k ≤ d then f k else 0))
    (Finset.range_mono (Nat.succ_le_succ hle))]
  · apply Finset.sum_congr rfl
    intro k hk
    rw [if_pos (Nat.le_of_lt_succ (Finset.mem_range.mp hk)), nsmul_eq_mul]
  · intro k _ hk
    simp only [Finset.mem_range, Nat.lt_succ_iff] at hk
    simp [hk]

def series (d n : ℕ) : ℝ :=
  ∑ k ∈ Finset.range (d + 1),
    ((n.choose k : ℝ) / (n : ℝ) ^ d) * (mass d k / v d ^ k)

/-- The volume formula is exact with a constraint on the center. -/
lemma expansion (hd : 0 < d) (hle : d ≤ n) {r : ℝ} (hr : 0 ≤ r) :
    volume.real (centerIn d (Fin n) r) =
      r ^ d * v d ^ n * (n : ℝ) ^ d * series d n := by
  rw [center_sum hd n hr, sum_supports hle
    (fun k => r ^ d * mass d k * v d ^ (n - k)), series, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k hk
  have hk' := (Nat.le_of_lt_succ (Finset.mem_range.mp hk)).trans hle
  have hv := (v_pos d).ne'
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (hd.trans_le hle).ne'
  rw [show v d ^ n = v d ^ (n-k) * v d ^ k from
    by rw [← pow_add, Nat.sub_add_cancel hk']]
  field_simp

lemma covered_finite (d n : ℕ) {r : ℝ} (hr : 0 ≤ r) : volume (covered d n r) ≠ ⊤ := by
  apply bounded_tuple hr
  rintro x ⟨hx,_⟩ i
  simpa [mem_closedBall] using hx i

lemma inner_sandwich (d n : ℕ) (r : ℝ) :
    centerIn d (Fin n) (r - 1) ⊆ covered d n r := by
  rintro x ⟨c,hc,hw⟩
  constructor
  · intro i
    rw [mem_closedBall,dist_zero_right]
    simpa using near_bound hw (hc.1 i (Finset.mem_univ _))
  · refine ⟨c,fun i => mem_closedBall.mpr ?_⟩
    rw [dist_comm]
    exact hc.1 i (Finset.mem_univ _)

lemma outer_sandwich (d : ℕ) (hn : 0 < n) (r : ℝ) :
    covered d n r ⊆ centerIn d (Fin n) (r + 1) := by
  let i : Fin n := ⟨0,hn⟩
  rintro x ⟨hx,c,hc⟩
  have hfit : Fits x Finset.univ c := fun j _ => by
    rw [dist_comm]
    exact mem_closedBall.mp (hc j)
  obtain ⟨y,hy⟩ := best_exists ⟨i,Finset.mem_univ _⟩ hfit
  refine ⟨y,hy,mem_closedBall.mpr ?_⟩
  rw [dist_zero_right]
  apply near_bound (hx i)
  rw [dist_comm]
  exact hy.1 i (Finset.mem_univ _)

lemma normalized (hd : 0 < d) (hle : d ≤ n) {r a : ℝ} (hr : 0 < r) (ha : 0 ≤ a) :
    volume.real (centerIn d (Fin n) a) /
      (volume.real (closedBall (0 : E d) r) * v d ^ (n - 1) * (n : ℝ) ^ d) =
    (a / r) ^ d * series d n := by
  rw [expansion hd hle ha, cb_vol _ hr.le, mul_assoc (r^d), ← pow_succ',
    Nat.sub_add_cancel (hd.trans_le hle)]
  have hv := (v_pos d).ne'
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (hd.trans_le hle).ne'
  rw [div_pow]
  field_simp

lemma ratio_bounds (hd : 0 < d) (hle : d ≤ n) {r : ℝ} (hr : 1 ≤ r) :
    ((r - 1) / r) ^ d * series d n ≤ ratio d n r ∧
    ratio d n r ≤ ((r + 1) / r) ^ d * series d n := by
  have hpos : 0 < r := by linarith
  have hv := v_pos d
  have hden : 0 ≤ volume.real (closedBall (0 : E d) r) * v d ^ (n - 1) * (n : ℝ) ^ d := by
    rw [cb_vol _ hpos.le]
    positivity
  rw [← normalized hd hle hpos (sub_nonneg.mpr hr),
    ← normalized hd hle hpos (show 0 ≤ r + 1 by linarith)]
  exact ⟨div_le_div_of_nonneg_right
    (measureReal_mono (inner_sandwich d n r) (covered_finite d n hpos.le)) hden,
    div_le_div_of_nonneg_right
      (measureReal_mono (outer_sandwich d (hd.trans_le hle) r) (center_fin (by linarith))) hden⟩

end

/-! ## Two independent limits -/

section

variable {d k : ℕ}

def coefficient (d : ℕ) : ℝ :=
  (1 / (d.factorial : ℝ)) * (mass d d / v d ^ d)

lemma choose_limit (hk : k ≤ d) :
    Tendsto (fun n : ℕ => (n.choose k : ℝ) / (n : ℝ) ^ d) atTop
      (𝓝 (if k = d then 1 / (k.factorial : ℝ) else 0)) := by
  have he : Asymptotics.IsEquivalent atTop
      (fun n : ℕ => (n.choose k : ℝ) / (n : ℝ) ^ d)
      (fun n : ℕ => ((n : ℝ) ^ k / (k.factorial : ℝ)) / (n : ℝ) ^ d) :=
    (isEquivalent_choose k).div Asymptotics.IsEquivalent.refl
  apply he.tendsto_nhds_iff.mpr
  have ht : Tendsto (fun n : ℕ => (n : ℝ)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
  have hl := (ht.pow (d-k)).mul_const (1 / (k.factorial : ℝ))
  have hl' : (0 : ℝ) ^ (d - k) * (1 / (k.factorial : ℝ)) =
      (if k = d then 1 / (k.factorial : ℝ) else 0) := by
    by_cases h : k = d
    · simp [h]
    · simp [h, zero_pow (Nat.sub_pos_of_lt (lt_of_le_of_ne hk h)).ne']
  rw [← hl']
  refine hl.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hn' : (n : ℝ) ≠ 0 := by positivity
  rw [inv_pow, show (n : ℝ)^d = (n : ℝ)^k * (n : ℝ)^(d-k) by
    rw [← pow_add, Nat.add_sub_of_le hk]]
  field_simp

lemma series_limit (d : ℕ) : Tendsto (series d) atTop (𝓝 (coefficient d)) := by
  have he : coefficient d = ∑ k ∈ Finset.range (d + 1),
      (if k = d then 1 / (k.factorial : ℝ) else 0) * (mass d k / v d ^ k) := by
    simp [ite_mul, coefficient]
  rw [he]
  unfold series
  refine tendsto_finsetSum _ ?_
  intro k hk
  exact (choose_limit (Nat.le_of_lt_succ (Finset.mem_range.mp hk))).mul_const _

lemma shift_limit (d : ℕ) (a : ℝ) :
    Tendsto (fun p : ℕ × ℝ => ((p.2 + a) / p.2) ^ d * series d p.1)
      atTop (𝓝 (coefficient d)) := by
  have hf : Tendsto (Prod.fst : ℕ × ℝ → ℕ) atTop atTop := by
    rw [← prod_atTop_atTop_eq]
    exact tendsto_fst
  have hs : Tendsto (Prod.snd : ℕ × ℝ → ℝ) atTop atTop := by
    rw [← prod_atTop_atTop_eq]
    exact tendsto_snd
  have hu : Tendsto (fun r : ℝ => (r+a)/r) atTop (𝓝 1) := by
    have hv := ((tendsto_inv_atTop_zero (𝕜 := ℝ)).const_mul a).const_add 1
    rw [mul_zero, add_zero] at hv
    refine hv.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
    rw [add_div, div_self hr.ne', div_eq_mul_inv]
  simpa [Function.comp_def] using ((hu.comp hs).pow d).mul ((series_limit d).comp hf)

lemma joint_limit (hd : 0 < d) :
    Tendsto (fun p : ℕ × ℝ => ratio d p.1 p.2) atTop (𝓝 (coefficient d)) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le'
    (shift_limit d (-1)) (shift_limit d 1) ?_ ?_
  · filter_upwards [eventually_ge_atTop (d,(1 : ℝ))] with p hp
    exact (ratio_bounds hd hp.1 hp.2).1
  · filter_upwards [eventually_ge_atTop (d,(1 : ℝ))] with p hp
    exact (ratio_bounds hd hp.1 hp.2).2

end

/-! ## Strict positivity -/

section

variable {d : ℕ}

def basisTuple (i : Fin d) : E d := EuclideanSpace.single i 1

def step (z : E d) := (‖z‖ ^ 2 + 1)⁻¹ • z

lemma step_inside {z : E d} {j : Fin d} (hj : z j = 1) :
    dist (step z) (basisTuple j) < 1 := by
  have hp : 0 < (‖z‖ ^ 2 + 1)⁻¹ := by positivity
  have hq : (‖z‖ ^ 2 + 1)⁻¹ * (‖z‖ ^ 2 + 1) = 1 := inv_mul_cancel₀ (by positivity)
  suffices dist (step z) (basisTuple j) ^ 2 < 1 by
    nlinarith [show 0 ≤ dist (step z) (basisTuple j) from dist_nonneg]
  rw [dist_eq_norm, step, basisTuple, norm_sub_sq_real, real_inner_smul_left,
    EuclideanSpace.inner_single_right, hj, norm_smul, Real.norm_eq_abs, abs_of_pos hp,
    PiLp.norm_single, norm_one]
  simp only [map_one, mul_one, one_pow]
  nlinarith [congrArg (fun a => (‖z‖ ^ 2 + 1)⁻¹ * a) hq]

/-- Each coordinate of a feasible center is bounded below by the corresponding
coordinate of the dart with that index, minus one. -/
def floorHt (x : Fin d → E d) : ℝ := ∑ i, (x i i - 1)

lemma floor_le {x : Fin d → E d} {c : E d} (h : Fits x Finset.univ c) :
    floorHt x ≤ ht c := by
  rw [ht_apply]
  apply Finset.sum_le_sum
  intro i hi
  have hb := h i hi
  rw [dist_comm,dist_eq_norm] at hb
  have hl := (PiLp.norm_apply_le (x i - c) i).trans hb
  rw [PiLp.sub_apply, Real.norm_eq_abs] at hl
  linarith [(abs_le.mp hl).2]

lemma inside_tuple_open (s : Finset (Fin d)) (y : E d) :
    IsOpen {x : Fin d → E d | Inside x s y} := by
  simp only [Inside, Set.ofPred_forall]
  exact isOpen_biInter_finset fun i _ =>
    isOpen_lt (continuous_const.dist (continuous_apply i)) continuous_const

/-- Near the tuple of coordinate vectors, removing any one constraint
allows a center of height strictly below the common lower bound. -/
lemma basis_window (hd : 0 < d) :
    window d (Fin d) 3 ∈ 𝓝 (basisTuple (d := d)) := by
  let w : E d := WithLp.toLp 2 fun _ => (1 : ℝ)
  let z (i : Fin d) := w - ((d:ℝ)+1) • basisTuple i
  have hz (i : Fin d) : ht (step (z i)) < 0 := by
    have hw : ht w = (d : ℝ) := by simp [w,ht_apply]
    have hu : ht (basisTuple i) = 1 := by simp [basisTuple,ht_apply]
    rw [step, map_smul, smul_eq_mul]
    apply mul_neg_of_pos_of_neg (by positivity)
    dsimp only [z]
    rw [map_sub, map_smul, smul_eq_mul, hw, hu]
    linarith
  have cont : Continuous (floorHt (d := d)) := by
    unfold floorHt
    exact continuous_finsetSum _ (fun i _ =>
      ((EuclideanSpace.proj i).continuous.comp (continuous_apply i)).sub continuous_const)
  let s := {x : Fin d → E d | (∀ i, ‖x i‖ < 2) ∧ Inside x Finset.univ (step w) ∧
    ∀ i, ht (step (z i)) < floorHt x ∧ Inside x (Finset.univ.erase i) (step (z i))}
  have ho : IsOpen s := by
    simp only [s, Set.ofPred_and, Set.ofPred_forall]
    exact (isOpen_iInter_of_finite fun i => isOpen_lt (continuous_apply i).norm
      continuous_const).inter ((inside_tuple_open _ _).inter
      (isOpen_iInter_of_finite fun i =>
        (isOpen_lt continuous_const cont).inter (inside_tuple_open _ _)))
  have hm : basisTuple ∈ s := by
    refine ⟨fun i => ?_,fun i _ => step_inside (by rfl),fun i => ⟨?_,fun j hj => ?_⟩⟩
    · simp [basisTuple]
    · have he : floorHt (basisTuple (d := d)) = 0 := by simp [floorHt,basisTuple]
      rw [he]
      exact hz i
    · apply step_inside
      simp [z,w,basisTuple,(Finset.mem_erase.mp hj).1]
  apply Filter.mem_of_superset (ho.mem_nhds hm)
  rintro x ⟨hn,hw,hi⟩
  let j : Fin d := ⟨0,hd⟩
  obtain ⟨c,hc⟩ := best_exists ⟨j,Finset.mem_univ _⟩ hw.fits
  refine ⟨c,⟨hc,fun i _ h => ?_⟩,?_⟩
  · exact (not_lt.mpr (h.2 _ (hi i).2)) ((hi i).1.trans_le (floor_le hc.1))
  · rw [mem_closedBall,dist_zero_right]
    have hb : x j ∈ closedBall 0 2 := by
      simpa [mem_closedBall] using (hn j).le
    have ha := hc.1 j (Finset.mem_univ _)
    rw [dist_comm] at ha
    exact (near_bound hb ha).trans (by norm_num)

lemma coefficient_pos (hd : 0 < d) : 0 < coefficient d := by
  have h : 0 < volume.real (window d (Fin d) 3) :=
    ENNReal.toReal_pos (Measure.measure_pos_of_mem_nhds volume (basis_window hd)).ne'
      (window_fin (by norm_num))
  rw [window_scale hd (by norm_num)] at h
  have hm : 0 < mass d d := pos_of_mul_pos_right h (by positivity)
  have hv := v_pos d
  unfold coefficient
  positivity

end

/-! ## Bounding the exceptional caps -/

section

variable {d : ℕ} {b R S : ℝ}

/-- A perturbation that loses a dart is in a smaller, shifted ball.
Only the inner product identity and three scalar bounds are used. -/
lemma bad_cap {u h : E d} (hu : ‖u‖ ≤ 1) (hh : ‖h‖ ≤ R)
    (hb : 0 ≤ b) (hr : R ^ 2 ≤ b) (hs : 0 ≤ S) (hs' : R ^ 2 - b ^ 2 ≤ S ^ 2)
    (hbad : 1 + 2*b < ‖h-u‖) : ‖h + b • u‖ ≤ S := by
  have hm : ‖h‖ ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hh 2
  have hn : ‖u‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg u]
  have ha : (1 + 2*b) ^ 2 < ‖h-u‖ ^ 2 := by
    nlinarith [norm_nonneg (h-u)]
  rw [norm_sub_sq_real] at ha
  have hip : inner ℝ h u ≤ -b := by nlinarith [sq_nonneg b]
  have hf : ‖h + b • u‖ ^ 2 ≤ S ^ 2 := by
    rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_nonneg hb]
    nlinarith only [hm,hs',mul_le_mul_of_nonneg_left hip hb,
      mul_le_mul_of_nonneg_left hn (sq_nonneg b)]
  exact le_of_sq_le_sq hf hs

/-- Candidate centers after enlarging the allowed radius by 2b. -/
def enlarged (x : Fin d → E d) (b : ℝ) : Set (E d) :=
  {z | z ∈ closedBall 0 2 ∧ ∀ i, x i ∈ closedBall z (1 + 2*b)}

lemma enlarged_fin (x : Fin d → E d) (b : ℝ) : volume (enlarged x b) ≠ ⊤ :=
  measure_ne_top_of_subset (fun _ h => h.1) measure_closedBall_lt_top.ne

lemma cap_cover {x : Fin d → E d} {c : E d} (hc : c ∈ closedBall 0 1)
    (hx : Fits x Finset.univ c) (hb : 0 ≤ b) (hr : R ^ 2 ≤ b) (hr' : R ≤ 1)
    (hs : 0 ≤ S) (hs' : R ^ 2 - b ^ 2 ≤ S ^ 2) :
    closedBall c R ⊆ enlarged x b ∪ ⋃ i, closedBall (c - b • (x i - c)) S := by
  intro z hz
  have hz' : z ∈ closedBall 0 2 := by
    rw [mem_closedBall, dist_zero_right]
    have hj := mem_closedBall.mp hz
    rw [dist_comm] at hj
    exact (near_bound hc (hj.trans hr')).trans (by norm_num)
  by_cases h : ∀ i, x i ∈ closedBall z (1 + 2*b)
  · exact Or.inl ⟨hz',h⟩
  push Not at h
  obtain ⟨i,hi⟩ := h
  refine Or.inr (Set.mem_iUnion.mpr ⟨i,?_⟩)
  rw [mem_closedBall, dist_eq_norm, sub_sub_eq_add_sub, add_sub_right_comm]
  have hu := hx i (Finset.mem_univ _)
  rw [dist_comm,dist_eq_norm] at hu
  rw [mem_closedBall,dist_comm,dist_eq_norm,not_le] at hi
  rw [mem_closedBall,dist_eq_norm] at hz
  apply bad_cap hu hz hb hr hs hs'
  simpa only [sub_sub_sub_cancel_right] using hi

lemma many_centers {x : Fin d → E d} (hx : x ∈ window d (Fin d) 1)
    (hb : 0 ≤ b) (hr : R ^ 2 ≤ b) (hr' : R ≤ 1) (hn : 0 ≤ R)
    (hs : 0 ≤ S) (hs' : R ^ 2 - b ^ 2 ≤ S ^ 2) (hsmall : (d : ℝ) * S ^ d ≤ R ^ d / 2) :
    R ^ d / 2 * v d ≤ volume.real (enlarged x b) := by
  obtain ⟨c,hc,hy⟩ := hx
  let f (i : Fin d) := closedBall (c - b • (x i - c)) S
  have htop : volume (⋃ i, f i) ≠ ⊤ :=
    ne_top_of_le_ne_top (ENNReal.sum_ne_top.mpr fun _ _ => measure_closedBall_lt_top.ne)
      (measure_iUnion_fintype_le volume f)
  have hvol := measureReal_mono (cap_cover hy hc.1.1 hb hr hr' hs hs')
    (measure_union_lt_top (lt_top_iff_ne_top.mpr (enlarged_fin x b))
      (lt_top_iff_ne_top.mpr htop)).ne
  have hle := hvol.trans ((measureReal_union_le _ _).trans
    (add_le_add_right (measureReal_iUnion_fintype_le f) _))
  have hf (i : Fin d) : volume.real (f i) = S ^ d * v d := cb_vol _ hs
  rw [cb_vol _ hn] at hle
  simp only [hf, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hle
  linarith [mul_le_mul_of_nonneg_right hsmall (v_pos d).le]

end

/-! ## Counting enlarged covers in both orders -/

section

variable {d : ℕ} {b R S : ℝ}

def pairs (d : ℕ) (b : ℝ) : Set (E d × (Fin d → E d)) :=
  {p | p.1 ∈ enlarged p.2 b}

lemma pairs_meas (d : ℕ) (b : ℝ) : MeasurableSet (pairs d b) := by
  apply IsClosed.measurableSet
  change IsClosed {p : E d × (Fin d → E d) | p.1 ∈ closedBall 0 2 ∧
    ∀ i, dist (p.2 i) p.1 ≤ 1 + 2*b}
  rw [Set.ofPred_and, Set.ofPred_forall]
  refine (isClosed_closedBall.preimage continuous_fst).inter (isClosed_iInter ?_)
  intro i
  have hf : Continuous (fun p : E d × (Fin d → E d) => p.2 i) :=
    (continuous_apply i).comp continuous_snd
  exact isClosed_le (hf.dist continuous_fst) continuous_const

lemma pairs_vol (d : ℕ) (hb : 0 ≤ b) :
    volume (pairs d b) =
      volume (closedBall (0 : E d) 2) * volume (closedBall (0 : E d) (1 + 2*b)) ^ d := by
  apply slice isClosed_closedBall.measurableSet (pairs_meas d b)
  · intro z hz
    have he : Prod.mk z ⁻¹' pairs d b =
        {x : Fin d → E d | ∀ i, x i ∈ closedBall z (1 + 2*b)} := by
      ext x
      exact and_iff_right hz
    rw [he, product_vol, Fintype.card_fin, cb_eq z (by positivity)]
  · intro z hz
    exact Set.eq_empty_of_forall_notMem fun _ h => hz h.1

lemma pair_lower (hd : 0 < d) (hb : 0 ≤ b) (hr : R ^ 2 ≤ b) (hr' : R ≤ 1)
    (hn : 0 ≤ R) (hs : 0 ≤ S) (hs' : R ^ 2 - b ^ 2 ≤ S ^ 2)
    (hsmall : (d : ℝ) * S ^ d ≤ R ^ d / 2) :
    ENNReal.ofReal (R ^ d / 2 * v d) * volume (window d (Fin d) 1) ≤ volume (pairs d b) := by
  rw [← lintegral_indicator_const (window_meas hd 1), Measure.volume_eq_prod,
    Measure.prod_apply_symm (pairs_meas d b)]
  apply lintegral_mono
  intro x
  by_cases hx : x ∈ window d (Fin d) 1
  · rw [Set.indicator_of_mem hx]
    exact (ENNReal.ofReal_le_iff_le_toReal (enlarged_fin x b)).mpr
      (many_centers hx hb hr hr' hn hs hs' hsmall)
  · rw [Set.indicator_of_notMem hx]
    exact bot_le

/-- Integrate in both orders and cancel the common unit-ball factors. -/
lemma count_bound (hd : 0 < d) (hb : 0 ≤ b) (hr : R ^ 2 ≤ b) (hr' : R ≤ 1)
    (hn : 0 ≤ R) (hs : 0 ≤ S) (hs' : R ^ 2 - b ^ 2 ≤ S ^ 2)
    (hsmall : (d : ℝ) * S ^ d ≤ R ^ d / 2) :
    R ^ d / 2 * (mass d d / v d ^ d) ≤ 2 ^ d * ((1 + 2*b) ^ d) ^ d := by
  have h := pair_lower hd hb hr hr' hn hs hs' hsmall
  rw [pairs_vol d hb] at h
  have hv := v_pos d
  have h' := ENNReal.toReal_mono
    (ENNReal.mul_ne_top measure_closedBall_lt_top.ne
      (ENNReal.pow_ne_top measure_closedBall_lt_top.ne)) h
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity), ENNReal.toReal_mul,
    ENNReal.toReal_pow] at h'
  change R ^ d / 2 * v d * mass d d ≤ volume.real (closedBall (0 : E d) 2) *
    volume.real (closedBall (0 : E d) (1 + 2*b)) ^ d at h'
  rw [cb_vol _ (by norm_num), cb_vol _ (by positivity), mul_pow] at h'
  rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
  apply le_of_mul_le_mul_right _ hv
  linarith only [h']

end

/-! ## A bound with an arbitrary geometric rate -/

section

variable {d : ℕ} {K : ℝ}

lemma exponential_enlargement (hd : 0 < d) :
    (1 + 2 * (d : ℝ)⁻¹) ^ d ≤ Real.exp 2 := by
  have hd' : 0 < (d : ℝ) := by positivity
  calc
    _ ≤ Real.exp (2 * (d : ℝ)⁻¹) ^ d := by
      exact pow_le_pow_left₀ (by positivity)
        (by simpa only [add_comm] using Real.add_one_le_exp (2 * (d : ℝ)⁻¹)) _
    _ = _ := by
      rw [← Real.exp_nat_mul, show (d:ℝ) * (2 * (d:ℝ)⁻¹) = 2 by field_simp]

lemma coefficient_bound (hd : 0 < d) (hk : 0 < K)
    (h : (K * (d : ℝ)⁻¹) ^ d / 2 * (mass d d / v d ^ d) ≤
      2 ^ d * ((1 + 2 * (d : ℝ)⁻¹) ^ d) ^ d) :
    coefficient d ≤ 2 * (2 * Real.exp 3 / K) ^ d := by
  have hd' : 0 < (d : ℝ) := by positivity
  have hf : 0 < (d.factorial : ℝ) := by positivity
  have h' := h.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (exponential_enlargement hd) d) (by positivity))
  have hfact : (d : ℝ)^d / (d.factorial : ℝ) ≤ Real.exp 1 ^ d := by
    rw [← Real.exp_nat_mul, mul_one]
    exact Real.pow_div_factorial_le_exp _ hd'.le _
  calc
    coefficient d = 2 * ((K * (d : ℝ)⁻¹) ^ d / 2 * (mass d d / v d ^ d)) *
        ((d : ℝ)^d / (d.factorial : ℝ)) / K ^ d := by
      rw [coefficient, mul_pow, inv_pow]
      field_simp
    _ ≤ 2 * (2 ^ d * Real.exp 2 ^ d) * Real.exp 1 ^ d / K ^ d := by
      have hm := mass_nn d d
      have hv := v_pos d
      gcongr
    _ = 2 * (2 * Real.exp 3 / K) ^ d := by
      rw [show (3:ℝ) = 2 + 1 by norm_num, Real.exp_add, div_pow, mul_pow, mul_pow]
      ring

lemma eventual_bound (hk : 1 ≤ K) :
    ∀ᶠ d : ℕ in atTop, coefficient d ≤ 2 * (2 * Real.exp 3 / K) ^ d := by
  have hp : 0 < K := by linarith
  let ρ := 1 - 1 / (2 * K ^ 2)
  have hρ : 0 ≤ ρ := sub_nonneg.mpr ((div_le_iff₀ (by positivity)).mpr (by nlinarith))
  have hρ' : ρ < 1 := sub_lt_self _ (by positivity)
  have hs : K ^ 2 - 1 ≤ (ρ * K) ^ 2 := by
    have hr : ρ * K = K - 1 / (2*K) := by
      dsimp [ρ]
      field_simp
    rw [hr]
    nlinarith [show K * (1 / (2*K)) = 1/2 by field_simp, sq_nonneg (1 / (2*K))]
  have ht : Tendsto (fun d : ℕ => (d : ℝ) * ρ ^ d) atTop (𝓝 0) := by
    simpa using tendsto_pow_const_mul_const_pow_of_lt_one 1 hρ hρ'
  filter_upwards [ht.eventually (eventually_lt_nhds (by norm_num : (0:ℝ) < 1/2)),
    (tendsto_natCast_atTop_atTop (R := ℝ)).eventually (eventually_ge_atTop (K^2)),
    eventually_gt_atTop (0 : ℕ)] with d hsmall hlarge hd
  have hd' : 0 < (d : ℝ) := by positivity
  have hr : (K * (d : ℝ)⁻¹) ^ 2 ≤ (d : ℝ)⁻¹ := by
    rw [mul_pow, inv_pow]
    field_simp
    exact hlarge
  have hr' : K * (d : ℝ)⁻¹ ≤ 1 := by
    field_simp
    nlinarith
  apply coefficient_bound hd hp
  apply count_bound hd (by positivity) hr hr' (by positivity)
    (show 0 ≤ ρ * (K * (d : ℝ)⁻¹) by positivity)
  · rw [← mul_assoc, mul_pow K, ← sub_one_mul, mul_pow (ρ * K)]
    exact mul_le_mul_of_nonneg_right hs (by positivity)
  · rw [mul_pow, ← mul_assoc]
    linarith only [mul_le_mul_of_nonneg_right hsmall.le
      (show 0 ≤ (K * (d : ℝ)⁻¹) ^ d by positivity)]

end

/-! ## Decay of the leading coefficient -/

section

/-- The constant decays faster than every geometric sequence of positive ratio. -/
lemma superexponential {a : ℝ} (ha : 0 < a) :
    Tendsto (fun d => coefficient d / a ^ d) atTop (𝓝 0) := by
  let K := 1 + 2 * Real.exp 3 / a
  have hk : 1 ≤ K := le_add_of_nonneg_right (by positivity)
  have hp : 0 < K := by linarith
  have ht : (2 * Real.exp 3 / K) / a < 1 := by
    rw [div_lt_iff₀ ha, one_mul, div_lt_iff₀ hp]
    dsimp [K]
    rw [mul_add, mul_one, mul_div_cancel₀ _ ha.ne']
    linarith
  have hu := (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) ht).const_mul 2
  rw [mul_zero] at hu
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hu ?_ ?_
  · filter_upwards [eventually_gt_atTop (0 : ℕ)] with d hd
    exact div_nonneg (coefficient_pos hd).le (by positivity)
  · filter_upwards [eventual_bound hk] with d hd
    rw [div_pow, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right hd (by positivity)

lemma decay : Tendsto coefficient atTop (𝓝 0) := by
  simpa using superexponential (by norm_num : (0:ℝ) < 1)

end

end Bullseye
end

theorem OMA.solution : type_of% @OMA.S_mo_235288.main := by
  exact ⟨Bullseye.coefficient, fun _ hd =>
    ⟨Bullseye.coefficient_pos hd, Bullseye.joint_limit hd⟩, Bullseye.decay⟩
