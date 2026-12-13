import OMAStatements.S_mo_361933

/-!
# Sharp total curvature for regular closed plane curves in the unit disk

The proposed sharp examples and answer are from the informal desk notes
of @jdnsjxhbsjdhj (#1390454, #1390969, #1391420, #1391432). We prove the
bound directly on smooth curves by finding a closed set of times at which
the tangent angle separates the past from the future. Each component of
its complement uses at least its angular span in negative variation.
Projection onto a specific vector controls length on each such component.
A maximum argument on the closed set puts the bounds together even when
there are infinitely many components.

For sharpness, insert a small positive speed in a smooth description of
each limiting example, compensate along a chosen chord, scale and reflect.
This gives exact length and turn while maintaining a regular smooth curve.
-/
namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

/-! The angular cap bound. For all tangent directions in [u,v] use the
intersection of the two support lines to the unit disk at its ends. -/

open scoped ComplexConjugate

@[simp] lemma dir_norm (a : ℝ) : ‖dir a‖ = 1 := by simp [dir,Complex.norm_exp]
@[simp] lemma dir_re (a : ℝ) : (dir a).re = cos a := Complex.exp_ofReal_mul_I_re _
@[simp] lemma dir_im (a : ℝ) : (dir a).im = sin a := Complex.exp_ofReal_mul_I_im _
@[simp] lemma dir_zero : dir 0 = 1 := by simp [dir]
lemma dir_add (a b : ℝ) : dir (a+b) = dir a * dir b := by
  simp [dir,add_mul,Complex.exp_add]
lemma dir_neg (a : ℝ) : dir (-a) = conj (dir a) := by
  apply Complex.ext <;> simp
lemma dir_period (a : ℝ) (j : ℤ) : dir (a + 2*π*j) = dir a := by
  rw [dir_add]
  unfold dir
  push_cast
  rw [show 2 * (π:ℂ) * j * Complex.I = j * (2 * (π:ℂ) * Complex.I) by ring,
    Complex.exp_int_mul,Complex.exp_two_pi_mul_I,one_zpow,mul_one]
lemma dir_inner (a b : ℝ) : ⟪dir a,dir b⟫ = cos (b-a) := by
  rw [Complex.inner,Complex.mul_re,Complex.conj_re,Complex.conj_im,dir_re,dir_im,dir_re,
    dir_im,Real.cos_sub]
  ring
lemma dir_smooth : ContDiff ℝ ∞ dir := by
  unfold dir
  exact (Complex.ofRealCLM.contDiff.mul contDiff_const).cexp
lemma dir_d {f : ℝ → ℝ} {r a : ℝ} (h : HasDerivAt f a r) :
    HasDerivAt (fun t => dir (f t)) (a • (dir (f r)*Complex.I)) r := by
  convert (h.ofReal_comp.mul_const Complex.I).cexp using 1 <;> try rfl
  rw [Complex.real_smul]
  unfold dir
  ring

lemma pay {p : ℂ} (hp : ‖p‖ ≤ 1) (z w : ℂ) :
    ⟪z,p⟫ - ⟪w,p⟫ ≤ ‖z-w‖ := by
  rw [← inner_sub_left]
  exact ((le_abs_self _).trans (abs_real_inner_le_norm _ _)).trans
    (mul_le_of_le_one_right (norm_nonneg _) hp)

def cap (u v : ℝ) : ℂ := (cos ((v-u)/2))⁻¹ • dir ((u+v)/2)

lemma cap_left {u v : ℝ} (h : u ≤ v) (h' : v-u < π) :
    cap u v = dir u + tan ((v-u)/2) • (dir u * Complex.I) := by
  have hc := cos_pos_of_mem_Ioo (show (v-u)/2 ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],by linarith⟩)
  rw [cap, show (u+v)/2 = u+(v-u)/2 by ring,dir_add,Real.tan_eq_sin_div_cos]
  apply Complex.ext <;> simp only [Complex.real_smul,Complex.mul_re,Complex.mul_im,Complex.add_re,Complex.add_im,
    Complex.I_re,Complex.I_im,Complex.ofReal_re,Complex.ofReal_im,
    dir_re,dir_im] <;> field_simp <;> ring

lemma cap_right {u v : ℝ} (h : u ≤ v) (h' : v-u < π) :
    cap u v = dir v - tan ((v-u)/2) • (dir v * Complex.I) := by
  have hc := cos_pos_of_mem_Ioo (show (v-u)/2 ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],by linarith⟩)
  rw [cap, show (u+v)/2 = v+-((v-u)/2) by ring,dir_add,Real.tan_eq_sin_div_cos]
  apply Complex.ext <;> simp only [Complex.real_smul,Complex.mul_re,Complex.mul_im,
    Complex.sub_re,Complex.sub_im,Complex.I_re,Complex.I_im,Complex.ofReal_re,Complex.ofReal_im,
    dir_re,dir_im,sin_neg,cos_neg] <;> field_simp <;> ring

lemma cap_inner {u v y : ℝ} (hl : u ≤ y) (hr : y ≤ v) (hw : v-u < π) :
    1 ≤ ⟪cap u v, dir y⟫ := by
  have hc := cos_pos_of_mem_Ioo (show (v-u)/2 ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],by linarith⟩)
  rw [cap,real_inner_smul_left,dir_inner,← cos_abs (y-(u+v)/2),le_inv_mul_iff₀ hc,mul_one]
  exact cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [pi_pos])
    (abs_le.mpr ⟨by linarith,by linarith⟩)

lemma cap_inner_strict {u v y : ℝ} (hl : u < y) (hr : y < v) (hw : v-u < π) :
    1 < ⟪cap u v, dir y⟫ := by
  have hc := cos_pos_of_mem_Ioo (show (v-u)/2 ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],by linarith⟩)
  rw [cap,real_inner_smul_left,dir_inner,← cos_abs (y-(u+v)/2),lt_inv_mul_iff₀ hc,mul_one]
  exact cos_lt_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [pi_pos])
    (abs_lt.mpr ⟨by linarith,by linarith⟩)

def tau (x : ℝ) := tan (x/2)
def extra (x : ℝ) := 2*tau x - x

lemma tau_mono {x y : ℝ} (hx : 0 ≤ x) (hy : y < π) (hle : x ≤ y) : tau x ≤ tau y :=
  Real.strictMonoOn_tan.monotoneOn ⟨by linarith [pi_pos],by linarith⟩
    ⟨by linarith [pi_pos],by linarith⟩ (by linarith)

lemma tau_nn {x : ℝ} (hx : 0 ≤ x) (hy : x < π) : 0 ≤ tau x :=
  tan_nonneg_of_nonneg_of_le_pi_div_two (by linarith) (by linarith)

lemma cap_start {u v : ℝ} (h : u ≤ v) (h' : v-u < π) :
    ‖dir u-cap u v‖ = tau (v-u) := by
  rw [cap_left h h',← sub_sub,sub_self,zero_sub,norm_neg,norm_smul,norm_mul,
    dir_norm,Complex.norm_I,one_mul,mul_one,Real.norm_eq_abs]
  exact abs_of_nonneg (tau_nn (by linarith) h')

lemma cap_change {u w v : ℝ} (hl : u ≤ w) (hr : w ≤ v) (hw : v-u < π) :
    ‖cap u v - cap w v‖ = tau (v-u) - tau (v-w) := by
  rw [cap_right (hl.trans hr) hw,cap_right hr (by linarith),sub_sub_sub_cancel_left,
    norm_sub_rev,← sub_smul,norm_smul,norm_mul,dir_norm,Complex.norm_I,
    one_mul,mul_one,Real.norm_eq_abs]
  exact abs_of_nonneg (sub_nonneg.mpr (tau_mono (by linarith) hw (by linarith)))

lemma cap_end {u v : ℝ} (h : u ≤ v) (h' : v-u < π) :
    ‖cap u v-dir v‖ = tau (v-u) := by
  simpa [cap, tau,show (v+v)/2=v by ring] using cap_change h (le_refl v) h'
end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

structure Track (g : Curve) : Prop where
  ball : ∀ r, ‖g.x r‖ ≤ 1
  pos : ∀ r, 0 < deriv g.s r
  dx : ∀ r, HasDerivAt g.x (deriv g.s r • dir (g.t r)) r
  ds : ∀ r, HasDerivAt g.s (deriv g.s r) r
  dt : ∀ r, HasDerivAt g.t (deriv g.t r) r
  dq : ∀ r, HasDerivAt g.q (max (-(deriv g.t r)) 0) r

variable {g : Curve} {L : ℝ}

lemma track (h : admissible L g) : Track g := by
  obtain ⟨_,hs,ht,h⟩ := h
  exact ⟨fun r => (h r).1,fun r => (h r).2.1,fun r => (h r).2.2.1,
    fun r => (hs.differentiable (by simp) r).hasDerivAt,
    fun r => (ht.differentiable (by simp) r).hasDerivAt,fun r => (h r).2.2.2.1⟩

def E (g : Curve) (r : ℝ) := g.s r - ⟪dir (g.t r),g.x r⟫

lemma Track.ct (h : Track g) : Continuous g.t :=
  continuous_iff_continuousAt.mpr fun r => (h.dt r).continuousAt

lemma Track.cq (h : Track g) : Continuous g.q :=
  continuous_iff_continuousAt.mpr fun r => (h.dq r).continuousAt

lemma Track.mq (h : Track g) : Monotone g.q :=
  monotone_of_hasDerivAt_nonneg h.dq fun _ => le_max_right _ _

lemma Track.mtq (h : Track g) : Monotone fun r => g.t r + g.q r :=
  monotone_of_hasDerivAt_nonneg (fun r => (h.dt r).add (h.dq r))
    fun _ => neg_le_iff_add_nonneg'.mp (le_max_left _ _)

def arm (g : Curve) (r : ℝ) := ⟪dir (g.t r)*Complex.I,g.x r⟫

lemma Track.dE (h : Track g) (r : ℝ) :
    HasDerivAt (E g) (-(deriv g.t r) * arm g r) r := by
  have d := (h.ds r).sub ((dir_d (h.dt r)).inner ℝ (h.dx r))
  rw [real_inner_smul_right,real_inner_smul_left,dir_inner,sub_self,cos_zero] at d
  unfold arm
  convert d using 1 <;> first | rfl | ring

lemma Track.cE (h : Track g) : Continuous (E g) :=
  continuous_iff_continuousAt.mpr fun r => (h.dE r).continuousAt

lemma Track.bound (h : Track g) (r : ℝ) : |arm g r| ≤ 1 := by
  refine (abs_real_inner_le_norm _ _).trans ?_
  simpa [norm_mul] using h.ball r

lemma Track.basic (h : Track g) {l r : ℝ} (hl : l ≤ r) :
    E g r - E g l ≤ g.t r - g.t l + 2*(g.q r - g.q l) := by
  have hm : Monotone fun r => g.t r + 2*g.q r - E g r := by
    refine monotone_of_hasDerivAt_nonneg
      (fun r => ((h.dt r).add ((h.dq r).const_mul 2)).sub (h.dE r)) ?_
    intro r
    have b := abs_le.mp (h.bound r)
    change 0 ≤ deriv g.t r + 2*max (-(deriv g.t r)) 0 - -deriv g.t r * arm g r
    rcases le_total 0 (deriv g.t r) with hp|hp
    · rw [max_eq_right (by linarith)]
      nlinarith [b.1]
    · rw [max_eq_left (by linarith)]
      nlinarith [b.2]
  linarith [show g.t l + 2*g.q l - E g l ≤ g.t r + 2*g.q r - E g r from hm hl]

lemma track_mono {f d : ℝ → ℝ} {a b : ℝ}
    (hf : ∀ t ∈ Icc a b, HasDerivAt f (d t) t)
    (hn : ∀ t ∈ Icc a b, 0 ≤ d t) : MonotoneOn f (Icc a b) := by
  exact monotoneOn_of_hasDerivWithinAt_nonneg (f' := d) (convex_Icc _ _)
    (fun t ht => (hf t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hf t (interior_subset ht)).hasDerivWithinAt)
    (fun t ht => hn t (interior_subset ht))

lemma track_strict {f d : ℝ → ℝ} {a b y : ℝ}
    (hf : ∀ t ∈ Icc a b, HasDerivAt f (d t) t)
    (hn : ∀ t ∈ Icc a b, 0 ≤ d t) (hy : y ∈ Ioo a b) (hp : 0 < d y) : f a < f b := by
  have hm := track_mono hf hn
  by_contra! H
  have he : IsMaxOn f (Icc a b) y := by
    intro t ht
    exact (hm ht (right_mem_Icc.mpr (hy.1.trans hy.2).le) ht.2).trans (H.trans
      (hm (left_mem_Icc.mpr (hy.1.trans hy.2).le) (Ioo_subset_Icc_self hy) hy.1.le))
  exact hp.ne' ((he.isLocalMax (Icc_mem_nhds hy.1 hy.2)).hasDerivAt_eq_zero
    (hf y (Ioo_subset_Icc_self hy)))

lemma Track.project (h : Track g) {l r : ℝ} (hl : l ≤ r) (z : ℂ)
    (h1 : ∀ a ∈ Icc l r, 1 ≤ ⟪z,dir (g.t a)⟫) :
    g.s r - g.s l ≤ ⟪z,g.x r⟫ - ⟪z,g.x l⟫ ∧
    ((∃ a ∈ Ioo l r, 1 < ⟪z,dir (g.t a)⟫) →
      g.s r - g.s l < ⟪z,g.x r⟫ - ⟪z,g.x l⟫) := by
  let f (a : ℝ) := ⟪z,g.x a⟫ - g.s a
  let d (a : ℝ) := deriv g.s a * (⟪z,dir (g.t a)⟫ - 1)
  have df (a : ℝ) (_ : a ∈ Icc l r) : HasDerivAt f (d a) a := by
    have p := ((hasDerivAt_const a z).inner ℝ (h.dx a)).sub (h.ds a)
    rw [inner_zero_left,add_zero,real_inner_smul_right] at p
    unfold d
    convert p using 1 <;> first | rfl | ring
  have dn (a : ℝ) (ha : a ∈ Icc l r) : 0 ≤ d a :=
    mul_nonneg (h.pos a).le (sub_nonneg.mpr (h1 a ha))
  constructor
  · have q := track_mono df dn (left_mem_Icc.mpr hl) (right_mem_Icc.mpr hl) hl
    unfold f at q
    linarith
  · rintro ⟨y,hy,hp⟩
    have q := track_strict df dn hy (mul_pos (h.pos y) (sub_pos.mpr hp))
    unfold f at q
    linarith
end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

/-! Descending levels are charged to the negative variation, including
arbitrarily many oscillations. -/

variable {g : Curve} {l r : ℝ}

def falls (g : Curve) (A : Set ℝ) : Set ℝ :=
  {x | ∃ a ∈ A, ∃ b ∈ A, a ≤ b ∧ g.t b < x ∧ x < g.t a}

def edges (g : Curve) (A : Finset ℝ) : Set ℝ :=
  {x | ∃ a ∈ A, ∃ b ∈ A, a ≤ b ∧ g.t b < x ∧ x ≤ g.t a}

lemma Track.edges_le (h : Track g) (A : Finset ℝ) :
    ∀ {l r : ℝ}, l ≤ r → (∀ x ∈ A, x ∈ Icc l r) →
      volume (edges g A) ≤ ENNReal.ofReal (g.q r - g.q l) := by
  classical
  induction A using Finset.induction_on_min with
  | empty => simp [edges]
  | insert a F hh ih =>
    intro l r hl hs
    have ha := hs a (Finset.mem_insert_self _ _)
    by_cases he : F.Nonempty
    · let b := F.min' he
      have hb : b ∈ F := F.min'_mem he
      have hab : a ≤ b := (hh b hb).le
      have hbr := (hs b (Finset.mem_insert_of_mem hb)).2
      have hle := ih hbr (fun y hy => ⟨F.min'_le y hy,(hs y (Finset.mem_insert_of_mem hy)).2⟩)
      have hsub : edges g (insert a F) ⊆ Ioc (g.t b) (g.t a) ∪ edges g F := by
        rintro x ⟨y,hy,z,hz,hyz,h1,h2⟩
        have hz' : z ∈ F := by
          rcases Finset.mem_insert.mp hz with rfl | h'
          · rcases Finset.mem_insert.mp hy with rfl | h''
            · exact False.elim (h1.not_ge h2)
            · exact False.elim ((hh y h'').not_ge hyz)
          · exact h'
        rcases Finset.mem_insert.mp hy with rfl|hy'
        · rcases lt_or_ge (g.t b) x with hx|hx
          · exact Or.inl ⟨hx,h2⟩
          · exact Or.inr ⟨b,hb,z,hz',F.min'_le z hz',h1,hx⟩
        · exact Or.inr ⟨y,hy',z,hz',hyz,h1,h2⟩
      refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
      rw [Real.volume_Ioc]
      have hd : g.t a - g.t b ≤ g.q b - g.q l := by
        have hp : g.t a + g.q a ≤ g.t b + g.q b := h.mtq hab
        linarith [h.mq ha.1]
      refine (add_le_add (ENNReal.ofReal_le_ofReal hd) hle).trans ?_
      rw [← ENNReal.ofReal_add (sub_nonneg.mpr (h.mq (ha.1.trans hab)))
        (sub_nonneg.mpr (h.mq hbr)),sub_add_sub_cancel']
    · rw [Finset.not_nonempty_iff_eq_empty.mp he]
      have h0 : edges g (insert a ∅) = ∅ := by
        apply Set.eq_empty_of_forall_notMem
        rintro x ⟨y,hy,z,hz,_,h1,h2⟩
        simp only [Finset.mem_insert,Finset.notMem_empty,or_false] at hy hz
        subst y z
        exact h1.not_ge h2
      rw [h0,measure_empty]
      exact bot_le

lemma Track.falls_le (h : Track g) (hl : l ≤ r) :
    volume (falls g (Icc l r)) ≤ ENNReal.ofReal (g.q r - g.q l) := by
  classical
  let D := {p : ℝ × ℝ | p.1 ∈ Icc l r ∧ p.2 ∈ Icc l r ∧ p.1 ≤ p.2}
  let U (p : ℝ × ℝ) := Ioo (g.t p.2) (g.t p.1)
  have e : falls g (Icc l r) = ⋃ p ∈ D, U p := by
    ext y
    rw [mem_iUnion₂]
    exact ⟨fun ⟨a,ha,b,hb,hab,h1,h2⟩ => ⟨(a,b),⟨ha,hb,hab⟩,h1,h2⟩,
      fun ⟨p,⟨ha,hb,hab⟩,h1,h2⟩ => ⟨p.1,ha,p.2,hb,hab,h1,h2⟩⟩
  have ho : IsOpen (falls g (Icc l r)) := by
    rw [e]
    exact isOpen_biUnion fun _ _ => isOpen_Ioo
  rw [ho.measure_eq_iSup_isCompact]
  refine iSup_le fun K => iSup_le fun hK => iSup_le fun hc => ?_
  rw [e] at hK
  obtain ⟨J,hJ,hf,hu⟩ := hc.elim_finite_subcover_image (c := U) (fun _ _ => isOpen_Ioo) hK
  let F := hf.toFinset.image Prod.fst ∪ hf.toFinset.image Prod.snd
  have sub : K ⊆ edges g F := by
    intro x hx
    obtain ⟨p,hp,hx'⟩ := mem_iUnion₂.mp (hu hx)
    have hmem := hf.mem_toFinset.mpr hp
    exact ⟨p.1,Finset.mem_union_left _ (Finset.mem_image_of_mem Prod.fst hmem),
      p.2,Finset.mem_union_right _ (Finset.mem_image_of_mem Prod.snd hmem),
      (hJ hp).2.2,hx'.1,hx'.2.le⟩
  refine (measure_mono sub).trans (h.edges_le F hl ?_)
  intro x hx
  rcases Finset.mem_union.mp hx with ht|ht
  · obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp ht
    exact (hJ (hf.mem_toFinset.mp hp)).1
  · obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp ht
    exact (hJ (hf.mem_toFinset.mp hp)).2.1
end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r a b y : ℝ}

def gates (g : Curve) (l r : ℝ) : Set ℝ :=
  {a | a ∈ Icc l r ∧ (∀ x ∈ Icc l a, g.t x ≤ g.t a) ∧
                    (∀ x ∈ Icc a r, g.t a ≤ g.t x)}

def frame (g : Curve) (l r : ℝ) : Prop :=
  l ≤ r ∧ ∀ x ∈ Icc l r, g.t l ≤ g.t x ∧ g.t x ≤ g.t r

lemma frame.left (h : frame g l r) : l ∈ gates g l r :=
  ⟨left_mem_Icc.mpr h.1,fun _ hx => le_of_eq (congrArg _ (le_antisymm hx.2 hx.1)),
    fun x hx => (h.2 x hx).1⟩

lemma frame.right (h : frame g l r) : r ∈ gates g l r :=
  ⟨right_mem_Icc.mpr h.1,fun x hx => (h.2 x hx).2,
    fun _ hx => le_of_eq (congrArg _ (le_antisymm hx.1 hx.2))⟩

lemma gate_frame (ha : a ∈ gates g l r) (hb : b ∈ gates g l r) (hle : a ≤ b) :
    frame g a b :=
  ⟨hle,fun x hx => ⟨ha.2.2 x ⟨hx.1,hx.2.trans hb.1.2⟩,hb.2.1 x ⟨ha.1.1.trans hx.1,hx.2⟩⟩⟩

lemma gate_ext (ha : a ∈ gates g l r) (hb : b ∈ gates g l r)
    {x : ℝ} (hx : x ∈ gates g a b) : x ∈ gates g l r := by
  refine ⟨⟨ha.1.1.trans hx.1.1,hx.1.2.trans hb.1.2⟩,?_,?_⟩
  · intro t ht
    rcases le_total t a with h|h
    · exact (ha.2.1 _ ⟨ht.1,h⟩).trans (hx.2.1 _ (left_mem_Icc.mpr hx.1.1))
    · exact hx.2.1 _ ⟨h,ht.2⟩
  · intro t ht
    rcases le_total t b with h|h
    · exact hx.2.2 _ ⟨ht.1,h⟩
    · exact (hx.2.2 _ (right_mem_Icc.mpr hx.1.2)).trans (hb.2.2 _ ⟨h,ht.2⟩)

lemma Track.gates_compact (h : Track g) (l r : ℝ) : IsCompact (gates g l r) := by
  have he : gates g l r = Icc l r ∩ ⋂ x ∈ Icc l r,
      ((Iic x ∪ {t | g.t x ≤ g.t t}) ∩ (Ici x ∪ {t | g.t t ≤ g.t x})) := by
    ext t
    simp only [gates,mem_ofPred_eq,mem_inter_iff,mem_iInter,mem_union,mem_Iic,mem_Ici]
    constructor
    · rintro ⟨ht,hp,hq⟩
      exact ⟨ht,fun x hx => ⟨or_iff_not_imp_left.mpr (fun H =>
        hp x ⟨hx.1,(lt_of_not_ge H).le⟩),or_iff_not_imp_left.mpr
        (fun H => hq x ⟨(lt_of_not_ge H).le,hx.2⟩)⟩⟩
    · rintro ⟨ht,hx⟩
      refine ⟨ht,?_,?_⟩
      · intro x hxt
        exact (hx x ⟨hxt.1,hxt.2.trans ht.2⟩).1.elim (fun H =>
          le_of_eq (congrArg _ (le_antisymm hxt.2 H))) id
      · intro x hxt
        exact (hx x ⟨ht.1.trans hxt.1,hxt.2⟩).2.elim (fun H =>
          le_of_eq (congrArg _ (le_antisymm hxt.1 H))) id
  rw [he]
  exact isCompact_Icc.inter_right (isClosed_biInter fun _ _ =>
    (isClosed_Iic.union (isClosed_le continuous_const h.ct)).inter
      (isClosed_Ici.union (isClosed_le h.ct continuous_const)))

-- A level never crossed strictly downwards provides a cutting time.
lemma Track.gate_at (h : Track g) (hl : l ≤ r) (hy : g.t l < y) (hz : y < g.t r)
    (hn : y ∉ falls g (Icc l r)) : ∃ a ∈ gates g l r, g.t a = y := by
  let U := {x ∈ Icc l r | g.t x < y}
  have ne : U.Nonempty := ⟨l,left_mem_Icc.mpr hl,hy⟩
  have bd : BddAbove U := ⟨r,fun _ hx => hx.1.2⟩
  let a := sSup U
  have hm : a ∈ closure U := (isLUB_csSup ne bd).mem_closure ne
  have ha : a ∈ Icc l r := closure_minimal (fun _ hx => hx.1 : U ⊆ Icc l r) isClosed_Icc hm
  have hu : g.t a ≤ y := closure_minimal
    (fun _ hx => hx.2.le : U ⊆ {z | g.t z ≤ y}) (isClosed_le h.ct continuous_const) hm
  have ha' : a < r := lt_of_le_of_ne ha.2 fun e => hz.not_ge (e ▸ hu)
  have hv : g.t a = y := by
    refine le_antisymm hu (le_of_not_gt fun H => ?_)
    obtain ⟨x,hx,hx',hx''⟩ := ((show ∀ᶠ x in 𝓝[>] a, a < x from self_mem_nhdsWithin).and
      (((h.ct.continuousWithinAt : ContinuousWithinAt _ (Ioi a) a).eventually (gt_mem_nhds H)).and
        (show ∀ᶠ x in 𝓝[>] a, x < r from mem_nhdsWithin_of_mem_nhds (gt_mem_nhds ha')))).exists
    exact (show a < x from hx).not_ge (le_csSup bd
      (show x ∈ U from ⟨⟨ha.1.trans (le_of_lt hx),le_of_lt hx''⟩,hx'⟩))
  refine ⟨a,⟨ha,?_,?_⟩,hv⟩
  · intro x hx
    rcases hx.2.eq_or_lt with rfl|he
    · exact le_rfl
    obtain ⟨z,hz',hxz⟩ := exists_lt_of_lt_csSup ne he
    rw [hv]
    exact le_of_not_gt fun H => hn ⟨x,⟨hx.1,hx.2.trans ha.2⟩,z,hz'.1,hxz.le,hz'.2,H⟩
  · intro x hx
    rcases hx.1.eq_or_lt with e|he
    · exact le_of_eq (congrArg _ e)
    rw [hv]
    exact le_of_not_gt fun H => he.not_ge (le_csSup bd
      (show x ∈ U from ⟨⟨ha.1.trans hx.1,hx.2⟩,H⟩))
end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r a b c δ B : ℝ}

lemma gate_tail (ha : a ∈ gates g l r) (hb : b ∈ gates g a r) : b ∈ gates g l r := by
  refine ⟨⟨ha.1.1.trans hb.1.1,hb.1.2⟩,?_,hb.2.2⟩
  intro t ht
  rcases le_total t a with h|h
  · exact (ha.2.1 _ ⟨ht.1,h⟩).trans (hb.2.1 _ (left_mem_Icc.mpr hb.1.1))
  · exact hb.2.1 _ ⟨h,ht.2⟩

lemma Track.gap_span (h : Track g) (hl : l ≤ r) (hd : 0 ≤ δ)
    (hb : ∃ a ∈ Icc l r, g.t a = B)
    (hg : ∀ k ∈ gates g l r, l < k → g.t k < g.t r - δ → False) :
    B - g.t l ≤ g.q r - g.q l + δ := by
  obtain ⟨a,ha,rfl⟩ := hb
  have sub : Ioo (g.t l) (g.t a) ⊆ falls g (Icc l r) ∪ Icc (g.t r - δ) (g.t r) := by
    rintro y ⟨hy,hy'⟩
    rcases lt_or_ge (g.t r) y with hh|hh
    · exact Or.inl ⟨a,ha,r,right_mem_Icc.mpr hl,ha.2,hh,hy'⟩
    rcases lt_or_ge y (g.t r - δ) with hh'|hh'
    · left
      by_contra hn
      obtain ⟨k,hk,hky⟩ := h.gate_at hl hy (by linarith) hn
      exact hg k hk (lt_of_le_of_ne hk.1.1 (by rintro rfl; linarith)) (by linarith)
    · exact Or.inr ⟨hh',hh⟩
  have hq := sub_nonneg.mpr (h.mq hl)
  have hv := (measure_mono sub (μ := volume)).trans ((measure_union_le _ _).trans
    (add_le_add (h.falls_le hl) (le_refl (volume (Icc (g.t r - δ) (g.t r))))))
  rw [Real.volume_Ioo,Real.volume_Icc,sub_sub_cancel,← ENNReal.ofReal_add hq hd] at hv
  exact (ENNReal.ofReal_le_ofReal_iff (add_nonneg hq hd)).mp hv

lemma Track.backward (h : Track g) (hl : l ≤ r) (hq : g.q l < g.q r) :
    ∃ c ∈ Ioo l r, deriv g.t c < 0 := by
  have hlt : l < r := lt_of_le_of_ne hl (by rintro rfl; exact lt_irrefl _ hq)
  obtain ⟨x,hx,he⟩ := exists_hasDerivAt_eq_slope g.q (fun z => max (-(deriv g.t z)) 0)
    hlt h.cq.continuousOn (fun z _ => h.dq z)
  have hh : 0 < max (-(deriv g.t x)) 0 := he.symm ▸
    div_pos (sub_pos.mpr hq) (sub_pos.mpr hlt)
  exact ⟨x,hx,neg_pos.mp ((lt_max_iff.mp hh).resolve_right (lt_irrefl _))⟩

lemma prev_strip {f : ℝ → ℝ} {d : ℝ} (h : HasDerivAt f d c) (hn : d < 0) (hl : l < c) :
    ∃ a, l < a ∧ a < c ∧ ∀ x ∈ Ioo a c, f c < f x := by
  have he : ∀ᶠ x in 𝓝[<] c, f c < f x := by
    filter_upwards [(hasDerivAt_iff_tendsto_slope_left_right.mp h).1.eventually
      (gt_mem_nhds hn), self_mem_nhdsWithin] with x hx hx'
    change slope f c x < 0 at hx
    change x < c at hx'
    rw [slope_def_field,div_neg_iff] at hx
    rcases hx with hh|hh <;> linarith
  obtain ⟨p,hp,hh⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp he
  exact ⟨(max l p+c)/2,by linarith [le_max_left l p],by linarith [max_lt hl hp],
    fun x hx => hh ⟨by linarith [le_max_right l p,hx.1,max_lt hl hp],hx.2⟩⟩

lemma Track.gate_deriv (h : Track g) (hx : c ∈ gates g l r) (hl : l < c) :
    0 ≤ deriv g.t c := by
  by_contra! hn
  obtain ⟨a,ha,ha',hs⟩ := prev_strip (h.dt c) hn hl
  obtain ⟨x,hx',hx''⟩ := exists_between ha'
  exact (hs x ⟨hx',hx''⟩).not_ge (hx.2.1 _ ⟨(ha.trans hx').le,hx''.le⟩)

lemma Track.angle_inside (h : Track g) (hc : c ∈ Ioo l r) (hd : deriv g.t c < 0)
    (hB : ∀ t ∈ Icc l r, a ≤ g.t t ∧ g.t t ≤ b) :
    a < g.t c ∧ g.t c < b := by
  have he := hB c (Ioo_subset_Icc_self hc)
  constructor
  · refine lt_of_le_of_ne he.1 fun eq => ?_
    have hm : IsMinOn g.t (Icc l r) c := fun x hx => eq ▸ (hB x hx).1
    exact hd.ne ((hm.isLocalMin (Icc_mem_nhds hc.1 hc.2)).hasDerivAt_eq_zero (h.dt c))
  · refine lt_of_le_of_ne he.2 fun eq => ?_
    have hm : IsMaxOn g.t (Icc l r) c := fun x hx => le_trans (hB x hx).2 eq.ge
    exact hd.ne ((hm.isLocalMax (Icc_mem_nhds hc.1 hc.2)).hasDerivAt_eq_zero (h.dt c))

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r a b c δ B m C : ℝ}

structure Rate (m C : ℝ) : Prop where
  short : m < π
  nn : 0 ≤ C
  ok : ∀ x ∈ Icc 0 m, extra x ≤ C*x

lemma Track.width (h : Track g) (hl : l ≤ r)
    (hb : ∀ x ∈ Icc l r, a ≤ g.t x ∧ g.t x ≤ b) (hw : b-a < π) :
    g.s r - g.s l ≤ ⟪cap a b,g.x r⟫ - ⟪cap a b,g.x l⟫ ∧
    ((∃ c ∈ Ioo l r, deriv g.t c < 0) →
      g.s r - g.s l < ⟪cap a b,g.x r⟫ - ⟪cap a b,g.x l⟫) := by
  have hp := h.project hl (cap a b) (fun x hx =>
    cap_inner (hb x hx).1 (hb x hx).2 hw)
  refine ⟨hp.1,?_⟩
  rintro ⟨x,hx,hd⟩
  have hy := h.angle_inside hx hd hb
  exact hp.2 ⟨x,hx,cap_inner_strict hy.1 hy.2 hw⟩

lemma Track.gap (h : Track g) (hf : frame g l r) (hr : Rate m C) (hq : g.q r - g.q l ≤ m)
    (hg : ∀ x ∈ gates g l r, l < x → x < r → False) :
    E g r - E g l ≤ g.t r - g.t l + C*(g.q r - g.q l) ∧
    ((∃ c ∈ Ioo l r, deriv g.t c < 0) →
      E g r - E g l < g.t r - g.t l + C*(g.q r - g.q l)) := by
  have he : g.t l ≤ g.t r := (hf.2 r (right_mem_Icc.mpr hf.1)).1
  have H : g.t r - g.t l ≤ g.q r - g.q l := by
    simpa only [add_zero] using h.gap_span hf.1 (le_refl (0:ℝ))
      (B := g.t r) ⟨r,right_mem_Icc.mpr hf.1,rfl⟩ (fun x hx hx' ht =>
        hg x hx hx' (lt_of_le_of_ne hx.1.2 (by rintro rfl; linarith)))
  have hw := (H.trans hq).trans_lt hr.short
  have ha := pay (h.ball l) (dir (g.t l)) (cap (g.t l) (g.t r))
  have hb := pay (h.ball r) (cap (g.t l) (g.t r)) (dir (g.t r))
  rw [cap_start he hw] at ha
  rw [cap_end he hw] at hb
  have hh := (hr.ok _ ⟨sub_nonneg.mpr he,H.trans hq⟩).trans
    (mul_le_mul_of_nonneg_left H hr.nn)
  unfold extra at hh
  have hp := h.width hf.1 hf.2 hw
  unfold E
  exact ⟨by linarith only [ha,hb,hh,hp.1],fun hn => by linarith only [ha,hb,hh,hp.2 hn]⟩

lemma Track.core (h : Track g) (hf : frame g l r) (hr : Rate m C) (hq : g.q r - g.q l ≤ m) :
    E g r - E g l ≤ g.t r - g.t l + C*(g.q r - g.q l) := by
  rcases hf.1.eq_or_lt with e|e
  · rw [e]
    simp
  apply le_of_forall_pos_le_add
  intro ε hp
  let d := ε / (r-l)
  have hd := div_pos hp (sub_pos.mpr e)
  let F (x : ℝ) := E g x - g.t x - C*g.q x - d*x
  have cf : Continuous F := ((h.cE.sub h.ct).sub (h.cq.const_mul C)).sub (continuous_id'.const_mul d)
  obtain ⟨y,hy,hy'⟩ := (h.gates_compact l r).exists_isMaxOn ⟨l,hf.left⟩ cf.continuousOn
  rcases hy.1.1.eq_or_lt with e'|e'
  · have H : F r ≤ F l := e'.symm ▸ hy' hf.right
    have he : d * (r-l) = ε := div_mul_cancel₀ ε (sub_pos.mpr e).ne'
    unfold F at H
    linarith
  have H := h.gate_deriv hy e'
  have df := (((h.dE y).sub (h.dt y)).sub ((h.dq y).const_mul C)).sub
    ((hasDerivAt_id' y).const_mul d)
  rw [max_eq_right (neg_nonpos.mpr H)] at df
  obtain ⟨p,hp',hp'',hstrip⟩ := prev_strip (f := F) df (by
    change 0 < d at hd
    nlinarith [(abs_le.mp (h.bound y)).1]) e'
  obtain ⟨x,⟨hx,hxp⟩,hmax⟩ := ((h.gates_compact l r).inter_right (isClosed_Iic (a := p))).exists_isMaxOn
    ⟨l,hf.left,hp'.le⟩ continuous_id'.continuousOn
  have hxy := lt_of_le_of_lt (show x ≤ p from hxp) hp''
  have hgap : ∀ z ∈ gates g x y, x < z → z < y → False := by
    intro z hz hz' hz''
    have hfull := gate_ext hx hy hz
    rcases le_or_gt z p with hzp|hzp
    · exact hz'.not_ge (hmax ⟨hfull,hzp⟩)
    · exact (hstrip z ⟨hzp,hz''⟩).not_ge (hy' hfull)
  have H' := (h.gap (gate_frame hx hy hxy.le) hr
    (by linarith [h.mq hx.1.1,h.mq hy.1.2]) hgap).1
  have H'' : F x ≤ F y := hy' hx
  unfold F at H''
  have hpos : 0 < d*(y-x) := mul_pos hd (sub_pos.mpr hxy)
  linarith only [H',H'',hpos]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r a b c δ B m C : ℝ}

-- Strictness matters for the attainment question. Trap a point of negative
-- angular velocity between two consecutive cutting times.
lemma Track.core_lt (h : Track g) (hf : frame g l r) (hr : Rate m C) (hq : g.q r - g.q l ≤ m)
    (hpos : g.q l < g.q r) :
    E g r - E g l < g.t r - g.t l + C*(g.q r - g.q l) := by
  obtain ⟨c,hc,hd⟩ := h.backward hf.1 hpos
  have hn : c ∉ gates g l r := fun hc' => hd.not_ge (h.gate_deriv hc' hc.1)
  obtain ⟨x,⟨hx,hxc⟩,hmax⟩ := ((h.gates_compact l r).inter_right (isClosed_Iic (a := c))).exists_isMaxOn
    ⟨l,hf.left,hc.1.le⟩ continuous_id'.continuousOn
  obtain ⟨y,⟨hy,hcy⟩,hmin⟩ := ((h.gates_compact l r).inter_right (isClosed_Ici (a := c))).exists_isMinOn
    ⟨r,hf.right,hc.2.le⟩ continuous_id'.continuousOn
  have hxl : x < c := lt_of_le_of_ne hxc (by rintro rfl; contradiction)
  have hyr : c < y := lt_of_le_of_ne hcy (by rintro rfl; contradiction)
  have hgap : ∀ z ∈ gates g x y, x < z → z < y → False := by
    intro z hz hz' hz''
    have hfull := gate_ext hx hy hz
    rcases le_total z c with hzp|hzp
    · exact hz'.not_ge (hmax ⟨hfull,hzp⟩)
    · exact hz''.not_ge (hmin ⟨hfull,hzp⟩)
  have hl := h.core (gate_frame hf.left hx hx.1.1) hr (by linarith [h.mq hx.1.2])
  have hu := h.core (gate_frame hy hf.right hy.1.2) hr (by linarith [h.mq hy.1.1])
  have hg := (h.gap (gate_frame hx hy (hxl.trans hyr).le) hr
    (by linarith [h.mq hx.1.1,h.mq hy.1.2]) hgap).2 ⟨c,⟨hxl,hyr⟩,hd⟩
  linarith only [hl,hu,hg]

-- At an arbitrary terminal point we may lower the terminal angle by δ.
-- The resulting cap is the vector used to measure the terminal position.
lemma Track.open_arc (h : Track g) (hl : l ≤ r) (hr : Rate m C)
    (hd : 0 ≤ δ) (hb : ∃ a ∈ Icc l r, g.t a = B)
    (ht : ∀ x ∈ Icc l r, g.t l ≤ g.t x ∧ g.t x ≤ B)
    (hδ : g.t l ≤ g.t r - δ) (hq : g.q r - g.q l + δ ≤ m) :
    let p := B - (g.t r - δ)
    let Z := cap (g.t r - δ) B
    let D := g.s r - ⟪Z,g.x r⟫ - E g l
    let R := g.t r - g.t l - δ + C*(g.q r - g.q l + δ) + p - tau p
    0 ≤ p ∧ p ≤ g.q r - g.q l + δ ∧ D ≤ R ∧ (g.q l < g.q r → D < R) := by
  have hg : l ∈ gates g l r :=
    ⟨left_mem_Icc.mpr hl,fun _ hx => le_of_eq (congrArg _ (le_antisymm hx.2 hx.1)),
      fun x hx => (ht x hx).1⟩
  obtain ⟨x,⟨hx,hxt⟩,hmax⟩ := ((h.gates_compact l r).inter_right
    (isClosed_le h.ct (continuous_const (y := g.t r - δ)))).exists_isMaxOn
      ⟨l,hg,hδ⟩ continuous_id'.continuousOn
  change g.t x ≤ g.t r - δ at hxt
  have hbt : g.t r - δ ≤ B := by linarith [(ht r (right_mem_Icc.mpr hl)).2]
  have hba : ∃ a ∈ Icc x r, g.t a = B := by
    obtain ⟨a,ha,he⟩ := hb
    rcases le_total x a with hp|hp
    · exact ⟨a,⟨hp,ha.2⟩,he⟩
    · exact ⟨x,left_mem_Icc.mpr hx.1.2,le_antisymm (ht x hx.1).2
        (he ▸ hx.2.1 a ⟨ha.1,hp⟩)⟩
  have hs := h.gap_span hx.1.2 hd hba fun k hk hk' ht' =>
    hk'.not_ge (hmax ⟨gate_tail hx hk,ht'.le⟩)
  have hw : B - g.t x ≤ m := by linarith [h.mq hx.1.1]
  have ht' (a : ℝ) (ha : a ∈ Icc x r) := And.intro (hx.2.2 a ha)
    (ht a ⟨hx.1.1.trans ha.1,ha.2⟩).2
  have hp := h.width hx.1.2 ht' (hw.trans_lt hr.short)
  have ha := pay (h.ball x) (dir (g.t x)) (cap (g.t x) B)
  have hu := pay (h.ball r) (cap (g.t x) B) (cap (g.t r - δ) B)
  rw [cap_start (hxt.trans hbt) (hw.trans_lt hr.short)] at ha
  rw [cap_change hxt hbt (hw.trans_lt hr.short)] at hu
  have hh := (hr.ok _ ⟨sub_nonneg.mpr (hxt.trans hbt),hw⟩).trans
    (mul_le_mul_of_nonneg_left hs hr.nn)
  unfold extra at hh
  have hf := gate_frame hg hx hx.1.1
  have hm : g.q x - g.q l ≤ m := by linarith [h.mq hx.1.2]
  have hf' := h.core hf hr hm
  unfold E at hf' ⊢
  refine ⟨sub_nonneg.mpr hbt,by linarith [h.mq hx.1.1],?_,?_⟩
  · linarith only [hf',ha,hu,hh,hp.1]
  · intro hn
    rcases lt_or_ge (g.q l) (g.q x) with hg'|hg'
    · have hle := h.core_lt hf hr hm hg'
      unfold E at hle
      linarith only [hle,ha,hu,hh,hp.1]
    · have hle := hp.2 (h.backward hx.1.2 (by linarith))
      linarith only [hf',ha,hu,hh,hle]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {x y m : ℝ}

@[simp] lemma tau_half : tau (π/2) = 1 := by
  rw [tau,show π/2/2 = π/4 by ring,tan_pi_div_four]

@[simp] lemma extra_zero : extra 0 = 0 := by simp [extra,tau]

lemma tan_d (hx : 0 ≤ x) (hy : x < π/2) : HasDerivAt tan (1 + tan x ^ 2) x := by
  have hc := (cos_pos_of_mem_Ioo (show x ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],hy⟩)).ne'
  convert hasDerivAt_tan hc using 1
  rw [tan_eq_sin_div_cos]
  field_simp
  nlinarith [sin_sq_add_cos_sq x]

lemma tau_d (hx : 0 ≤ x) (hy : x < π) :
    HasDerivAt tau ((1 + tau x ^ 2) / 2) x := by
  have ht := (tan_d (show 0 ≤ x/2 by linarith) (by linarith)).comp x
    ((hasDerivAt_id' x).div_const 2)
  unfold tau
  convert ht using 1 <;> first | rfl | ring

lemma extra_d (hx : 0 ≤ x) (hy : x < π) : HasDerivAt extra (tau x ^ 2) x := by
  convert ((tau_d hx hy).const_mul 2).sub (hasDerivAt_id' x) using 1 <;> first | rfl | ring

lemma extra_cvx (hm : m < π) : ConvexOn ℝ (Icc 0 m) extra := by
  have hd (a : ℝ) (ha : a ∈ Icc 0 m) := extra_d ha.1 (ha.2.trans_lt hm)
  refine MonotoneOn.convexOn_of_deriv (convex_Icc _ _)
    (fun a ha => (hd a ha).continuousAt.continuousWithinAt)
    (fun a ha => (hd a (interior_subset ha)).differentiableAt.differentiableWithinAt) ?_
  intro a ha b hb hab
  replace ha := interior_subset ha
  replace hb := interior_subset hb
  rw [(hd a ha).deriv,(hd b hb).deriv]
  exact pow_le_pow_left₀ (tau_nn ha.1 (ha.2.trans_lt hm))
    (tau_mono ha.1 (hb.2.trans_lt hm) hab) _

lemma rate (hp : 0 < m) (hm : m < π) : Rate m (extra m / m) := by
  refine ⟨hm,?_,?_⟩
  · apply div_nonneg _ hp.le
    unfold extra tau
    linarith [lt_tan (show 0 < m/2 by linarith) (by linarith)]
  · intro x hx
    rcases hx.1.eq_or_lt with e|e
    · simp [← e]
    have h := (extra_cvx hm).secant_mono (left_mem_Icc.mpr hp.le) hx
      (right_mem_Icc.mpr hp.le) e.ne' hp.ne' hx.2
    rw [extra_zero,sub_zero,sub_zero,sub_zero,sub_zero] at h
    exact (div_le_iff₀ e).mp h

lemma tau_rebate (hx : 0 ≤ x) (hy : x ≤ π/2) : x - tau x ≤ π/2 - 1 := by
  have h (a : ℝ) (ha : a ∈ Icc 0 (π/2)) :=
    (hasDerivAt_id' a).sub (tau_d ha.1 (by linarith [ha.2,pi_pos]))
  have hm := track_mono h (by
    intro a ha
    have h1 := tau_mono ha.1 (show π/2 < π by linarith [pi_pos]) ha.2
    rw [tau_half] at h1
    have h2 := tau_nn ha.1 (by linarith [pi_pos,ha.2])
    change (0:ℝ) ≤ 1 - (1+tau a ^ 2) / 2
    nlinarith)
  simpa only [Pi.sub_apply,tau_half] using hm ⟨hx,hy⟩ (right_mem_Icc.mpr (hx.trans hy)) hy

lemma extra_28 (hx : 0 < x) (hy : x ≤ π/2) : extra x ≤ 0.28*x := by
  have hr := rate (hx.trans_le hy) (show π/2 < π by linarith [pi_pos])
  refine (hr.ok _ ⟨hx.le,hy⟩).trans (mul_le_mul_of_nonneg_right ?_ hx.le)
  rw [extra,tau_half,div_le_iff₀ (hx.trans_le hy)]
  linarith [pi_gt_d2]

lemma tan_cubic (hx : 0 < x) (hy : x < π/2) : x+x^3/3 ≤ tan x := by
  have hd (a : ℝ) (ha : a ∈ Icc 0 x) :=
    ((tan_d ha.1 (ha.2.trans_lt hy)).sub (hasDerivAt_id' a)).sub
      (((hasDerivAt_id' a).pow 3).div_const 3)
  have hm := track_mono hd (by
    intro a ha
    have hh : a ≤ tan a := by
      rcases ha.1.eq_or_lt with hh|hh
      · simp [← hh]
      · exact (lt_tan hh (ha.2.trans_lt hy)).le
    norm_num
    nlinarith [ha.1])
  have h := hm (left_mem_Icc.mpr hx.le) (right_mem_Icc.mpr hx.le) hx.le
  simp at h
  linarith

lemma extra_mid (hx : π/2 ≤ x) (hy : x ≤ 2.27) : 2*π + extra x ≤ 4+2*x := by
  have hπ := pi_gt_d2
  have hπ' := pi_lt_d2
  have h : tau 2.27 ≤ 2.2 := by
    let a := π/2-2.27/2
    have ha : 0.435 ≤ a := by unfold a; linarith
    have hc := tan_cubic (show 0 < a by linarith) (by unfold a; linarith)
    have hb := pow_le_pow_left₀ (by norm_num) ha 3
    have hd : 0.46 ≤ tan a := by linarith
    rw [tau,show 2.27/2 = π/2-a by unfold a; ring,tan_pi_div_two_sub,
      inv_le_iff_one_le_mul₀ (by linarith : 0 < tan a)]
    linarith
  rcases hx.eq_or_lt with e|e
  · rw [← e,extra,tau_half]
    linarith
  rcases hy.eq_or_lt with f|f
  · rw [f,extra]
    linarith
  have hs := (extra_cvx (show 2.27 < π by linarith)).slope_mono_adjacent
    (show π/2 ∈ Icc 0 2.27 from ⟨by linarith,hx.trans hy⟩)
    (right_mem_Icc.mpr (show (0:ℝ) ≤ 2.27 by norm_num)) e f
  rw [div_le_div_iff₀ (sub_pos.mpr e) (sub_pos.mpr f)] at hs
  have h1 : 2*π + extra (π/2) ≤ 4 + 2*(π/2) := by rw [extra,tau_half]; linarith
  have h2 : 2*π + extra 2.27 ≤ 4 + 2*2.27 := by unfold extra; linarith
  have h3 := mul_le_mul_of_nonneg_right h1 (sub_pos.mpr f).le
  have h4 := mul_le_mul_of_nonneg_right h2 (sub_pos.mpr e).le
  apply le_of_mul_le_mul_right _ (show 0 < 2.27-π/2 by linarith)
  linarith only [hs,h3,h4]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {d a b u v : ℝ}

lemma cos_sub_sin (hd : 0 ≤ d) (he : d ≤ 1/2) : cos d - sin d ≤ 1-d := by
  have h (x : ℝ) (_ : x ∈ Icc 0 d) :=
    ((hasDerivAt_sin x).sub (hasDerivAt_cos x)).sub (hasDerivAt_id' x)
  have hm := track_mono h (by
    intro x hx
    have hs := sin_nonneg_of_nonneg_of_le_pi hx.1 (by linarith [hx.2,pi_gt_d2])
    have hc := cos_nonneg_of_mem_Icc (show x ∈ Icc (-(π/2)) (π/2) from
      ⟨by linarith [hx.1,pi_gt_d2],by linarith [hx.2,pi_gt_d2]⟩)
    change 0 ≤ cos x - -sin x - 1
    nlinarith [sin_sq_add_cos_sq x,mul_nonneg hc hs])
  have hp := hm (left_mem_Icc.mpr hd) (right_mem_Icc.mpr hd) hd
  simp at hp
  linarith

-- Interpolate the four squared distances at the corners of the square.
lemma switch_sq {s c R : ℝ} (hu : u ∈ Icc (0:ℝ) 1) (hv : v ∈ Icc (0:ℝ) 1)
    (h0 : 4*s^2 ≤ R) (h1 : s^2+(c-2*s)^2 ≤ R) (h2 : 4*(c-s)^2 ≤ R) :
    (s*(u-v))^2 + (c*(u+v)-2*s)^2 ≤ R := by
  have h3 : 0 ≤ (u-u^2+v-v^2)*(s^2+c^2) :=
    mul_nonneg (by nlinarith [hu.1,hu.2,hv.1,hv.2]) (by positivity)
  have a := mul_le_mul_of_nonneg_left h0
    (mul_nonneg (sub_nonneg.mpr hu.2) (sub_nonneg.mpr hv.2))
  have b := mul_le_mul_of_nonneg_left h1 (add_nonneg
    (mul_nonneg hu.1 (sub_nonneg.mpr hv.2)) (mul_nonneg hv.1 (sub_nonneg.mpr hu.2)))
  have e := mul_le_mul_of_nonneg_left h2 (mul_nonneg hu.1 hv.1)
  linarith only [a,b,e,h3]

lemma switch (hd : 0 ≤ d) (he : d ≤ 1/2) (t : ℝ)
    (ha : a - (t-d) ∈ Icc (0:ℝ) (π/2)) (hb : (t+d) - b ∈ Icc (0:ℝ) (π/2)) :
    ‖cap (t-d) a - cap b (t+d)‖ ≤ 2-2*d := by
  let u := tau (a-(t-d))
  let v := tau ((t+d)-b)
  have hhalf : π/2 < π := by linarith [pi_pos]
  have hu : u ∈ Icc (0:ℝ) 1 := ⟨tau_nn ha.1 (ha.2.trans_lt hhalf),
    (tau_mono ha.1 hhalf ha.2).trans_eq tau_half⟩
  have hv : v ∈ Icc (0:ℝ) 1 := ⟨tau_nn hb.1 (hb.2.trans_lt hhalf),
    (tau_mono hb.1 hhalf hb.2).trans_eq tau_half⟩
  let z := (dir (-d)+u • (dir (-d)*Complex.I)) - (dir d-v • (dir d*Complex.I))
  have hz : cap (t-d) a - cap b (t+d) = dir t * z := by
    rw [cap_left (sub_nonneg.mp ha.1) (ha.2.trans_lt hhalf),
      cap_right (sub_nonneg.mp hb.1) (hb.2.trans_lt hhalf),sub_eq_add_neg t d,dir_add,dir_add t d]
    dsimp only [z,u,v,tau,sub_eq_add_neg,Complex.real_smul]
    ring
  have hZ : ‖z‖^2 = (sin d*(u-v))^2 + (cos d*(u+v)-2*sin d)^2 := by
    rw [Complex.sq_norm,Complex.normSq_apply]
    simp only [z,Complex.real_smul,Complex.add_re,Complex.sub_re,Complex.mul_re,Complex.ofReal_re,
      Complex.add_im,Complex.sub_im,Complex.mul_im,Complex.ofReal_im,Complex.I_re,Complex.I_im,
      dir_im,dir_re,sin_neg,cos_neg]
    ring
  rw [hz,norm_mul,dir_norm,one_mul]
  have hs := sin_nonneg_of_nonneg_of_le_pi hd (by linarith [pi_gt_d2])
  have hc := cos_nonneg_of_mem_Icc (show d ∈ Icc (-(π/2)) (π/2) from
    ⟨by linarith [pi_gt_d2],by linarith [pi_gt_d2]⟩)
  have hp := sin_le hd
  have hsc := sin_sq_add_cos_sq d
  have hcs : sin d ≤ cos d := by nlinarith
  have hs' : ‖z‖^2 ≤ (2-2*d)^2 := by
    rw [hZ]
    apply switch_sq hu hv
    · nlinarith
    · nlinarith [mul_le_mul_of_nonneg_left hcs hs]
    · nlinarith [cos_sub_sin hd he]
  nlinarith [norm_nonneg z]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

open scoped ComplexConjugate
variable {g : Curve} {l r a b c δ B m C L : ℝ}

lemma conj_inner (z w : ℂ) : ⟪conj z,conj w⟫ = ⟪z,w⟫ :=
  Complex.conjLIE.inner_map_map _ _

lemma conj_d {f : ℝ → ℂ} {z : ℂ} (h : HasDerivAt f z a) :
    HasDerivAt (fun x => conj (f x)) (conj z) a :=
  Complex.conjCLE.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt a h

lemma conj_smul (t : ℝ) (z : ℂ) : conj (t • z) = t • conj z :=
  Complex.conjCLE.map_smul t z

lemma conj_cap (u v : ℝ) : conj (cap u v) = cap (-v) (-u) := by
  rw [cap,cap,conj_smul,← dir_neg,show -v + -u = -(u+v) by ring,
    show -u - -v = v-u by ring,neg_div]

def backwards (g : Curve) : Curve :=
  ⟨fun r => -conj (g.x (-r)),fun r => -g.s (-r),fun r => -g.t (-r),
    fun r => -g.q (-r),g.j,g.b⟩

lemma real_back {f : ℝ → ℝ} (h : HasDerivAt f a (-r)) :
    HasDerivAt (fun x => -f (-x)) a r := by
  have hh := (h.comp r (hasDerivAt_id' r).neg).neg
  rw [mul_neg,mul_one,neg_neg] at hh
  exact hh

lemma Track.back (h : Track g) : Track (backwards g) := by
  have ds (r : ℝ) : HasDerivAt (backwards g).s (deriv g.s (-r)) r := real_back (h.ds (-r))
  have dt (r : ℝ) : HasDerivAt (backwards g).t (deriv g.t (-r)) r := real_back (h.dt (-r))
  constructor
  · intro r
    simpa [backwards] using h.ball (-r)
  · intro r
    rw [(ds r).deriv]
    exact h.pos _
  · intro r
    rw [(ds r).deriv]
    have he := ((conj_d (h.dx (-r))).scomp r (hasDerivAt_id' r).neg).neg
    rw [neg_smul,one_smul,neg_neg,conj_smul,← dir_neg] at he
    exact he
  · exact fun r => (ds r).differentiableAt.hasDerivAt
  · exact fun r => (dt r).differentiableAt.hasDerivAt
  · intro r
    rw [(dt r).deriv]
    exact real_back (h.dq (-r))

lemma Track.open_right (h : Track g) (hl : l ≤ r) (hr : Rate m C)
    (hd : 0 ≤ δ) (hb : ∃ a ∈ Icc l r, g.t a = B)
    (ht : ∀ x ∈ Icc l r, B ≤ g.t x ∧ g.t x ≤ g.t r)
    (hδ : g.t l + δ ≤ g.t r) (hq : g.q r - g.q l + δ ≤ m) :
    let p := g.t l + δ - B
    let Z := cap B (g.t l + δ)
    let D := E g r - (g.s l - ⟪Z,g.x l⟫)
    let R := g.t r - g.t l - δ + C*(g.q r - g.q l + δ) + p - tau p
    0 ≤ p ∧ p ≤ g.q r - g.q l + δ ∧ D ≤ R ∧ (g.q l < g.q r → D < R) := by
  have hb' : ∃ a ∈ Icc (-r) (-l), (backwards g).t a = -B := by
    obtain ⟨a,ha,rfl⟩ := hb
    exact ⟨-a,⟨neg_le_neg ha.2,neg_le_neg ha.1⟩,by simp [backwards]⟩
  have ht' (x : ℝ) (hx : x ∈ Icc (-r) (-l)) :
      (backwards g).t (-r) ≤ (backwards g).t x ∧ (backwards g).t x ≤ -B := by
    have hm := ht (-x) ⟨by linarith [hx.2],by linarith [hx.1]⟩
    simpa only [backwards,neg_neg] using And.intro (neg_le_neg hm.2) (neg_le_neg hm.1)
  have he := h.back.open_arc (neg_le_neg hl) hr hd hb' ht'
    (by simp only [backwards,neg_neg]; linarith) (by simp only [backwards,neg_neg]; linarith)
  simp only [backwards,E,neg_neg,show -g.t l - δ = -(g.t l + δ) by ring,
    show -B - -(g.t l + δ) = g.t l + δ - B by ring,
    ← conj_cap,dir_neg,inner_neg_right,conj_inner] at he
  unfold E
  dsimp only
  exact ⟨he.1,by linarith [he.2.1],by linarith [he.2.2.1],
    fun hh => by linarith [he.2.2.2 (neg_lt_neg hh)]⟩

def reflected (g : Curve) : Curve :=
  ⟨fun x => conj (g.x x),g.s,-g.t,g.t+g.q,-g.j,2*π*g.j+g.b⟩

lemma reflect_adm (h : admissible L g) : admissible L (reflected g) := by
  have hg := track h
  refine ⟨Complex.conjCLE.contDiff.comp h.1,h.2.1,h.2.2.1.neg,fun r => ?_⟩
  obtain ⟨h1,h2,h3,h4,h5,h6,h7,h8⟩ := h.2.2.2 r
  simp only [reflected,Pi.neg_apply,Pi.add_apply,Complex.norm_conj,dir_neg,
    Int.cast_neg,h5,h6,h7,h8]
  refine ⟨h1,h2,?_,?_,trivial,trivial,by ring,by ring⟩
  · simpa only [conj_smul] using conj_d h3
  · rw [(hg.dt r).neg.deriv,neg_neg]
    convert (hg.dt r).add h4 using 1 <;> try rfl
    rcases le_total 0 (deriv g.t r) with hh|hh
    · rw [max_eq_left hh,max_eq_right (by linarith),add_zero]
    · rw [max_eq_right hh,max_eq_left (by linarith),add_neg_cancel]

lemma reflect_turn (g : Curve) : turn (reflected g) = turn g := by
  simp only [turn,reflected,Int.cast_neg]
  ring

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r c b d : ℝ}

lemma Track.pair (h : Track g) (hf : frame g l r) (hc : c ∈ Icc l r)
    (hb : 0 < b) (h₁ : g.q c - g.q l = b/2) (h₂ : g.q r - g.q c = b/2)
    (hd : 0 ≤ d) (hw : b/2+d < π)
    (h₃ : g.t l ≤ g.t c - d) (h₄ : g.t c + d ≤ g.t r) :
    ∃ A B, g.t l ≤ B ∧ A ≤ g.t r ∧
      let p := A - (g.t c - d)
      let q := g.t c + d - B
      p ∈ Icc (0:ℝ) (b/2+d) ∧ q ∈ Icc (0:ℝ) (b/2+d) ∧
      E g r - E g l < g.t r - g.t l - 2*d + 2*extra (b/2+d) +
        (p - tau p) + (q - tau q) + ‖cap (g.t c - d) A - cap B (g.t c + d)‖ := by
  obtain ⟨x,hx,hx'⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hc.1) h.ct.continuousOn
  obtain ⟨y,hy,hy'⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hc.2) h.ct.continuousOn
  have hm : 0 < b/2+d := by linarith
  have hr := rate hm hw
  have ha := h.open_arc hc.1 hr hd (B := g.t x) ⟨x,hx,rfl⟩
    (fun z hz => ⟨(hf.2 z ⟨hz.1,hz.2.trans hc.2⟩).1,hx' hz⟩) h₃ (by linarith)
  have ht := h.open_right hc.2 hr hd (B := g.t y) ⟨y,hy,rfl⟩
    (fun z hz => ⟨hy' hz,(hf.2 z ⟨hc.1.trans hz.1,hz.2⟩).2⟩) h₄ (by linarith)
  have hp := pay (h.ball c) (cap (g.t c - d) (g.t x)) (cap (g.t y) (g.t c + d))
  refine ⟨g.t x,g.t y,(hf.2 _ ⟨hc.1.trans hy.1,hy.2⟩).1,
    (hf.2 _ ⟨hx.1,hx.2.trans hc.2⟩).2,⟨ha.1,by linarith [ha.2.1]⟩,
    ⟨ht.1,by linarith [ht.2.1]⟩,?_⟩
  have hle := ha.2.2.2 (by linarith)
  have hre := ht.2.2.1
  rw [h₁,div_mul_cancel₀ _ hm.ne'] at hle
  rw [h₂,div_mul_cancel₀ _ hm.ne'] at hre
  linarith only [hle,hre,hp]

lemma Track.split (h : Track g) (hf : frame g l r) (hb : 2.27 ≤ b) (hb' : b ≤ π)
    (ht : g.t r - g.t l = 2*π) (hq : g.q r - g.q l = b) :
    E g r - E g l < 4 + 2*b := by
  obtain ⟨c,hc,hc'⟩ := intermediate_value_Icc hf.1 h.cq.continuousOn
    (show g.q l+b/2 ∈ Icc (g.q l) (g.q r) from ⟨by linarith,by linarith⟩)
  let d := (π-b)/2
  have hd : 0 ≤ d := by unfold d; linarith
  have he : d ≤ 1/2 := by unfold d; linarith [pi_lt_d2]
  have hπ : b/2+d = π/2 := by unfold d; ring
  have hπ' : π/2 < π := by linarith [pi_pos]
  have hp (δ : ℝ) := h.pair (d := δ) hf hc (show 0 < b by linarith) (by linarith) (by linarith)
  by_cases hh : g.t l ≤ g.t c - d ∧ g.t c + d ≤ g.t r
  · obtain ⟨A,B,_,_,ha,hb'',hr⟩ := hp d hd (by linarith) hh.1 hh.2
    rw [hπ] at ha hb'' hr
    have hw := switch hd he (g.t c) ha hb''
    rw [extra,tau_half] at hr
    linarith only [hπ,ht,hr,hw,tau_rebate ha.1 ha.2,tau_rebate hb''.1 hb''.2]
  · obtain ⟨A,B,hB,hA,ha,hb'',hr⟩ := hp 0 (le_refl (0:ℝ)) (by linarith)
      (by simpa using (hf.2 _ hc).1) (by simpa using (hf.2 _ hc).2)
    simp only [sub_zero,add_zero,mul_zero] at ha hb'' hr
    have hsum : A - g.t c + (g.t c - B) ≤ π/2 := by
      by_contra! H
      exact hh ⟨by linarith [ha.2],by linarith [hb''.2]⟩
    have hw := dist_triangle (cap (g.t c) A) (dir (g.t c)) (cap B (g.t c))
    simp only [dist_eq_norm] at hw
    rw [norm_sub_rev (cap (g.t c) A) (dir (g.t c)),cap_start (sub_nonneg.mp ha.1) (by linarith [ha.2]),
      norm_sub_rev (dir (g.t c)),cap_end (sub_nonneg.mp hb''.1) (by linarith [hb''.2])] at hw
    linarith only [ht,hr,hsum,hw,extra_28 (show 0 < b/2 by linarith) (by linarith),
      pi_lt_d2,hb]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r a L : ℝ}

lemma lap (h : admissible L g) (r : ℝ) :
    E g (r+2) - E g r = L ∧ g.t (r+2) = g.t r + 2*π*g.j ∧
    g.q (r+2) = g.q r + g.b := by
  obtain ⟨_,_,_,_,hx,hs,ht,hq⟩ := h.2.2.2 r
  refine ⟨?_,ht,hq⟩
  rw [E,E,hs,ht,dir_period,hx]
  ring

lemma get_min (h : admissible L g) (hj : 0 ≤ g.j) :
    ∃ l, ∀ r ∈ Icc l (l+2), g.t l ≤ g.t r := by
  obtain ⟨x,hx,hmin⟩ := isCompact_Icc.exists_isMinOn
    (nonempty_Icc.mpr (show (0:ℝ) ≤ 2 by norm_num)) (track h).ct.continuousOn
  refine ⟨x,fun r hr => ?_⟩
  rcases le_total r 2 with hh|hh
  · exact hmin ⟨hx.1.trans hr.1,hh⟩
  have h1 : g.t x ≤ g.t (r-2) := hmin ⟨by linarith,by linarith [hr.2,hx.2]⟩
  have h2 := (lap h (r-2)).2.1
  rw [sub_add_cancel] at h2
  rw [h2]
  exact h1.trans (le_add_of_nonneg_right (by positivity))

-- Look before a global maximum. If the final angle is already the maximum,
-- start at the minimum. Otherwise the prefix spends strictly less than π
-- in negative variation, so an entire open interval of length π cannot fall.
lemma seam (h : admissible L g) (hj : g.j = 1) (hb : g.b ≤ π) :
    ∃ c, frame g c (c+2) := by
  have ht (r : ℝ) : g.t (r+2) = g.t r + 2*π := by simpa [hj] using (lap h r).2.1
  have H := track h
  obtain ⟨l,hl⟩ := get_min h (by omega)
  have hl' : l ≤ l+2 := by linarith
  obtain ⟨x,hx,hm⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hl') H.ct.continuousOn
  rcases (show g.t (l+2) ≤ g.t x from hm (right_mem_Icc.mpr hl')).eq_or_lt with he|he
  · exact ⟨l,hl',fun t ht' => ⟨hl t ht',(hm ht').trans_eq he.symm⟩⟩
  have hq := (lap h l).2.2
  have hdrop : g.t x + g.q x ≤ g.t (l+2) + g.q (l+2) := H.mtq hx.2
  have hstep : g.q x - g.q l < π := by linarith
  have hne : ¬ Ioo (g.t x-2*π) (g.t x-π) ⊆ falls g (Icc l x) := by
    intro hs
    have hvol := (measure_mono hs).trans (H.falls_le hx.1)
    rw [Real.volume_Ioo,ENNReal.ofReal_le_ofReal_iff (sub_nonneg.mpr (H.mq hx.1))] at hvol
    linarith
  obtain ⟨y,⟨hy,hy'⟩,hne⟩ := not_subset.mp hne
  obtain ⟨c,hc,hc'⟩ := H.gate_at hx.1 (show g.t l < y by linarith [ht l])
    (by linarith [pi_pos]) hne
  have hcl : c ≤ l+2 := hc.1.2.trans hx.2
  have hy2 : y ≤ g.t (l+2) := by linarith [H.mq hx.1]
  refine ⟨c,by linarith,?_⟩
  intro t htime
  rw [ht c,hc']
  rcases le_total t (l+2) with hh|hh
  · have htm : g.t t ≤ g.t x := hm ⟨hc.1.1.trans htime.1,hh⟩
    refine ⟨?_,by linarith⟩
    rcases le_total t x with h1|h1
    · exact hc' ▸ hc.2.2 _ ⟨htime.1,h1⟩
    · have h2 : g.t x + g.q x ≤ g.t t + g.q t := H.mtq h1
      linarith [H.mq hh,H.mq hx.1]
  · have htc : t-2 ∈ Icc l c := ⟨by linarith,by linarith [htime.2]⟩
    have h4 := ht (t-2)
    rw [sub_add_cancel] at h4
    constructor
    · linarith [ht l,hl (t-2) ⟨htc.1,htc.2.trans hcl⟩]
    · linarith [hc.2.1 _ htc]

lemma one_lap (h : admissible L g) (hj : g.j = 1) (hb : g.b ≤ π) (hl : 2*π < L) :
    0 < g.b ∧ (L < 4+2*g.b ∨ (g.b ≤ π/2 ∧ L < 2*π-g.b+2*tan (g.b/2))) := by
  obtain ⟨c,hc⟩ := seam h hj hb
  obtain ⟨hs,ht,hq⟩ := lap h c
  rw [hj,Int.cast_one,mul_one] at ht
  have H := track h
  have hp : 0 < g.b := by linarith [H.basic hc.1]
  refine ⟨hp,?_⟩
  rcases le_total g.b 2.27 with h1|h1
  · have h2 := H.core_lt hc (rate hp (by linarith [pi_gt_d2])) (by linarith) (by linarith)
    rw [show g.q (c+2)-g.q c = g.b by linarith,div_mul_cancel₀ _ hp.ne'] at h2
    rcases le_total g.b (π/2) with h3|h3
    · right
      unfold extra tau at h2
      exact ⟨h3,by linarith⟩
    · exact Or.inl (by linarith [extra_mid h3 h1])
  · exact Or.inl (by linarith [H.split hc h1 hb (by linarith) (by linarith)])

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {l r x L : ℝ}

/-! The case of turning number zero. An excursion that climbs at least π/2
and returns to its starting angle saves strictly more than π−2 in the
length estimate. -/

lemma Track.peak (h : Track g) (hx : x ∈ Icc l r)
    (hm : ∀ t ∈ Icc l r, g.t t ≤ g.t x)
    (hl : g.t l ≤ g.t x - π/2) (hr : g.t r ≤ g.t x - π/2) :
    E g r - E g l < g.t r - g.t l + 2*(g.q r - g.q l) - π + 2 := by
  let u := g.t x - π/2
  have hu : u ≤ g.t x := by unfold u; linarith [pi_pos]
  have hc := isClosed_le h.ct (continuous_const (y := u))
  obtain ⟨a,⟨ha,ha'⟩,ham⟩ := ((isCompact_Icc (a := l) (b := x)).inter_right hc).exists_isMaxOn
    ⟨l,left_mem_Icc.mpr hx.1,hl⟩ continuous_id'.continuousOn
  obtain ⟨b,⟨hb,hb'⟩,hbm⟩ := ((isCompact_Icc (a := x) (b := r)).inter_right hc).exists_isMinOn
    ⟨r,right_mem_Icc.mpr hx.2,hr⟩ continuous_id'.continuousOn
  have hae : g.t a = u := by
    obtain ⟨t,ht,he⟩ := intermediate_value_Icc ha.2 h.ct.continuousOn
      (show u ∈ Icc (g.t a) (g.t x) from ⟨ha',hu⟩)
    have hh : t ≤ a := ham ⟨⟨ha.1.trans ht.1,ht.2⟩,he.le⟩
    rwa [le_antisymm hh ht.1] at he
  have hbe : g.t b = u := by
    obtain ⟨t,ht,he⟩ := intermediate_value_Icc' hb.1 h.ct.continuousOn
      (show u ∈ Icc (g.t b) (g.t x) from ⟨hb',hu⟩)
    have hh : b ≤ t := hbm ⟨⟨ht.1,ht.2.trans hb.2⟩,he.le⟩
    rwa [le_antisymm ht.2 hh] at he
  have hab := ha.2.trans hb.1
  have hi (t : ℝ) (ht : t ∈ Icc a b) : u ≤ g.t t ∧ g.t t ≤ g.t x := by
    refine ⟨le_of_not_gt fun hn => ?_,hm _ ⟨ha.1.trans ht.1,ht.2.trans hb.2⟩⟩
    rcases le_total t x with ht'|ht'
    · have hh : t ≤ a := ham ⟨⟨ha.1.trans ht.1,ht'⟩,hn.le⟩
      rw [le_antisymm hh ht.1] at hn
      exact hn.ne hae
    · have hh : b ≤ t := hbm ⟨⟨ht',ht.2.trans hb.2⟩,hn.le⟩
      rw [le_antisymm ht.2 hh] at hn
      exact hn.ne hbe
  have ht : g.t x + g.q x ≤ g.t b + g.q b := h.mtq hb.1
  have he : g.t x - u = π/2 := by unfold u; ring
  have hw : g.t x - u < π := by linarith [pi_pos]
  have hq : π/2 ≤ g.q b - g.q a := by linarith [h.mq ha.2]
  have h1 := (h.width hab hi hw).2 (h.backward hab (by linarith [pi_pos]))
  have h2 := pay (h.ball a) (dir u) (cap u (g.t x))
  have h3 := pay (h.ball b) (cap u (g.t x)) (dir u)
  rw [norm_sub_rev] at h3
  rw [cap_start hu hw,he,tau_half] at h2 h3
  have haE := h.basic ha.1
  have hbE := h.basic hb.2
  unfold E at haE hbE ⊢
  rw [hae] at haE
  rw [hbe] at hbE
  linarith only [haE,hbE,hq,h1,h2,h3]

lemma spread (h : admissible L g) (hx : x ∈ Icc l (l+2))
    (hb : ∀ t ∈ Icc l (l+2), g.t l ≤ g.t t ∧ g.t t ≤ g.t x) :
    π < g.t x - g.t l := by
  by_contra! hw
  let u := (g.t l + g.t x)/2
  let F (t : ℝ) := ⟪dir u,g.x t⟫
  let d (t : ℝ) := deriv g.s t * cos (g.t t-u)
  have H := track h
  have hd (t : ℝ) (_ : t ∈ Icc l (l+2)) : HasDerivAt F (d t) t := by
    have p := (hasDerivAt_const t (dir u)).inner ℝ (H.dx t)
    rw [inner_zero_left,add_zero,real_inner_smul_right,dir_inner] at p
    exact p
  have hn (t : ℝ) (ht : t ∈ Icc l (l+2)) : 0 ≤ d t := by
    obtain ⟨h1,h2⟩ := hb t ht
    refine mul_nonneg (H.pos t).le (cos_nonneg_of_mem_Icc ?_)
    unfold u
    exact ⟨by linarith,by linarith⟩
  have h0 : ∃ t ∈ Ioo l (l+2), 0 < d t := by
    rcases (hb x hx).1.eq_or_lt with e|e
    · have he : g.t (l+1) = u := by
        obtain ⟨h1,h2⟩ := hb (l+1) ⟨by linarith,by linarith⟩
        unfold u
        linarith
      exact ⟨l+1,⟨by linarith,by linarith⟩,by simpa [d,he] using H.pos (l+1)⟩
    · obtain ⟨y,hy,he⟩ := intermediate_value_Ioo hx.1 H.ct.continuousOn
        (show u ∈ Ioo (g.t l) (g.t x) from ⟨by unfold u; linarith,by unfold u; linarith⟩)
      exact ⟨y,⟨hy.1,hy.2.trans_le hx.2⟩,by simpa [d,he] using H.pos y⟩
  obtain ⟨t,ht,hpos⟩ := h0
  have hs := track_strict hd hn ht hpos
  unfold F at hs
  rw [(h.2.2.2 l).2.2.2.2.1] at hs
  exact lt_irrefl _ hs

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {L b K : ℝ}

lemma zero_lap (h : admissible L g) (hj : g.j = 0) : L < turn g - 2*π + 4 := by
  have H := track h
  have ht (r : ℝ) : g.t (r+2) = g.t r := by simpa [hj] using (lap h r).2.1
  obtain ⟨l,hl⟩ := get_min h hj.ge
  have hl' : l ≤ l+2 := by linarith
  obtain ⟨x,hx,hm⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hl') H.ct.continuousOn
  have hs := spread h hx (fun t ht' => ⟨hl t ht',hm ht'⟩)
  let m := (g.t l+g.t x)/2
  have h1 : g.t l + π/2 ≤ m := by unfold m; linarith
  have h2 : m ≤ g.t x - π/2 := by unfold m; linarith
  obtain ⟨a,ha,ha'⟩ := intermediate_value_Icc hx.1 H.ct.continuousOn
    (show m ∈ Icc (g.t l) (g.t x) from ⟨by linarith [pi_pos],by linarith [pi_pos]⟩)
  obtain ⟨b,hb,hb'⟩ := intermediate_value_Icc' hx.2 H.ct.continuousOn
    (show m ∈ Icc (g.t (l+2)) (g.t x) from ⟨by linarith [ht l,pi_pos],by linarith [pi_pos]⟩)
  have hp := H.peak (show x ∈ Icc a b from ⟨ha.2,hb.1⟩)
    (fun _ hu => hm ⟨ha.1.trans hu.1,hu.2.trans hb.2⟩) (ha'.trans_le h2) (hb'.trans_le h2)
  have H' := track (reflect_adm h)
  have hmin (t : ℝ) (ht' : t ∈ Icc b (a+2)) :
      (reflected g).t t ≤ (reflected g).t (l+2) := by
    simp only [reflected,Pi.neg_apply,neg_le_neg_iff,ht l]
    rcases le_total t (l+2) with hh|hh
    · exact hl _ ⟨hx.1.trans (hb.1.trans ht'.1),hh⟩
    · have hh' := ht (t-2)
      rw [sub_add_cancel] at hh'
      rw [hh']
      exact hl _ ⟨by linarith,by linarith [ht'.2,ha.2,hx.2]⟩
  have hn := H'.peak (show l+2 ∈ Icc b (a+2) from ⟨hb.2,by linarith [ha.1]⟩) hmin
    (by simp only [reflected,Pi.neg_apply,ht l]; linarith)
    (by simp only [reflected,Pi.neg_apply,ht l,ht a]; linarith)
  have he (r : ℝ) : E (reflected g) r = E g r := by
    simp only [E,reflected,Pi.neg_apply,dir_neg,conj_inner]
  rw [he,he] at hn
  simp only [reflected,Pi.neg_apply,Pi.add_apply] at hn
  obtain ⟨hs',_,hq⟩ := lap h a
  rw [turn,hj,Int.cast_zero]
  linarith only [hs',hq,ht a,hp,hn]

def room (L b : ℝ) :=
  L < 4+2*b ∨ (b ≤ π/2 ∧ L < 2*π-b+2*tan (b/2))

def Bounds (L T : ℝ) (j : ℤ) : Prop :=
  (|j| = 2 ∧ T = 4*π) ∨ (∃ b, 0 < b ∧ T = 2*π+2*b ∧ room L b)

lemma nonneg_case (h : admissible L g) (hl : 2*π < L) (hj : 0 ≤ g.j)
    (hk : turn g ≤ 4*π) : Bounds L (turn g) g.j := by
  have hb : 0 ≤ g.b := by
    have h1 := (track h).mq (show (0:ℝ) ≤ 0+2 by norm_num)
    linarith [(lap h 0).2.2]
  rcases show g.j = 0 ∨ g.j = 1 ∨ 2 ≤ g.j by omega with hz|ho|ht
  · have h0 := zero_lap h hz
    exact Or.inr ⟨(turn g-2*π)/2,by linarith [pi_gt_d2],by ring,Or.inl (by linarith)⟩
  · have he : turn g = 2*π + 2*g.b := by simp [turn,ho]
    have hh := one_lap h ho (by linarith) hl
    exact Or.inr ⟨g.b,hh.1,he,hh.2⟩
  · have ht' : 2 ≤ (g.j : ℝ) := by exact_mod_cast ht
    unfold turn at hk
    have hp := pi_pos
    have hj' : g.j ≤ 2 := by
      suffices (g.j : ℝ) ≤ 2 by exact_mod_cast this
      nlinarith
    refine Or.inl ⟨by rw [abs_of_nonneg hj]; omega,?_⟩
    unfold turn
    nlinarith

lemma bounds (h : admissible L g) (hl : 2*π < L) (hk : turn g ≤ 4*π) :
    Bounds L (turn g) g.j := by
  rcases le_total 0 g.j with hj|hj
  · exact nonneg_case h hl hj hk
  have hb := nonneg_case (reflect_adm h) hl (neg_nonneg.mpr hj) (by rwa [reflect_turn])
  rw [reflect_turn] at hb
  simpa only [Bounds,reflected,abs_neg] using hb

lemma necessary (hl : 2*π < L) (h : admissible L g) (hk : turn g ≤ K) : feasible L K := by
  rcases le_total (4*π) K with hh|hh
  · exact Or.inl hh
  rcases bounds h hl (hk.trans hh) with ⟨_,ht⟩|⟨b,hb,he,hr⟩
  · exact Or.inl (ht ▸ hk)
  · exact Or.inr ⟨b,hb,he ▸ hk,hr⟩

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

/-! Extension of a smooth half of a curve. The second half is the first
traversed backwards and reflected in the real axis. Scalars recording
angle, length and negative variation have additive periods. -/
variable {V : Type} [NormedAddCommGroup V]

def loop (f : ℝ → V) (R : V → V) (d : V) (x : ℝ) : V :=
  let n := ⌊x/2⌋
  let r := x-2*n
  (if r ≤ 1 then f r else R (f (2-r)) + d) + n • d

def joins (f : ℝ → V) (R : V → V) (d : V) : Prop :=
  (∀ x : ℝ, -1/10 < x → x < 0 → R (f (-x)) = f x) ∧
  (∀ x : ℝ, 1 < x → x < 11/10 → R (f (2-x)) + d = f x)

variable {f : ℝ → V} {R : V → V} {d : V} {x : ℝ}

lemma loop_shift (f : ℝ → V) (R : V → V) (d : V) (x : ℝ) (n : ℤ) :
    loop f R d (x+2*n) = loop f R d x + n • d := by
  unfold loop
  rw [show (x+2*n)/2=x/2+n by ring,Int.floor_add_intCast]
  dsimp only
  rw [Int.cast_add,show x+2*n-2*(↑⌊x/2⌋ + (n:ℝ)) = x-2*⌊x/2⌋ by ring,add_smul,add_assoc]

lemma loop_lap (f : ℝ → V) (R : V → V) (d : V) (x : ℝ) :
    loop f R d (x+2) = loop f R d x + d := by
  simpa using loop_shift f R d x 1

lemma joins.first (hj : joins f R d) (hx : x ∈ Icc (0:ℝ) 1) :
    loop f R d =ᶠ[𝓝 x] f := by
  filter_upwards [Ioo_mem_nhds (show -1/10 < x by linarith [hx.1])
    (show x < 11/10 by linarith [hx.2])] with t ht
  rcases lt_or_ge t 0 with he|he
  · have hn : ⌊t/2⌋ = -1 := Int.floor_eq_iff.mpr (by
      push_cast
      exact ⟨by linarith [ht.1],by linarith⟩)
    have hm : ¬ t-2*(-1) ≤ 1 := by linarith [ht.1]
    simp only [loop,hn,Int.cast_neg,Int.cast_one,if_neg hm,neg_smul,one_smul,
      show 2-(t-2*(-1)) = -t by ring,add_neg_cancel_right,hj.1 t ht.1 he]
  · have hn : ⌊t/2⌋ = 0 := Int.floor_eq_iff.mpr (by
      push_cast
      exact ⟨by linarith,by linarith [ht.2]⟩)
    simp only [loop,hn,Int.cast_zero,mul_zero,sub_zero,zero_smul,add_zero]
    split_ifs with ht'
    · rfl
    · exact hj.2 t (lt_of_not_ge ht') ht.2

lemma loop_second (f : ℝ → V) (R : V → V) (d : V) (hx : x ∈ Ioo (1:ℝ) 2) :
    loop f R d =ᶠ[𝓝 x] fun t => R (f (2-t)) + d := by
  filter_upwards [Ioo_mem_nhds hx.1 hx.2] with t ht
  have hn : ⌊t/2⌋ = 0 := Int.floor_eq_iff.mpr (by
    push_cast
    exact ⟨by linarith [ht.1],by linarith [ht.2]⟩)
  simp only [loop,hn,Int.cast_zero,mul_zero,sub_zero,zero_smul,add_zero,if_neg ht.1.not_ge]

lemma in_lap (x : ℝ) : ∃ (n : ℤ) (r : ℝ), x = r+2*n ∧ r ∈ Ico (0:ℝ) 2 := by
  refine ⟨⌊x/2⌋,x-2*⌊x/2⌋,by ring,?_,?_⟩
  · linarith [Int.floor_le (x/2)]
  · linarith [Int.lt_floor_add_one (x/2)]

variable [NormedSpace ℝ V]
lemma joins.smooth (hj : joins f R d) (hf : ContDiff ℝ ∞ f) (hr : ContDiff ℝ ∞ R) :
    ContDiff ℝ ∞ (loop f R d) := by
  apply contDiff_iff_contDiffAt.mpr
  intro x
  obtain ⟨n,r,rfl,hr'⟩ := in_lap x
  have hh : ContDiffAt ℝ ∞ (loop f R d) r := by
    rcases le_or_gt r 1 with h|h
    · exact hf.contDiffAt.congr_of_eventuallyEq (hj.first ⟨hr'.1,h⟩)
    · have hd : ContDiff ℝ ∞ (fun t : ℝ => R (f (2-t)) + d) :=
        (hr.comp (hf.comp (contDiff_const.sub contDiff_id))).add contDiff_const
      exact hd.contDiffAt.congr_of_eventuallyEq (loop_second f R d ⟨h,hr'.2⟩)
  have H : ContDiffAt ℝ ∞ (fun t : ℝ => loop f R d (t-2*n) + n • d) (r+2*n) := by
    apply ContDiffAt.add _ contDiffAt_const
    apply ContDiffAt.comp (g := loop f R d) (f := fun t : ℝ => t-2*n)
    · simpa using hh
    · exact contDiffAt_id.sub contDiffAt_const
  apply H.congr_of_eventuallyEq
  filter_upwards with t
  simpa using loop_shift f R d (t-2*n) n

lemma d_shift {z : V} (hf : HasDerivAt (loop f R d) z x) (n : ℤ) :
    HasDerivAt (loop f R d) z (x+2*n) := by
  have h1 : HasDerivAt (loop f R d) z (x+2*n-2*n) := by simpa using hf
  have h2 := (h1.scomp (x+2*n) ((hasDerivAt_id' _).sub_const (2*(n:ℝ)))).add_const (n • d)
  rw [one_smul] at h2
  apply h2.congr_of_eventuallyEq
  filter_upwards with t
  simpa only [sub_add_cancel,Function.comp_apply] using loop_shift f R d (t-2*n) n

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

open scoped ComplexConjugate
structure Arc where
  x : ℝ → ℂ
  s : ℝ → ℝ
  t : ℝ → ℝ
  q : ℝ → ℝ

def Jet (X : ℝ → ℂ) (S T Q : ℝ → ℝ) (r : ℝ) :=
  ‖X r‖ ≤ 1 ∧ ∃ v a : ℝ, 0 < v ∧ HasDerivAt X (v • dir (T r)) r ∧
    HasDerivAt S v r ∧ HasDerivAt T a r ∧ HasDerivAt Q (max (-a) 0) r

def across (t : ℝ) := π-t

def twice (f : Arc) (L : ℝ) (j : ℤ) (b : ℝ) : Curve :=
  ⟨loop f.x (conj : ℂ → ℂ) 0,loop f.s Neg.neg L,loop f.t across (2*π*j),
    loop f.q Neg.neg b,j,b⟩

structure Ready (f : Arc) (L : ℝ) (j : ℤ) (b : ℝ) : Prop where
  cx : ContDiff ℝ ∞ f.x
  cs : ContDiff ℝ ∞ f.s
  ct : ContDiff ℝ ∞ f.t
  jx : joins f.x (conj : ℂ → ℂ) 0
  js : joins f.s Neg.neg L
  jt : joins f.t across (2*π*j)
  jq : joins f.q Neg.neg b
  jet : ∀ r ∈ Icc (0:ℝ) 1, Jet f.x f.s f.t f.q r

variable {f : Arc} {L b r : ℝ} {j : ℤ}
lemma dir_pi : dir π = -1 := by apply Complex.ext <;> simp

lemma dir_across (a : ℝ) : dir (across a) = -conj (dir a) := by
  rw [across,sub_eq_add_neg,dir_add,dir_pi,dir_neg,neg_one_mul]

lemma back_d {f : ℝ → ℝ} {a : ℝ} (hf : HasDerivAt f a (2-r)) (u d : ℝ) :
    HasDerivAt (fun t => (u-f (2-t))+d) a r := by
  have hh := ((hf.comp r ((hasDerivAt_id' r).const_sub 2)).const_sub u).add_const d
  rw [mul_neg,mul_one,neg_neg] at hh
  exact hh

lemma Ready.in_period (h : Ready f L j b) (hr : r ∈ Ico (0:ℝ) 2) :
    let g := twice f L j b
    Jet g.x g.s g.t g.q r := by
  dsimp only [twice]
  rcases le_or_gt r 1 with e|e
  · have he : r ∈ Icc (0:ℝ) 1 := ⟨hr.1,e⟩
    obtain ⟨hx,v,a,hv,h1,h2,h3,h4⟩ := h.jet r he
    unfold Jet
    rw [(h.jx.first he).eq_of_nhds,(h.jt.first he).eq_of_nhds]
    exact ⟨hx,v,a,hv,h1.congr_of_eventuallyEq (h.jx.first he),
      h2.congr_of_eventuallyEq (h.js.first he),h3.congr_of_eventuallyEq (h.jt.first he),
      h4.congr_of_eventuallyEq (h.jq.first he)⟩
  · have he : r ∈ Ioo (1:ℝ) 2 := ⟨e,hr.2⟩
    obtain ⟨hx,v,a,hv,h1,h2,h3,h4⟩ := h.jet (2-r) ⟨by linarith [hr.2],by linarith⟩
    unfold Jet
    rw [(loop_second f.x _ _ he).eq_of_nhds,(loop_second f.t _ _ he).eq_of_nhds,
      add_zero,Complex.norm_conj,dir_period,dir_across]
    refine ⟨hx,v,a,hv,?_,?_,?_,?_⟩
    · have hh := ((conj_d h1).scomp r ((hasDerivAt_id' r).const_sub 2)).add_const (0:ℂ)
      rw [neg_smul,one_smul,conj_smul,← smul_neg] at hh
      exact hh.congr_of_eventuallyEq (loop_second f.x _ 0 he)
    · have hh := back_d h2 0 L
      simp only [zero_sub] at hh
      exact hh.congr_of_eventuallyEq (loop_second f.s _ L he)
    · exact (back_d h3 π (2*π*j)).congr_of_eventuallyEq (loop_second f.t across _ he)
    · have hh := back_d h4 0 b
      simp only [zero_sub] at hh
      exact hh.congr_of_eventuallyEq (loop_second f.q _ b he)

lemma Ready.finish (h : Ready f L j b) : admissible L (twice f L j b) := by
  refine ⟨h.jx.smooth h.cx Complex.conjCLE.contDiff,h.js.smooth h.cs contDiff_id.neg,
    h.jt.smooth h.ct (contDiff_const.sub contDiff_id),?_⟩
  intro x
  obtain ⟨n,r,rfl,hr⟩ := in_lap x
  obtain ⟨hx,v,a,hv,h1,h2,h3,h4⟩ := h.in_period hr
  dsimp only [twice] at hx h1 h2 h3 h4 ⊢
  rw [loop_lap,add_zero,loop_lap,loop_lap,loop_lap,(d_shift h2 n).deriv,(d_shift h3 n).deriv,
    loop_shift,zsmul_zero,add_zero]
  refine ⟨hx,hv,?_,d_shift h4 n,rfl,rfl,rfl,rfl⟩
  rw [loop_shift,← Int.cast_smul_eq_zsmul ℝ,smul_eq_mul,show (n:ℝ)*(2*π*j) = 2*π*↑(n*j) by push_cast; ring,
    dir_period]
  exact d_shift h1 n

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

open scoped ComplexConjugate

-- An ideal half-curve permits zero speed while the angle changes. U is the
-- progress along a straight segment of length a and direction w.
def Moves (f : Arc) (U : ℝ → ℝ) (a w r : ℝ) : Prop :=
  ∃ v α u : ℝ, 0 ≤ u ∧ a*u ≤ v ∧ (u = 0 ∨ f.t r = w) ∧
    HasDerivAt U u r ∧ HasDerivAt f.x (v • dir (f.t r)) r ∧
    HasDerivAt f.s v r ∧ HasDerivAt f.t α r ∧ HasDerivAt f.q (max (-α) 0) r

structure Model (f : Arc) (U : ℝ → ℝ) (a w h : ℝ) (j : ℤ) (b : ℝ) : Prop where
  ha : 0 < a
  hw : sin w ≠ 0
  cx : ContDiff ℝ ∞ f.x
  cs : ContDiff ℝ ∞ f.s
  ct : ContDiff ℝ ∞ f.t
  cu : ContDiff ℝ ∞ U
  real0 : (f.x 0).im = 0
  real1 : (f.x 1).im = 0
  start : ∀ r, r ≤ 1/10 → f.x r = f.x 0 ∧ f.s r = 0 ∧ f.t r = π/2 ∧ f.q r = 0 ∧ U r = 0
  stop : ∀ r, 9/10 ≤ r → f.x r = f.x 1 ∧ f.s r = h ∧ f.t r = π/2+π*j ∧ f.q r = b/2 ∧ U r = 1
  ball : ∀ r ∈ Icc (0:ℝ) 1, ‖f.x r‖ ≤ 1 ∧ U r ∈ Icc (0:ℝ) 1
  motion : ∀ r ∈ Icc (0:ℝ) 1, Moves f U a w r

variable {f : Arc} {U : ℝ → ℝ} {L a w h b r c ε ρ : ℝ} {j : ℤ}

def walk (T : ℝ → ℝ) (t : ℝ) := ∫ x in (0:ℝ)..t, dir (T x)

lemma walk_d {T : ℝ → ℝ} (ht : Continuous T) (r : ℝ) :
    HasDerivAt (walk T) (dir (T r)) r := by
  have hd : Continuous (fun x => dir (T x)) := dir_smooth.continuous.comp ht
  exact intervalIntegral.integral_hasDerivAt_right (hd.intervalIntegrable _ _)
    hd.stronglyMeasurable.stronglyMeasurableAtFilter hd.continuousAt

lemma walk_smooth {T : ℝ → ℝ} (ht : ContDiff ℝ ∞ T) : ContDiff ℝ ∞ (walk T) := by
  have he : deriv (walk T) = fun r => dir (T r) := funext fun r => (walk_d ht.continuous r).deriv
  rw [contDiff_infty_iff_deriv,he]
  exact ⟨fun r => (walk_d ht.continuous r).differentiableAt,dir_smooth.comp ht⟩

lemma walk_le (T : ℝ → ℝ) (hr : r ∈ Icc (0:ℝ) 1) : ‖walk T r‖ ≤ 1 := by
  refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := 1)
    (f := fun x => dir (T x)) (a := 0) (b := r) (by simp)).trans ?_
  simpa [abs_of_nonneg hr.1] using hr.2

lemma walk_linear {T : ℝ → ℝ} (ht : Continuous T) (x y t : ℝ)
    (he : ∀ r ∈ uIcc x y, T r = t) :
    walk T y = walk T x + (y-x) • dir t := by
  have hd : Continuous (fun z => dir (T z)) := dir_smooth.continuous.comp ht
  unfold walk
  rw [← intervalIntegral.integral_add_adjacent_intervals (hd.intervalIntegrable 0 x)
    (hd.intervalIntegrable x y)]
  congr 1
  rw [← intervalIntegral.integral_const]
  exact intervalIntegral.integral_congr fun z hz => congrArg dir (he z hz)

def adjust (f : Arc) (U : ℝ → ℝ) (w c ε ρ : ℝ) : Arc :=
  ⟨fun r => ρ • (f.x r + ε • (walk f.t r + (c*U r) • dir w)),
    fun r => ρ * (f.s r + ε * (r+c*U r)),f.t,f.q⟩

lemma Model.regular (H : Model f U a w h j b)
    (hp : 0 < ε) (hq : 0 < ρ) (ha : 0 ≤ a+ε*c) (hr : r ∈ Icc (0:ℝ) 1)
    (hd : ρ*(1+ε*(1+|c|)) ≤ 1) :
    let g := adjust f U w c ε ρ
    Jet g.x g.s g.t g.q r := by
  dsimp only [adjust]
  obtain ⟨v,α,u,hu,hv,hw,du,dx,ds,dt,dq⟩ := H.motion r hr
  obtain ⟨hb,hub⟩ := H.ball r hr
  refine ⟨?_,ρ*(v+ε*(1+c*u)),α,?_,?_,?_,dt,dq⟩
  · rw [norm_smul,Real.norm_of_nonneg hq.le]
    refine le_trans (mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans
      (add_le_add hb ?_)) hq.le) hd
    rw [norm_smul,Real.norm_of_nonneg hp.le]
    refine mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans
      (add_le_add (walk_le _ hr) ?_)) hp.le
    rw [norm_smul,dir_norm,mul_one,Real.norm_eq_abs,abs_mul,abs_of_nonneg hub.1]
    exact mul_le_of_le_one_right (abs_nonneg _) hub.2
  · exact mul_pos hq (by nlinarith only [hp,hv,mul_nonneg ha hu])
  · have hw' : (c*u) • dir w = (c*u) • dir (f.t r) := by
      rcases hw with e|e <;> simp [e]
    have hh := (((dx.add (((walk_d H.ct.continuous r).add
      ((du.const_mul c).smul_const (dir w))).const_smul ε))).const_smul ρ)
    rw [hw',show dir (f.t r) + (c*u) • dir (f.t r) = (1+c*u) • dir (f.t r) by
      rw [add_smul,one_smul],smul_smul,← add_smul,smul_smul] at hh
    exact hh
  · exact (ds.add (((hasDerivAt_id' r).add (du.const_mul c)).const_mul ε)).const_mul ρ

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

open scoped ComplexConjugate

variable {f : Arc} {U : ℝ → ℝ} {L a w h b r c ε ρ : ℝ} {j : ℤ}

lemma fix_real {z : ℂ} (h : z.im = 0) : conj z = z := by
  apply Complex.ext <;> simp [h]

lemma flip_dir (j : ℤ) : conj (dir (π/2+π*j)) = -dir (π/2+π*j) := by
  have he := dir_across (π/2+π*j)
  rw [show across (π/2+π*j) = π/2+π*j+2*π*(-j : ℤ) by unfold across; push_cast; ring,
    dir_period] at he
  exact neg_eq_iff_eq_neg.mp he.symm

lemma Model.walk0 (H : Model f U a w h j b) (hr : r ≤ 1/10) :
    walk f.t r = r • dir (π/2) := by
  have hh := walk_linear H.ct.continuous 0 r (π/2) fun t ht =>
    (H.start t (ht.2.trans (max_le (by norm_num) hr))).2.2.1
  simpa [walk] using hh

lemma Model.walk1 (H : Model f U a w h j b) (hr : 9/10 ≤ r) :
    walk f.t r = walk f.t 1 + (r-1) • dir (π/2+π*j) :=
  walk_linear H.ct.continuous 1 r (π/2+π*j) fun t ht =>
    (H.stop t ((le_min (by norm_num) hr).trans ht.1)).2.2.1

lemma Model.join_x (H : Model f U a w h j b) (ε ρ : ℝ)
    (hc : (walk f.t 1).im + c*sin w = 0) :
    joins (adjust f U w c ε ρ).x (conj : ℂ → ℂ) 0 := by
  have he : conj (walk f.t 1 + c • dir w) = walk f.t 1 + c • dir w := by
    apply fix_real
    simpa [Complex.real_smul] using hc
  constructor
  · intro x hx hx'
    have h1 : x ≤ 1/10 := by linarith
    have h2 : -x ≤ 1/10 := by linarith
    have h3 : conj (dir (π/2)) = -dir (π/2) := by simpa using flip_dir 0
    simp only [adjust,(H.start x h1).1,(H.start (-x) h2).1,(H.start x h1).2.2.2.2,
      (H.start (-x) h2).2.2.2.2,H.walk0 h1,H.walk0 h2,mul_zero,zero_smul,add_zero,
      conj_smul,map_add,fix_real H.real0,neg_smul,map_neg,h3,smul_neg,neg_neg]
  · intro x hx hx'
    have h1 : 9/10 ≤ x := by linarith
    have h2 : 9/10 ≤ 2-x := by linarith
    have h3 : conj (walk f.t (2-x) + c • dir w) = walk f.t x + c • dir w := by
      rw [H.walk1 h2,H.walk1 h1,add_right_comm,show 2-x-1 = -(x-1) by ring,map_add,he,
        conj_smul,flip_dir,neg_smul,smul_neg,neg_neg,add_right_comm]
    simp only [adjust,(H.stop x h1).1,(H.stop (2-x) h2).1,(H.stop x h1).2.2.2.2,
      (H.stop (2-x) h2).2.2.2.2,mul_one,add_zero]
    rw [conj_smul,map_add,fix_real H.real1,conj_smul,h3]

lemma Model.ready (H : Model f U a w h j b) (hp : 0 < ε) (hq : 0 < ρ)
    (ha : 0 ≤ a+ε*c) (hd : ρ*(1+ε*(1+|c|)) ≤ 1)
    (hc : (walk f.t 1).im + c*sin w = 0) (hL : ρ*(2*(h+ε*(1+c))) = L) :
    Ready (adjust f U w c ε ρ) L j b := by
  have hU := H.cu
  have hw := walk_smooth H.ct
  have hx := H.cx
  have hs := H.cs
  refine ⟨?_,?_,H.ct,H.join_x ε ρ hc,?_,?_,?_,fun r hr => H.regular hp hq ha hr hd⟩
  · dsimp only [adjust]
    fun_prop
  · dsimp only [adjust]
    fun_prop
  · constructor
    · intro x hx hx'
      obtain ⟨_,s,_,_,u⟩ := H.start x (by linarith)
      obtain ⟨_,s',_,_,u'⟩ := H.start (-x) (by linarith)
      simp only [adjust,s,u,s',u']
      ring
    · intro x hx hx'
      obtain ⟨_,s,_,_,u⟩ := H.stop x (by linarith)
      obtain ⟨_,s',_,_,u'⟩ := H.stop (2-x) (by linarith)
      simp only [adjust,s,u,s',u']
      linarith only [hL]
  · constructor
    · intro x hx hx'
      simp only [adjust,across,(H.start x (by linarith)).2.2.1,(H.start (-x) (by linarith)).2.2.1]
      ring
    · intro x hx hx'
      simp only [adjust,across,(H.stop x (by linarith)).2.2.1,(H.stop (2-x) (by linarith)).2.2.1]
      ring
  · constructor
    · intro x hx hx'
      simp only [adjust,(H.start x (by linarith)).2.2.2.1,(H.start (-x) (by linarith)).2.2.2.1,neg_zero]
    · intro x hx hx'
      simp only [adjust,(H.stop x (by linarith)).2.2.2.1,(H.stop (2-x) (by linarith)).2.2.2.1]
      ring

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {f : Arc} {U : ℝ → ℝ} {L a w h b r c ε ρ : ℝ} {j : ℤ}

lemma small_step (ha : 0 < a) (hl : 0 < L) (hh : L < 2*h) (c : ℝ) :
    ∃ ε ρ : ℝ, 0 < ε ∧ 0 < ρ ∧ 0 ≤ a+ε*c ∧ ρ*(1+ε*(1+|c|)) ≤ 1 ∧
      ρ*(2*(h+ε*(1+c))) = L := by
  have h1 : ∀ᶠ t : ℝ in 𝓝 0, 0 < a+t*c :=
    (isOpen_lt continuous_const (by fun_prop : Continuous (fun t => a+t*c))).mem_nhds
      (show (0:ℝ) < a+0*c by simpa using ha)
  have h2 : ∀ᶠ t : ℝ in 𝓝 0, L*(1+t*(1+|c|)) < 2*(h+t*(1+c)) :=
    (isOpen_lt (by fun_prop : Continuous (fun t => L*(1+t*(1+|c|))))
      (by fun_prop : Continuous (fun t => 2*(h+t*(1+c))))).mem_nhds
      (show L*(1+0*(1+|c|)) < 2*(h+0*(1+c)) by simpa using hh)
  obtain ⟨t,ht,h3,h4⟩ := ((show ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t from self_mem_nhdsWithin).and
    ((h1.and h2).filter_mono nhdsWithin_le_nhds)).exists
  have hp : 0 < 2*(h+t*(1+c)) := lt_trans (by positivity) h4
  exact ⟨t,L/(2*(h+t*(1+c))),ht,div_pos hl hp,h3.le,by
    rw [div_mul_eq_mul_div,div_le_iff₀ hp,one_mul]; exact h4.le,div_mul_cancel₀ L hp.ne'⟩

lemma Model.realize (H : Model f U a w h j b) (hl : 0 < L) (hh : L < 2*h) :
    ∃ g, admissible L g ∧ turn g = 2*π*j + 2*b := by
  let c := -(walk f.t 1).im / sin w
  have hc : (walk f.t 1).im + c*sin w = 0 := by
    unfold c
    rw [div_mul_cancel₀ _ H.hw,add_neg_cancel]
  obtain ⟨ε,ρ,hp,hq,ha,hd,hL⟩ := small_step H.ha hl hh c
  exact ⟨_,(H.ready hp hq ha hd hc hL).finish,rfl⟩

-- Disjoint smooth transitions, so only one of turning, travelling on a
-- straight segment and travelling on a circular arc occurs at a time.
def step (k r : ℝ) : ℝ := Real.smoothTransition (20*r-k)

variable {k : ℝ}

lemma step_smooth (k : ℝ) : ContDiff ℝ ∞ (step k) :=
  Real.smoothTransition.contDiff.comp (by fun_prop : ContDiff ℝ ∞ (fun r : ℝ => 20*r-k))

lemma step_d (k r : ℝ) : HasDerivAt (step k) (deriv (step k) r) r :=
  ((step_smooth k).differentiable (by simp) r).hasDerivAt

lemma step_range (k r : ℝ) : step k r ∈ Icc (0:ℝ) 1 :=
  ⟨Real.smoothTransition.nonneg _,Real.smoothTransition.le_one _⟩

lemma step_pos (k r : ℝ) : 0 ≤ deriv (step k) r := by
  have hm : Monotone (step k) :=
    fun _ _ hab => Real.smoothTransition.monotone (by linarith)
  exact hm.deriv_nonneg

lemma early (h : 20*r < k) : step k r = 0 ∧ deriv (step k) r = 0 := by
  have he : step k =ᶠ[𝓝 r] (fun _ => (0:ℝ)) := by
    filter_upwards [gt_mem_nhds (show r < k/20 by linarith)] with t ht
    exact Real.smoothTransition.zero_of_nonpos (by change t < k/20 at ht; linarith)
  exact ⟨he.eq_of_nhds,(he.deriv_eq.trans (deriv_const _ _))⟩

lemma late (h : k+1 < 20*r) : step k r = 1 ∧ deriv (step k) r = 0 := by
  have he : step k =ᶠ[𝓝 r] (fun _ => (1:ℝ)) := by
    filter_upwards [lt_mem_nhds (show (k+1)/20 < r by linarith)] with t ht
    exact Real.smoothTransition.one_of_one_le (by change (k+1)/20 < t at ht; linarith)
  exact ⟨he.eq_of_nhds,(he.deriv_eq.trans (deriv_const _ _))⟩

lemma active (h : deriv (step k) r ≠ 0) : k ≤ 20*r ∧ 20*r ≤ k+1 :=
  ⟨le_of_not_gt fun e => h (early e).2,le_of_not_gt fun e => h (late e).2⟩

lemma along {x y : ℝ} {d : ℝ} (a : ℝ) (h : d ≠ 0 → x = y) :
    (a*d) • dir x = (a*d) • dir y := by
  by_cases e : d = 0
  · simp [e]
  · rw [h e]

lemma dir_quarter (x : ℝ) : dir x * Complex.I = dir (π/2+x) := by
  have he : dir (π/2) = Complex.I := by apply Complex.ext <;> simp
  rw [dir_add,he,mul_comm]

lemma dir_half (x : ℝ) : dir (π+x) = -dir x := by
  rw [dir_add,dir_pi,neg_one_mul]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {v L : ℝ}

lemma chord_ball {x y : ℂ} (hx : ‖x‖ ≤ 1) (hy : ‖y‖ ≤ 1) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) :
    ‖(1-t) • x + t • y‖ ≤ 1 := by
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul,norm_smul,Real.norm_of_nonneg ht.1,Real.norm_of_nonneg (sub_nonneg.mpr ht.2)]
  nlinarith [ht.1,ht.2]

-- Turning number one. Start on the real axis, turn back through v,
-- take a tangent segment to exp(iv), turn through 2v and follow the circle.
def dent (v : ℝ) : Arc :=
  ⟨fun r => dir (v+(π-v)*step 12 r) - (tan v*(1-step 6 r)) • dir (π/2-v),
    fun r => (π-v)*step 12 r + tan v*step 6 r,
    fun r => π/2-v*step 3 r + (2*v)*step 9 r + (π-v)*step 12 r,
    fun r => v*step 3 r⟩

lemma dent_end (hv : 0 < v) (hu : v ≤ π/4) :
    let z := dir v - tan v • dir (π/2-v)
    z.im = 0 ∧ ‖z‖ ≤ 1 := by
  have hp : v < π/2 := by linarith [pi_pos]
  have hc := cos_pos_of_mem_Ioo (show v ∈ Ioo (-(π/2)) (π/2)
    from ⟨by linarith [pi_pos],hp⟩)
  have ht := hv.trans (lt_tan hv hp)
  have ht' : tan v ≤ 1 := (strictMonoOn_tan.monotoneOn
    (show v ∈ Ioo (-(π/2)) (π/2) from ⟨by linarith [pi_pos],hp⟩)
    ⟨by linarith [pi_pos],by linarith [pi_pos]⟩ hu).trans_eq tan_pi_div_four
  let z := dir v - tan v • dir (π/2-v)
  have hm : z.im = 0 := by
    simp only [z,Complex.sub_im,dir_im,Complex.real_smul,Complex.mul_im,Complex.ofReal_re,
      Complex.ofReal_im,zero_mul,add_zero,sin_pi_div_two_sub,tan_eq_sin_div_cos,
      div_mul_cancel₀ _ hc.ne',sub_self]
  refine ⟨hm,?_⟩
  change ‖z‖ ≤ 1
  have hh : z.re = cos v-tan v*sin v := by
    simp only [z,Complex.sub_re,dir_re,Complex.real_smul,Complex.mul_re,Complex.ofReal_re,
      Complex.ofReal_im,zero_mul,sub_zero,cos_pi_div_two_sub]
  have hn : -1 ≤ z.re ∧ z.re ≤ 1 := by
    have hs := sin_nonneg_of_nonneg_of_le_pi hv.le (by linarith)
    constructor <;> nlinarith [cos_le_one v,sin_le_one v]
  have he : ‖z‖^2 = z.re^2 := by rw [Complex.sq_norm,Complex.normSq_apply,hm]; ring
  nlinarith [hn.1,hn.2]

lemma dent_motion (hv : 0 < v) (hu : v ≤ π/4) (r : ℝ) :
    Moves (dent v) (step 6) (tan v) (π/2-v) r := by
  let d (k : ℝ) := deriv (step k) r
  have hd (k : ℝ) : 0 ≤ d k := step_pos k r
  have hch : d 6 ≠ 0 → (dent v).t r = π/2-v := by
    intro e
    obtain ⟨h1,h2⟩ := active e
    simp only [dent,(late (show 3+1 < 20*r by linarith)).1,
      (early (show 20*r < 9 by linarith)).1,(early (show 20*r < 12 by linarith)).1]
    ring
  have har : d 12 ≠ 0 → π/2+(v+(π-v)*step 12 r) = (dent v).t r := by
    intro e
    obtain ⟨h1,h2⟩ := active e
    simp only [dent,(late (show 3+1 < 20*r by linarith)).1,(late (show 9+1 < 20*r by linarith)).1]
    ring
  refine ⟨(π-v)*d 12 + tan v*d 6,-(v*d 3) + (2*v)*d 9 + (π-v)*d 12,d 6,hd 6,
    le_add_of_nonneg_left (mul_nonneg (by linarith) (hd _)),or_iff_not_imp_left.mpr hch,step_d 6 r,
    ?_,?_,?_,?_⟩
  · have hx := (dir_d (((step_d 12 r).const_mul (π-v)).const_add v)).sub
      ((((step_d 6 r).const_sub 1).const_mul (tan v)).smul_const (dir (π/2-v)))
    rw [dir_quarter,mul_neg,neg_smul,sub_neg_eq_add,along (π-v) har,
      along (tan v) (fun h => (hch h).symm),← add_smul] at hx
    exact hx
  · exact ((step_d 12 r).const_mul (π-v)).add ((step_d 6 r).const_mul (tan v))
  · exact ((((step_d 3 r).const_mul v).const_sub (π/2)).add
      ((step_d 9 r).const_mul (2*v))).add ((step_d 12 r).const_mul (π-v))
  · suffices max (-(-(v*d 3)+(2*v)*d 9+(π-v)*d 12)) 0 = v*d 3 by
      rw [this]
      exact (step_d 3 r).const_mul v
    by_cases e : d 3 = 0
    · rw [e,mul_zero,max_eq_right]
      nlinarith [hd 9,hd 12]
    · have he := (active e).2
      have h9 : d 9 = 0 := (early (show 20*r < 9 by linarith)).2
      have h12 : d 12 = 0 := (early (show 20*r < 12 by linarith)).2
      simp [h9,h12,max_eq_left (mul_nonneg hv.le (hd 3))]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {v L : ℝ}

lemma begin_steps (r : ℝ) (hr : r ≤ 1/10) :
    step 3 r = 0 ∧ step 6 r = 0 ∧ step 9 r = 0 ∧ step 12 r = 0 ∧ step 15 r = 0 :=
  ⟨(early (by linarith)).1,(early (by linarith)).1,(early (by linarith)).1,
    (early (by linarith)).1,(early (by linarith)).1⟩

lemma end_steps (r : ℝ) (hr : 9/10 ≤ r) :
    step 3 r = 1 ∧ step 6 r = 1 ∧ step 9 r = 1 ∧ step 12 r = 1 ∧ step 15 r = 1 :=
  ⟨(late (by linarith)).1,(late (by linarith)).1,(late (by linarith)).1,
    (late (by linarith)).1,(late (by linarith)).1⟩

lemma dent_model (hv : 0 < v) (hu : v ≤ π/4) :
    Model (dent v) (step 6) (tan v) (π/2-v) (π-v+tan v) 1 (2*v) := by
  have hD := dir_smooth
  have h3 := step_smooth 3
  have h6 := step_smooth 6
  have h9 := step_smooth 9
  have h12 := step_smooth 12
  have he := dent_end hv hu
  obtain ⟨_,e60,_,e120,_⟩ := begin_steps 0 (by norm_num)
  obtain ⟨_,e61,_,e121,_⟩ := end_steps 1 (by norm_num)
  have hx0 : (dent v).x 0 = dir v - tan v • dir (π/2-v) := by
    simp [dent,e60,e120]
  have hx1 : (dent v).x 1 = dir π := by simp [dent,e61,e121]
  refine ⟨hv.trans (lt_tan hv (by linarith)),?_,?_,?_,?_,h6,?_,?_,?_,?_,?_,
    fun r _ => dent_motion hv hu r⟩
  · exact (sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)).ne'
  · dsimp only [dent]
    fun_prop
  · dsimp only [dent]
    fun_prop
  · dsimp only [dent]
    fun_prop
  · rw [hx0]
    exact he.1
  · simp [hx1]
  · intro r hr
    obtain ⟨a,b,c,d,_⟩ := begin_steps r hr
    rw [hx0]
    simp [dent,a,b,c,d]
  · intro r hr
    obtain ⟨a,b,c,d,_⟩ := end_steps r hr
    rw [hx1]
    simp [dent,a,b,c,d]
    ring
  · intro r _
    refine ⟨?_,step_range _ _⟩
    rcases lt_or_ge (20*r) 12 with hh|hh
    · have H := chord_ball he.2 (dir_norm v).le (step_range 6 r)
      have e : (dent v).x r =
          (1-step 6 r) • (dir v-tan v • dir (π/2-v)) + (step 6 r) • dir v := by
        simp only [dent,(early hh).1,mul_zero,add_zero]
        module
      rw [e]
      exact H
    · simp [dent,(late (show 6+1 < 20*r by linarith)).1]

lemma dent_exists (hl : 0 < L) (hv : 0 < v) (hu : v ≤ π/4)
    (hh : L < 2*π - 2*v + 2*tan v) :
    ∃ g, admissible L g ∧ turn g = 2*π + 4*v := by
  obtain ⟨g,hg,ht⟩ := (dent_model hv hu).realize hl (by linarith)
  rw [Int.cast_one] at ht
  exact ⟨g,hg,by linarith⟩

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {v L : ℝ}

-- Turning number zero. Travel from 1 to exp(iv), cross a diameter, then
-- follow the circle clockwise to −1. The two turns at the chord cancel.
def crosscut (v : ℝ) : Arc :=
  ⟨fun r => (dir (v*step 3 r) + (2*step 9 r) • dir (π+v)) +
      (dir v - dir (v*(1-step 15 r))),
    fun r => v*step 3 r + 2*step 9 r + v*step 15 r,
    fun r => π/2+v*step 3 r + (π/2)*step 6 r - (π/2)*step 12 r - v*step 15 r,
    fun r => (π/2)*step 12 r + v*step 15 r⟩

lemma cross_motion (hv : 0 < v) (r : ℝ) :
    Moves (crosscut v) (step 9) 2 (π+v) r := by
  let d (k : ℝ) := deriv (step k) r
  have hd (k : ℝ) : 0 ≤ d k := step_pos k r
  have hch : d 9 ≠ 0 → (crosscut v).t r = π+v := by
    intro e
    obtain ⟨p,q⟩ := active e
    simp only [crosscut,(late (show 3+1 < 20*r by linarith)).1,
      (late (show 6+1 < 20*r by linarith)).1,(early (show 20*r < 12 by linarith)).1,
      (early (show 20*r < 15 by linarith)).1]
    ring
  have har : d 3 ≠ 0 → π/2+v*step 3 r = (crosscut v).t r := by
    intro e
    obtain ⟨p,q⟩ := active e
    simp [crosscut,(early (show 20*r < 6 by linarith)).1,(early (show 20*r < 12 by linarith)).1,
      (early (show 20*r < 15 by linarith)).1]
  have hbr : d 15 ≠ 0 → π/2+v*(1-step 15 r) = (crosscut v).t r := by
    intro e
    obtain ⟨p,q⟩ := active e
    simp only [crosscut,(late (show 3+1 < 20*r by linarith)).1,
      (late (show 6+1 < 20*r by linarith)).1,(late (show 12+1 < 20*r by linarith)).1]
    ring
  refine ⟨v*d 3 + 2*d 9 + v*d 15,v*d 3 + π/2*d 6 - π/2*d 12 - v*d 15,d 9,hd 9,
    by linarith [mul_nonneg hv.le (hd 3),mul_nonneg hv.le (hd 15)],
    or_iff_not_imp_left.mpr hch,step_d 9 r,?_,?_,?_,?_⟩
  · have hx := ((dir_d ((step_d 3 r).const_mul v)).add
      (((step_d 9 r).const_mul 2).smul_const (dir (π+v)))).add
      ((dir_d (((step_d 15 r).const_sub 1).const_mul v)).const_sub (dir v))
    simp only [dir_quarter,mul_neg,neg_smul,neg_neg] at hx
    rw [along v har,along 2 (fun h => (hch h).symm),along v hbr,← add_smul,← add_smul] at hx
    exact hx
  · exact (((step_d 3 r).const_mul v).add ((step_d 9 r).const_mul 2)).add
      ((step_d 15 r).const_mul v)
  · exact (((((step_d 3 r).const_mul v).const_add (π/2)).add
      ((step_d 6 r).const_mul (π/2))).sub ((step_d 12 r).const_mul (π/2))).sub
      ((step_d 15 r).const_mul v)
  · suffices max (-(v*d 3 + π/2*d 6 - π/2*d 12 - v*d 15)) 0 = π/2*d 12 + v*d 15 by
      rw [this]
      exact ((step_d 12 r).const_mul (π/2)).add ((step_d 15 r).const_mul v)
    rcases lt_or_ge (20*r) 12 with hh|hh
    · have h12 : d 12 = 0 := (early hh).2
      have h15 : d 15 = 0 := (early (show 20*r < 15 by linarith)).2
      rw [h12,h15,max_eq_right]
      · ring
      · nlinarith [hd 3,hd 6,pi_pos]
    · have h3 : d 3 = 0 := (late (show 3+1 < 20*r by linarith)).2
      have h6 : d 6 = 0 := (late (show 6+1 < 20*r by linarith)).2
      rw [h3,h6,max_eq_left]
      · ring
      · nlinarith [hd 12,hd 15,pi_pos]

lemma cross_ball (v r : ℝ) : ‖(crosscut v).x r‖ ≤ 1 := by
  rcases lt_or_ge (20*r) 9 with h9|h9
  · simp [crosscut,(early h9).1,(early (show 20*r < 15 by linarith)).1]
  rcases lt_or_ge (20*r) 15 with h15|h15
  · have H := chord_ball (dir_norm v).le (show ‖-dir v‖ ≤ 1 by simp) (step_range 9 r)
    have e : (crosscut v).x r = (1-step 9 r) • dir v + (step 9 r) • (-dir v) := by
      simp only [crosscut,(late (show 3+1 < 20*r by linarith)).1,mul_one,dir_half,(early h15).1,
        sub_zero]
      module
    rw [e]
    exact H
  · have e : (crosscut v).x r = -dir (v*(1-step 15 r)) := by
      simp only [crosscut,(late (show 3+1 < 20*r by linarith)).1,
        (late (show 9+1 < 20*r by linarith)).1,mul_one,dir_half]
      module
    simp [e]

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {v L : ℝ}

lemma cross_model (hv : 0 < v) (hu : v ≤ π/2) :
    Model (crosscut v) (step 9) 2 (π+v) (2+2*v) 0 (π+2*v) := by
  have hD := dir_smooth
  have h3 := step_smooth 3
  have h6 := step_smooth 6
  have h9 := step_smooth 9
  have h12 := step_smooth 12
  have h15 := step_smooth 15
  obtain ⟨e30,_,e90,_,e150⟩ := begin_steps 0 (by norm_num)
  obtain ⟨e31,_,e91,_,e151⟩ := end_steps 1 (by norm_num)
  have hx0 : (crosscut v).x 0 = 1 := by simp [crosscut,e30,e90,e150]
  have hx1 : (crosscut v).x 1 = -1 := by
    simp only [crosscut,e31,e91,e151,dir_half,mul_one,sub_self,mul_zero,dir_zero]
    module
  refine ⟨by norm_num,?_,?_,?_,?_,h9,?_,?_,?_,?_,fun r _ => ⟨cross_ball _ _,step_range _ _⟩,
    fun r _ => cross_motion hv r⟩
  · rw [add_comm,sin_add_pi]
    exact neg_ne_zero.mpr (sin_pos_of_pos_of_lt_pi hv (by linarith)).ne'
  · dsimp only [crosscut]
    fun_prop
  · dsimp only [crosscut]
    fun_prop
  · dsimp only [crosscut]
    fun_prop
  · simp [hx0]
  · simp [hx1]
  · intro r hr
    obtain ⟨a,b,c,d,e⟩ := begin_steps r hr
    rw [hx0]
    simp [crosscut,a,b,c,d,e]
  · intro r hr
    obtain ⟨a,b,c,d,e⟩ := end_steps r hr
    refine ⟨?_,?_,?_,?_,c⟩
    · simp only [crosscut,a,c,e,e31,e91,e151]
    · simp only [crosscut,a,c,e]
      ring
    · simp only [crosscut,a,b,d,e,Int.cast_zero]
      ring
    · simp only [crosscut,d,e]
      ring

lemma cross_exists (hl : 0 < L) (hv : 0 < v) (hu : v ≤ π/2)
    (hh : L < 4 + 4*v) :
    ∃ g, admissible L g ∧ turn g = 2*π + 4*v := by
  obtain ⟨g,hg,ht⟩ := (cross_model hv hu).realize hl (by linarith)
  rw [Int.cast_zero] at ht
  exact ⟨g,hg,by linarith⟩

lemma twice_circle (hl : 0 < L) (hu : L < 4*π) :
    ∃ g, admissible L g ∧ turn g = 4*π := by
  let R := L/(4*π)
  let X := fun r : ℝ => R • dir (2*π*r)
  let g : Curve := ⟨X,fun r => L/2*r,fun r => π/2+2*π*r,fun _ => 0,2,0⟩
  refine ⟨g,?_,?_⟩
  · have hD := dir_smooth
    refine ⟨?_,?_,?_,?_⟩
    · dsimp only [g,X]
      fun_prop
    · dsimp only [g]
      fun_prop
    · dsimp only [g]
      fun_prop
    intro r
    have ht := (hasDerivAt_id' r).const_mul (2*π)
    have hs := (hasDerivAt_id' r).const_mul (L/2)
    have hh : HasDerivAt (fun x : ℝ => π/2+2*π*x) (2*π) r := by
      simpa only [mul_one] using ht.const_add (π/2)
    dsimp only [g]
    rw [hs.deriv,hh.deriv,mul_one]
    refine ⟨?_,by positivity,?_,?_,?_,by ring,?_,by ring⟩
    · unfold X
      rw [norm_smul,dir_norm,mul_one,Real.norm_of_nonneg (by unfold R; positivity)]
      exact (div_lt_one (by positivity)).mpr hu |>.le
    · have dx := (dir_d ht).const_smul R
      rw [dir_quarter,mul_one,smul_smul,show R*(2*π) = L/2 by
        unfold R
        field_simp
        ring] at dx
      exact dx
    · rw [max_eq_right (by linarith [pi_pos])]
      exact hasDerivAt_const r (0:ℝ)
    · unfold X
      rw [show 2*π*(r+2) = 2*π*r + 2*π*↑(2:ℤ) by push_cast; ring,dir_period]
    · push_cast
      ring
  · norm_num [turn,g]
    ring

end
end TurnDisk

namespace TurnDisk
open OMA.S_mo_361933
open Set Filter Topology Real MeasureTheory
open scoped Real ContDiff RealInnerProductSpace Interval
noncomputable section

variable {g : Curve} {L K b : ℝ}

lemma sufficient (hl : 0 < L) (hu : L < 4*π) (hk : feasible L K) :
    ∃ g, admissible L g ∧ turn g ≤ K := by
  rcases le_or_gt (4*π) K with hp|hp
  · obtain ⟨g,hg,he⟩ := twice_circle hl hu
    exact ⟨g,hg,he.trans_le hp⟩
  obtain ⟨b,hb,hb',hr⟩ := hk.resolve_left hp.not_ge
  rcases hr with hr|⟨he,hr⟩
  · obtain ⟨g,hg,ht⟩ := cross_exists hl (half_pos hb) (by linarith) (by linarith)
    exact ⟨g,hg,by linarith⟩
  · obtain ⟨g,hg,ht⟩ := dent_exists hl (half_pos hb) (by linarith) (by linarith)
    exact ⟨g,hg,by linarith⟩

lemma under (hb : 0 < b) (hr : room L b) : ∃ K < 2*π+2*b, feasible L K := by
  have hs : ∀ᶠ x in 𝓝[<] b, 0 < x := mem_nhdsWithin_of_mem_nhds (lt_mem_nhds hb)
  have ht : ∀ᶠ x in 𝓝[<] b, x < b := self_mem_nhdsWithin
  have hh : ∀ᶠ x in 𝓝[<] b, room L x := by
    rcases hr with hr|⟨he,hr⟩
    · have hc : ContinuousAt (fun x : ℝ => 4+2*x) b := by fun_prop
      filter_upwards [(hc.continuousWithinAt (s := Iio b)).eventually (lt_mem_nhds hr)]
        with x hx
      exact Or.inl hx
    · have hc := (extra_d hb.le (by linarith [pi_pos])).continuousAt.const_add (2*π)
      have he' : L < 2*π + extra b := by unfold extra tau; linarith
      filter_upwards [(hc.continuousWithinAt (s := Iio b)).eventually (lt_mem_nhds he'),ht]
        with x hx hx'
      change L < 2*π + extra x at hx
      unfold extra tau at hx
      exact Or.inr ⟨hx'.le.trans he,by linarith⟩
  obtain ⟨x,hx,hx',hhx⟩ := (hs.and (ht.and hh)).exists
  exact ⟨2*π+2*x,by linarith,Or.inr ⟨x,hx,le_rfl,hhx⟩⟩

lemma room_limit (hb : 0 < b) (hu : b ≤ π) (hr : room L b) : L < 2*π+4 := by
  rcases hr with hr|⟨he,hr⟩
  · linarith
  · have ht := (tau_mono hb.le (show π/2 < π by linarith [pi_pos]) he).trans_eq tau_half
    unfold tau at ht
    linarith

lemma minimizers (hl : 2*π < L) (hu : L < 4*π) :
    minimizes L g ↔ admissible L g ∧ 2*π+4 ≤ L ∧ |g.j| = 2 ∧ turn g = 4*π := by
  have hp : 0 < L := by linarith [pi_pos]
  constructor
  · rintro ⟨ha,hmin⟩
    obtain ⟨c,hc,he⟩ := twice_circle hp hu
    have ha' := (hmin c hc).trans_eq he
    have hno (b : ℝ) (hb : 0 < b) (ht : turn g = 2*π+2*b) (hr : room L b) : False := by
      obtain ⟨K,hk,hs⟩ := under hb hr
      obtain ⟨f,hf,hf'⟩ := sufficient hp hu hs
      linarith [hmin f hf]
    rcases bounds ha hl ha' with ⟨hj,ht⟩|⟨b,hb,ht,hr⟩
    · refine ⟨ha,le_of_not_gt fun hh => ?_,hj,ht⟩
      exact hno π pi_pos (by linarith) (Or.inl (by linarith))
    · exact (hno b hb ht hr).elim
  · rintro ⟨ha,hh,_,ht⟩
    refine ⟨ha,?_⟩
    intro f hf
    rw [ht]
    by_contra! hn
    rcases bounds hf hl hn.le with ⟨_,he⟩|⟨b,hb,he,hr⟩
    · exact hn.ne he
    · exact (room_limit hb (by linarith) hr).not_ge hh

theorem main_result : ∀ L : ℝ, 2 * π < L → L < 4 * π →
    (∀ K : ℝ, (∃ g : Curve, admissible L g ∧ turn g ≤ K) ↔ feasible L K) ∧
    (∀ g : Curve, minimizes L g ↔ admissible L g ∧ 2 * π + 4 ≤ L ∧
      |g.j| = 2 ∧ turn g = 4 * π) := by
  intro L hl hu
  refine ⟨fun K => ⟨?_,sufficient (by linarith [pi_pos]) hu⟩,fun g => minimizers hl hu⟩
  rintro ⟨g,hg,hg'⟩
  exact necessary hl hg hg'

end
end TurnDisk

theorem OMA.solution : type_of% @OMA.S_mo_361933.main := by
  exact TurnDisk.main_result

