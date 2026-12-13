import OMAStatements.S_mo_277510

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- Each pair of directions spans an ordinary hyperbolic sector, strictly
   smaller than a half-plane. The link is flat, not a spherical simplex. -/
lemma base_convex : Convex ℝ base := by
  intro x hx y hy a b ha hb hab
  have strict (u v r : ℝ) (hu : u < r) (hv : v < r) : a * u + b * v < r := by
    rcases ha.eq_or_lt with h|h
    · rw [← h,zero_add] at hab
      simpa [← h,hab] using hv
    · nlinarith [mul_lt_mul_of_pos_left hu h, mul_le_mul_of_nonneg_left hv.le hb,
        congrArg (fun t : ℝ => t * r) hab]
  constructor
  · intro i
    change 0 < a * x i + b * y i
    linarith [strict (-x i) (-y i) 0 (neg_neg_of_pos (hx.1 i)) (neg_neg_of_pos (hy.1 i))]
  · change ∑ i, (a * x i + b * y i) < 11 / 5
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    exact strict _ _ _ hx.2 hy.2

lemma open_dom : IsOpen domain := by
  refine isOpen_Ioi.prod ?_
  change IsOpen ({x : E | ∀ i, 0 < x i} ∩ {x : E | ∑ i, x i < 11/5})
  rw [Set.ofPred_forall]
  refine IsOpen.inter (isOpen_iInter_of_finite fun i => isOpen_lt continuous_const ?_)
    (isOpen_lt ?_ continuous_const)
  · exact (EuclideanSpace.proj i).continuous
  · exact continuous_finsetSum _ fun i _ => (EuclideanSpace.proj i).continuous

lemma bound_sq {x : E} (hx : x ∈ base) : ‖x‖ ^ 2 < (11/5 : ℝ)^2 := by
  rw [EuclideanSpace.norm_sq_eq]
  simp only [Real.norm_eq_abs,sq_abs]
  refine (Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => (hx.1 i).le)).trans_lt ?_
  exact pow_lt_pow_left₀ hx.2 (Finset.sum_nonneg fun i _ => (hx.1 i).le) (by decide)

lemma angle_lt {x y : E} (hx : x ∈ base) (hy : y ∈ base) : ‖x-y‖ < π := by
  have h : 0 ≤ ⟪x,y⟫ := by
    rw [PiLp.inner_apply]
    exact Finset.sum_nonneg fun i _ => by
      rw [Real.inner_apply]
      exact mul_nonneg (hx.1 i).le (hy.1 i).le
  nlinarith [Real.pi_gt_d2, norm_sub_sq_real x y, bound_sq hx, bound_sq hy]

variable {p q z : P}
lemma rad (hp : p ∈ domain) : 0 < p.1 := hp.1
lemma spos (hp : p ∈ domain) : 0 < sinh p.1 := sinh_pos_iff.mpr (rad hp)

lemma c_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    cosh x ≤ cosh y ↔ x ≤ y := by rw [cosh_le_cosh,abs_of_nonneg hx,abs_of_nonneg hy]

lemma c_lt {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    cosh x < cosh y ↔ x < y := by rw [cosh_lt_cosh,abs_of_nonneg hx,abs_of_nonneg hy]

lemma c_eq {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (h : cosh x = cosh y) : x = y :=
  cosh_strictMonoOn.injOn hx hy h

lemma pre (hp : p ∈ domain) (hq : q ∈ domain) :
    1 ≤ cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos ‖p.2 - q.2‖ := by
  refine (one_le_cosh (p.1-q.1)).trans ?_
  rw [cosh_sub]
  exact sub_le_sub_left (mul_le_of_le_one_right
    (mul_pos (spos hp) (spos hq)).le (cos_le_one _)) _

lemma dn (hp : p ∈ domain) (hq : q ∈ domain) : 0 ≤ d p q :=
  arcosh_nonneg (pre hp hq)

lemma law (hp : p ∈ domain) (hq : q ∈ domain) :
    cosh (d p q) = cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos ‖p.2 - q.2‖ :=
  cosh_arcosh (pre hp hq)

lemma ds (p q : P) : d p q = d q p := by
  unfold d
  rw [norm_sub_rev p.2, mul_comm (cosh p.1), mul_comm (sinh p.1)]

lemma diag (p : P) : d p p = 0 := by
  unfold d
  rw [sub_self,norm_zero,cos_zero,mul_one,← cosh_sub,sub_self,cosh_zero,arcosh_zero]

lemma radial (hp : p ∈ domain) (hq : q ∈ domain) : |p.1 - q.1| ≤ d p q := by
  rw [← c_le (abs_nonneg _) (dn hp hq),cosh_abs,cosh_sub,law hp hq]
  exact sub_le_sub_left (mul_le_of_le_one_right
    (mul_pos (spos hp) (spos hq)).le (cos_le_one _)) _

lemma dz (hp : p ∈ domain) (hq : q ∈ domain) : d p q = 0 ↔ p = q := by
  refine ⟨fun h => Prod.ext ?_ ?_, fun h => h ▸ diag q⟩
  · exact sub_eq_zero.mp (abs_nonpos_iff.mp (h ▸ radial hp hq))
  · by_contra e
    have hc := cos_lt_cos_of_nonneg_of_le_pi le_rfl (angle_lt hp.2 hq.2).le
      (norm_sub_pos_iff.mpr e)
    rw [cos_zero] at hc
    have h₁ := law hp hq
    rw [h,cosh_zero] at h₁
    have h₂ := one_le_cosh (p.1-q.1)
    rw [cosh_sub] at h₂
    linarith [mul_lt_mul_of_pos_left hc (mul_pos (spos hp) (spos hq))]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- Add two ordinary planar vectors in a sector. The resultant makes angles
   u, v with the two sides. Its length is the sharp bound even if the test
   direction belongs to the entire higher-dimensional link. -/
def projSum (l m u v : ℝ) := l * cos u + m * cos v

lemma split_angles {l m a : ℝ} (hl : 0 < l) (hm : 0 < m) (ha : 0 ≤ a) (hap : a < π) :
    ∃ u v : ℝ, 0 ≤ u ∧ 0 ≤ v ∧ u + v = a ∧ l * sin u = m * sin v ∧
      0 < projSum l m u v := by
  rcases ha.eq_or_lt with h|h
  · refine ⟨0,0,le_rfl,le_rfl,by linarith,by simp,?_⟩
    simpa [projSum] using add_pos hl hm
  have hs := sin_pos_of_pos_of_lt_pi h hap
  let f (x : ℝ) := l * sin x - m * sin (a-x)
  have ht : (0 : ℝ) ∈ Icc (f 0) (f a) := by
    simp only [f,mem_Icc,sub_zero,sub_self,sin_zero,mul_zero]
    exact ⟨by linarith [mul_pos hm hs],(mul_pos hl hs).le⟩
  obtain ⟨u,hu,hu'⟩ := intermediate_value_Icc ha (show ContinuousOn f _ by unfold f; fun_prop) ht
  let v := a-u
  have huv : u + v = a := by dsimp [v]; ring
  have e : l * sin u = m * sin v := sub_eq_zero.mp hu'
  have hu0 : 0 < u := hu.1.lt_of_ne (by
    intro hz
    have hv : v = a := by linarith
    rw [← hz,hv,sin_zero, mul_zero] at e
    exact (mul_pos hm hs).ne e)
  refine ⟨u,v,hu.1,sub_nonneg.mpr hu.2,huv,e,?_⟩
  have he : projSum l m u v * sin u = m * sin a := by
    rw [← huv,sin_add,projSum]
    linear_combination cos u * e
  exact pos_of_mul_pos_left (he.symm ▸ mul_pos hm hs : 0 < projSum l m u v * sin u)
    (sin_pos_of_pos_of_lt_pi hu0 (hu.2.trans_lt hap)).le

lemma proj_first {l m u v : ℝ} (e : l * sin u = m * sin v) :
    projSum l m u v * cos u = l + m * cos (u+v) := by
  rw [projSum,cos_add]
  linear_combination l * Real.sin_sq_add_cos_sq u - sin u * e

lemma proj_second {l m u v : ℝ} (e : l * sin u = m * sin v) :
    projSum l m u v * cos v = m + l * cos (u+v) := by
  simpa only [projSum, add_comm (m * cos v),add_comm v u] using proj_first e.symm

lemma length_sq {l m u v : ℝ} (e : l * sin u = m * sin v) :
    projSum l m u v ^ 2 = l^2 + m^2 + 2*l*m*cos (u+v) := by
  have a := proj_first e
  have b := proj_second e
  unfold projSum at *
  linear_combination l * a + m * b

lemma proj_rot {l m u v : ℝ} (e : l * sin u = m * sin v) (x : ℝ) :
    projSum l m x (u + v - x) = projSum l m u v * cos (u - x) := by
  have aux (t : ℝ) : projSum l m (u-t) (v+t) = projSum l m u v * cos t := by
    simp only [projSum,cos_sub,cos_add]
    linear_combination sin t * e
  have h := aux (u-x)
  rwa [show u - (u - x) = x by ring, show v + (u-x) = u+v-x by ring] at h

lemma proj_opt {l m u v b c : ℝ} (hl : 0 < l) (hm : 0 < m)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hp : u+v < π) (e : l * sin u = m * sin v)
    (hs : 0 < projSum l m u v) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (hbp : b < π) (hcp : c < π) (ht : u+v ≤ b+c) :
    projSum l m b c ≤ projSum l m u v ∧
    (projSum l m u v ≤ projSum l m b c → b = u ∧ c = v) := by
  let x := min b (u+v)
  let y := u+v-x
  have hx : 0 ≤ x := le_min hb (add_nonneg hu hv)
  have hy : 0 ≤ y := sub_nonneg.mpr (min_le_right _ _)
  have xb : x ≤ b := min_le_left _ _
  have yc : y ≤ c := sub_le_iff_le_add.mpr (by
    rw [show x = min b (u+v) from rfl,add_min]
    exact le_min (by linarith) (by linarith))
  have lx := mul_le_mul_of_nonneg_left (cos_le_cos_of_nonneg_of_le_pi hx hbp.le xb) hl.le
  have my := mul_le_mul_of_nonneg_left (cos_le_cos_of_nonneg_of_le_pi hy hcp.le yc) hm.le
  have h₁ : projSum l m b c ≤ projSum l m x y := add_le_add lx my
  have h₂ : projSum l m x y ≤ projSum l m u v := by
    rw [show y = u+v-x from rfl,proj_rot e]
    exact mul_le_of_le_one_right hs.le (cos_le_one _)
  refine ⟨h₁.trans h₂,fun he => ?_⟩
  have hxu : u = x := by
    by_contra h
    have ha : |u-x| ≤ π := abs_le.mpr ⟨by linarith, by linarith⟩
    have hlt := cos_lt_cos_of_nonneg_of_le_pi le_rfl ha (abs_pos.mpr (sub_ne_zero.mpr h))
    rw [cos_zero,cos_abs] at hlt
    have h' := he.trans h₁
    rw [show y = u+v-x from rfl,proj_rot e] at h'
    exact (mul_lt_of_lt_one_right hs hlt).not_ge h'
  have bx := xb.eq_of_not_lt (by
    intro h
    exact (add_lt_add_of_lt_of_le
      (mul_lt_mul_of_pos_left (cos_lt_cos_of_nonneg_of_le_pi hx hbp.le h) hl) my).not_ge
      (h₂.trans he))
  have cy := yc.eq_of_not_lt (by
    intro h
    exact (add_lt_add_of_le_of_lt lx
      (mul_lt_mul_of_pos_left (cos_lt_cos_of_nonneg_of_le_pi hy hcp.le h) hm)).not_ge
      (h₂.trans he))
  exact ⟨bx.symm.trans hxu.symm,by dsimp [y] at cy; linarith⟩

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

lemma comb_id (a b : ℝ) :
    sinh (a+b)^2 = sinh a ^ 2 + sinh b ^ 2 + 2 * sinh a * sinh b * cosh (a+b) := by
  rw [sinh_add,cosh_add]
  linear_combination sinh a ^ 2 * cosh_sq b + sinh b ^ 2 * cosh_sq a

lemma side_id (a b : ℝ) : sinh (a+b) * cosh a = sinh b + sinh a * cosh (a+b) := by
  rw [sinh_add,cosh_add]
  linear_combination sinh b * cosh_sq a

lemma norm_id {a b x y s u v : ℝ}
    (he : cosh (a+b) = cosh x * cosh y - sinh x * sinh y * cos (u+v))
    (hs : s^2 = (sinh b * sinh x)^2 + (sinh a * sinh y)^2 +
      2 * (sinh b * sinh x) * (sinh a * sinh y) * cos (u+v)) :
    (sinh b * cosh x + sinh a * cosh y)^2 = sinh (a+b)^2 + s^2 := by
  rw [comb_id,he,hs]
  linear_combination sinh b ^ 2 * cosh_sq x + sinh a ^ 2 * cosh_sq y

lemma solve_height {L S T : ℝ} (hl : 0 < L) (hs : 0 < S) (ht : 0 < T)
    (he : T^2 = L^2 + S^2) :
    ∃ r : ℝ, 0 < r ∧ L * cosh r = T ∧ L * sinh r = S := by
  have ho : 1 < T/L := (one_lt_div hl).mpr (by nlinarith)
  let r := arcosh (T/L)
  have hr : 0 < r := arcosh_pos ho
  have ec : L * cosh r = T := by
    rw [show cosh r = _ from cosh_arcosh ho.le,mul_div_cancel₀ _ hl.ne']
  refine ⟨r,hr,ec,?_⟩
  have eq : (L * sinh r)^2 = S^2 := by
    rw [mul_pow,sinh_sq,mul_sub,← mul_pow,ec]
    linarith
  exact (sq_eq_sq₀ (mul_pos hl (sinh_pos_iff.mpr hr)).le hs.le).mp eq

lemma interp_side {a b x y u v r : ℝ} (hh : 0 < sinh (a+b))
    (he : cosh (a+b) = cosh x * cosh y - sinh x * sinh y * cos (u+v))
    (ec : sinh (a+b) * cosh r = sinh b * cosh x + sinh a * cosh y)
    (es : sinh (a+b) * sinh r * cos u = sinh b * sinh x + sinh a * sinh y * cos (u+v)) :
    cosh x * cosh r - sinh x * sinh r * cos u = cosh a := by
  apply mul_left_cancel₀ hh.ne'
  rw [side_id]
  linear_combination cosh x * ec - sinh x * es - sinh a * he + sinh b * cosh_sq x

lemma interp {a b x y u v : ℝ} (ha : 0 < a) (hb : 0 < b)
    (he : cosh (a+b) = cosh x * cosh y - sinh x * sinh y * cos (u+v))
    (e : sinh b * sinh x * sin u = sinh a * sinh y * sin v)
    (hs : 0 < projSum (sinh b * sinh x) (sinh a * sinh y) u v) :
    ∃ r : ℝ, 0 < r ∧
      sinh (a+b) * cosh r = sinh b * cosh x + sinh a * cosh y ∧
      sinh (a+b) * sinh r = projSum (sinh b * sinh x) (sinh a * sinh y) u v ∧
      cosh x * cosh r - sinh x * sinh r * cos u = cosh a ∧
      cosh y * cosh r - sinh y * sinh r * cos v = cosh b := by
  have hh := sinh_pos_iff.mpr (add_pos ha hb)
  obtain ⟨r,hr,hc,hd⟩ := solve_height hh hs
    (add_pos (mul_pos (sinh_pos_iff.mpr hb) (cosh_pos x))
      (mul_pos (sinh_pos_iff.mpr ha) (cosh_pos y))) (norm_id he (length_sq e))
  refine ⟨r,hr,hc,hd,interp_side hh he hc ?_,?_⟩
  · rw [hd,proj_first e]
  · apply interp_side (y := x) (v := u) (sinh_pos_iff.mpr (add_pos hb ha))
    · rw [add_comm b a,add_comm v u,mul_comm (cosh y),mul_comm (sinh y),he]
    · rw [add_comm b a,hc,add_comm (sinh b * cosh x)]
    · rw [add_comm b a,hd,proj_second e,add_comm v u]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

lemma dirpoint {x y : E} (hx : x ∈ base) (hy : y ∈ base)
    {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (he : u+v = ‖x-y‖) :
    ∃ z ∈ base, ‖x-z‖ = u ∧ ‖y-z‖ = v ∧
      ∀ w : E, ‖x-w‖ = u → ‖y-w‖ = v → w = z := by
  rcases (add_nonneg hu hv).eq_or_lt with h|h
  · have hz := sub_eq_zero.mp (norm_eq_zero.mp (he.symm.trans h.symm))
    refine ⟨x,hx,by simp; linarith,by rw [hz,sub_self,norm_zero]; linarith,?_⟩
    intro w hw _
    exact (sub_eq_zero.mp (norm_eq_zero.mp (hw.trans (by linarith)))).symm
  let a := v/(u+v)
  let b := u/(u+v)
  have ha : 0 ≤ a := div_nonneg hv h.le
  have hb : 0 ≤ b := div_nonneg hu h.le
  have hab : a+b=1 := by rw [show a+b = (v+u)/(u+v) from (add_div _ _ _).symm,add_comm v,div_self h.ne']
  let z := a • x + b • y
  have hxz : x - z = b • (x-y) := by
    dsimp [z]
    rw [show a = 1-b by linarith,sub_smul,one_smul,smul_sub]
    abel
  have hyz : y - z = a • (y-x) := by
    dsimp [z]
    rw [show b = 1-a by linarith,sub_smul,one_smul,smul_sub]
    abel
  refine ⟨z,base_convex hx hy ha hb hab,?_,?_,?_⟩
  · rw [hxz,norm_smul_of_nonneg hb,← he]
    exact div_mul_cancel₀ u h.ne'
  · rw [hyz,norm_smul_of_nonneg ha,norm_sub_rev y,← he]
    exact div_mul_cancel₀ v h.ne'
  · intro w e₁ e₂
    have hh : SameRay ℝ (x-w) (w-y) := sameRay_iff_norm_add.mpr (by
      rw [sub_add_sub_cancel,norm_sub_rev w y,e₁,e₂,he])
    have e := hh.norm_smul_eq
    rw [norm_sub_rev w y,e₁,e₂] at e
    apply smul_right_injective E h.ne'
    have ha' : (u+v) * a = v := mul_div_cancel₀ v h.ne'
    have hb' : (u+v) * b = u := mul_div_cancel₀ u h.ne'
    dsimp only [z]
    rw [smul_add,smul_smul,smul_smul,ha',hb']
    rw [smul_sub,smul_sub] at e
    rw [add_smul]
    exact sub_eq_zero.mp (by
      rw [show u • w + v • w - (v • x + u • y) =
        (u • w - u • y) - (v • x - v • w) by abel, e,sub_self])

/- Given a split a+b of the distance, construct an intermediate point.
   It is the only point in the intersection of the two closed balls.
   The non-strict inequalities in this assertion also give the triangle
   inequality, without presupposing any facts about cone metrics. -/
variable {p q z : P} {a b : ℝ}

lemma weights (a b : ℝ) :
    sinh b * cosh a + sinh a * cosh b = sinh (a+b) := by
  rw [sinh_add]
  ring

lemma weighted_lower {r : ℝ} (hp : p ∈ domain) (hq : q ∈ domain)
    (hz : z ∈ domain) (ha : 0 < a) (hb : 0 < b)
    (hc : sinh (a+b) * cosh r = sinh b * cosh p.1 + sinh a * cosh q.1)
    (hs : projSum (sinh b * sinh p.1) (sinh a * sinh q.1)
      ‖p.2-z.2‖ ‖q.2-z.2‖ ≤ sinh (a+b) * sinh r)
    (ha' : d p z ≤ a) (hb' : d q z ≤ b) :
    z.1 = r ∧ sinh (a+b) * sinh r ≤
      projSum (sinh b * sinh p.1) (sinh a * sinh q.1) ‖p.2-z.2‖ ‖q.2-z.2‖ := by
  have hs₁ := sinh_pos_iff.mpr ha
  have hs₂ := sinh_pos_iff.mpr hb
  have hs₃ := sinh_pos_iff.mpr (add_pos ha hb)
  have h := add_le_add
    (mul_le_mul_of_nonneg_left ((c_le (dn hp hz) ha.le).mpr ha') hs₂.le)
    (mul_le_mul_of_nonneg_left ((c_le (dn hq hz) hb.le).mpr hb') hs₁.le)
  rw [law hp hz,law hq hz,weights] at h
  have e : sinh (a+b) * (cosh (z.1-r)-1) +
      sinh z.1 * (sinh (a+b)*sinh r - projSum (sinh b * sinh p.1)
        (sinh a * sinh q.1) ‖p.2-z.2‖ ‖q.2-z.2‖) ≤ 0 := by
    rw [cosh_sub,projSum]
    linear_combination h + cosh z.1 * hc
  have hr := mul_nonneg hs₃.le (sub_nonneg.mpr (one_le_cosh (z.1-r)))
  have ht := mul_nonneg (spos hz).le (sub_nonneg.mpr hs)
  constructor
  · by_contra hn
    have hpos := mul_pos hs₃ (sub_pos.mpr (one_lt_cosh.mpr (sub_ne_zero.mpr hn)))
    linarith only [hpos,ht,e]
  · by_contra! hn
    have hpos := mul_pos (spos hz) (sub_pos.mpr hn)
    linarith only [hpos,hr,e]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

variable {p q z : P} {a b : ℝ}

def Gate (p q : P) (a b : ℝ) : Prop :=
  ∃ w ∈ domain, d p w = a ∧ d q w = b ∧
    ∀ z ∈ domain, d p z ≤ a → d q z ≤ b → z = w

lemma gate_pos (hp : p ∈ domain) (hq : q ∈ domain)
    (ha : 0 < a) (hb : 0 < b) (hab : a+b = d p q) : Gate p q a b := by
  have hl := mul_pos (sinh_pos_iff.mpr hb) (spos hp)
  have hm := mul_pos (sinh_pos_iff.mpr ha) (spos hq)
  obtain ⟨u,v,hu,hv,huv,e,hs⟩ := split_angles hl hm (norm_nonneg _) (angle_lt hp.2 hq.2)
  have h : cosh (a+b) = cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos (u+v) := by
    rw [hab,law hp hq,huv]
  obtain ⟨r,hr,hc,hd,h₁,h₂⟩ := interp ha hb h e hs
  obtain ⟨y,hy,hy₁,hy₂,he⟩ := dirpoint hp.2 hq.2 hu hv huv
  have hw : (r,y) ∈ domain := ⟨hr,hy⟩
  refine ⟨_,hw,c_eq (dn hp hw) ha.le ?_,c_eq (dn hq hw) hb.le ?_,?_⟩
  · rw [law hp hw]
    simpa only [hy₁] using h₁
  · rw [law hq hw]
    simpa only [hy₂] using h₂
  · intro z hz hz₁ hz₂
    have ht : u+v ≤ ‖p.2-z.2‖+‖q.2-z.2‖ := by
      rw [huv,norm_sub_rev q.2 z.2]
      simpa only [dist_eq_norm] using dist_triangle p.2 z.2 q.2
    have ho := proj_opt hl hm hu hv (huv ▸ angle_lt hp.2 hq.2) e hs (norm_nonneg _)
      (norm_nonneg _) (angle_lt hp.2 hz.2) (angle_lt hq.2 hz.2) ht
    obtain ⟨h₃,h₄⟩ := weighted_lower hp hq hz ha hb hc (ho.1.trans_eq hd.symm) hz₁ hz₂
    obtain ⟨h₅,h₆⟩ := ho.2 (hd.symm.trans_le h₄)
    exact Prod.ext h₃ (he _ h₅ h₆)

lemma gate (hp : p ∈ domain) (hq : q ∈ domain)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b = d p q) : Gate p q a b := by
  rcases ha.eq_or_lt with ha|ha
  · rw [← ha,zero_add,← ds] at hab
    refine ⟨p,hp,(diag p).trans ha,hab.symm,fun z hz hz₁ _ => ?_⟩
    exact ((dz hp hz).mp (le_antisymm (hz₁.trans_eq ha.symm) (dn hp hz))).symm
  rcases hb.eq_or_lt with hb|hb
  · rw [← hb,add_zero] at hab
    refine ⟨q,hq,hab.symm,(diag q).trans hb,fun z hz _ hz₂ => ?_⟩
    exact ((dz hq hz).mp (le_antisymm (hz₂.trans_eq hb.symm) (dn hq hz))).symm
  exact gate_pos hp hq ha hb hab

lemma tri (hp : p ∈ domain) (hq : q ∈ domain) (hz : z ∈ domain) :
    d p q ≤ d p z + d z q := by
  rw [ds z q]
  by_contra! h
  obtain ⟨w,hw,_,hw₂,he⟩ := gate hp hq (dn hp hz)
    (show 0 ≤ d p q - d p z by linarith [dn hq hz]) (by ring)
  rw [he z hz le_rfl (by linarith)] at h
  linarith

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

variable {p q : P}

/- The intersections of pairs of closed balls are singletons. Repeating
   this on a subinterval makes their dependence on arclength isometric. -/
lemma geodesic : UniquelyGeodesic := by
  intro p hp q hq
  have hD := dn hp hq
  have h : ∀ t : ℝ, ∃ w : P, t ∈ Icc (0 : ℝ) 1 →
      w ∈ domain ∧ d p w = t*d p q ∧ d q w = (1-t)*d p q ∧
        ∀ z ∈ domain, d p z ≤ t*d p q → d q z ≤ (1-t)*d p q → z=w := by
    intro t
    by_cases ht : t ∈ Icc (0 : ℝ) 1
    · obtain ⟨w,hw⟩ := gate hp hq (mul_nonneg ht.1 hD)
        (mul_nonneg (sub_nonneg.mpr ht.2) hD) (by ring)
      exact ⟨w,fun _ => hw⟩
    · exact ⟨p,fun ht' => (ht ht').elim⟩
  choose γ H using h
  have hle : ∀ s ∈ Icc (0 : ℝ) 1, ∀ t ∈ Icc (0 : ℝ) 1, s ≤ t →
      d (γ s) (γ t) = (t-s) * d p q := by
    intro s hs t ht hst
    obtain ⟨ht₀,ht₁,ht₂,_⟩ := H t ht
    obtain ⟨w,hw,hw₁,hw₂,hw₃⟩ := gate hp ht₀ (mul_nonneg hs.1 hD)
      (mul_nonneg (sub_nonneg.mpr hst) hD) (by rw [ht₁]; ring)
    have eq := (H s hs).2.2.2 w hw hw₁.le (by
      apply (tri hq hw ht₀).trans
      rw [ht₂,hw₂]
      exact le_of_eq (by ring))
    rwa [← eq,ds]
  have h₀ := H 0 (by simp)
  have h₁ := H 1 (by simp)
  refine ⟨γ,((dz hp h₀.1).mp (by simpa using h₀.2.1)).symm,
    ((dz hq h₁.1).mp (by simpa using h₁.2.2.1)).symm,
    fun t ht => (H t ht).1,?_,?_⟩
  · intro s hs t ht
    rcases le_total s t with hst|hts
    · rw [abs_sub_comm,abs_of_nonneg (sub_nonneg.mpr hst),hle s hs t ht hst]
    · rw [abs_of_nonneg (sub_nonneg.mpr hts),ds (γ s),hle t ht s hs hts]
  · intro t ht z hz h₁' h₂'
    rw [ds] at h₂'
    exact (H t ht).2.2.2 z hz h₁'.le h₂'.le

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- Two half-angle identities identify the local metric *including* at
   vanishing increments. Divided differences are extended by derivatives. -/
def H (x : ℝ) := dslope sinh 0 (x/2) ^ 2
def J (x : ℝ) := dslope sin 0 (x/2) ^ 2

lemma hmul (x : ℝ) : x^2 * H x = 2 * (cosh x - 1) := by
  have he : x/2 * dslope sinh 0 (x/2) = sinh (x/2) := by
    simpa using sub_smul_dslope sinh 0 (x/2)
  have hc := Real.cosh_two_mul (x/2)
  rw [mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0),cosh_sq] at hc
  unfold H
  linear_combination 4 * congrArg (fun v : ℝ => v ^ 2) he - 2 * hc

lemma jmul (x : ℝ) : x^2 * J x = 2 * (1 - cos x) := by
  have he : x/2 * dslope sin 0 (x/2) = sin (x/2) := by
    simpa using sub_smul_dslope sin 0 (x/2)
  have hc := sin_sq_eq_half_sub (x/2)
  rw [mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0)] at hc
  unfold J
  linear_combination 4 * congrArg (fun v : ℝ => v^2) he + 4 * hc

@[simp] lemma H0 : H 0 = 1 := by simp [H, (Real.hasDerivAt_sinh 0).deriv]
@[simp] lemma J0 : J 0 = 1 := by simp [J, (Real.hasDerivAt_sin 0).deriv]

lemma hp0 {x : ℝ} (hx : 0 ≤ x) : 0 < H x := by
  rcases hx.eq_or_lt with h|h
  · simp [← h]
  apply pos_of_mul_pos_right _ (sq_nonneg x)
  rw [hmul]
  exact mul_pos (by norm_num) (sub_pos.mpr (one_lt_cosh.mpr h.ne'))

lemma hcont : ContinuousAt H 0 := by
  have h : ContinuousAt (dslope sinh 0) ((fun x : ℝ => x/2) 0) := by
    simp only [zero_div, continuousAt_dslope_same]
    exact (Real.hasDerivAt_sinh 0).differentiableAt
  exact (ContinuousAt.comp (f := fun x : ℝ => x/2) (x := (0:ℝ)) h (show ContinuousAt (fun x : ℝ => x/2) 0 by fun_prop)).pow 2

lemma jcont : ContinuousAt J 0 := by
  have h : ContinuousAt (dslope sin 0) ((fun x : ℝ => x/2) 0) := by
    simp only [zero_div, continuousAt_dslope_same]
    exact (Real.hasDerivAt_sin 0).differentiableAt
  exact (ContinuousAt.comp (f := fun x : ℝ => x/2) (x := (0:ℝ)) h (show ContinuousAt (fun x : ℝ => x/2) 0 by fun_prop)).pow 2

variable {p q : P}

lemma dcont (hp : p ∈ domain) : ContinuousAt (d p) p := by
  let f (q : P) := cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos ‖p.2 - q.2‖
  have hf : Continuous f := by unfold f; fun_prop
  exact (continuousOn_arcosh.comp hf.continuousOn
    (show MapsTo f domain (Ici 1) from fun _ => pre hp)).continuousAt (open_dom.mem_nhds hp)

lemma expansion (hp : p ∈ domain) :
    ∃ A B : P → ℝ, ContinuousAt A p ∧ ContinuousAt B p ∧
    A p = 1 ∧ B p = sinh p.1 ^ 2 ∧ ∀ q ∈ domain,
    d p q ^ 2 = A q * (q.1 - p.1) ^ 2 + B q * ‖q.2 - p.2‖ ^ 2 := by
  let A (q : P) := H (q.1-p.1) / H (d p q)
  let B (q : P) := sinh p.1 * sinh q.1 * J ‖q.2-p.2‖ / H (d p q)
  have he : ContinuousAt (fun q => H (d p q)) p :=
    ContinuousAt.comp (x := p) (g := H) (f := d p) (by rw [diag]; exact hcont) (dcont hp)
  have hn : H (d p p) ≠ 0 := by simp [diag]
  have hc : ContinuousAt (fun q : P => H (q.1-p.1)) p :=
    ContinuousAt.comp (x := p) (g := H) (f := fun q : P => q.1-p.1) (by simp only [sub_self]; exact hcont) (by fun_prop)
  have hj : ContinuousAt (fun q : P => J ‖q.2-p.2‖) p :=
    ContinuousAt.comp (x := p) (g := J) (f := fun q : P => ‖q.2-p.2‖)
      (by simp only [sub_self,norm_zero]; exact jcont) (by fun_prop)
  refine ⟨A,B,hc.div he hn,((show ContinuousAt (fun q : P => sinh p.1 * sinh q.1) p
    by fun_prop).mul hj).div he hn,by simp [A,diag],by simp [B,diag,sq],?_⟩
  intro q hq
  have ht := (hp0 (dn hp hq)).ne'
  have h := hmul (d p q)
  rw [law hp hq,norm_sub_rev p.2] at h
  have h₁ := hmul (q.1-p.1)
  rw [cosh_sub] at h₁
  dsimp only [A,B]
  field_simp
  linear_combination h - h₁ - sinh p.1 * sinh q.1 * jmul ‖q.2-p.2‖

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

variable {p : P}
lemma chart_bound (hp : p ∈ domain) (ε : ℝ) (he : 0 < ε) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ q ∈ domain, d p q < δ → dist p q < ε := by
  let e := min ε (π/2)
  have he₀ : 0 < e := lt_min he (half_pos pi_pos)
  have he₁ : e ≤ ε := min_le_left _ _
  have h : cos e < 1 := by
    have h' := cos_lt_cos_of_nonneg_of_le_pi le_rfl
      ((min_le_right ε (π/2)).trans (half_le_self pi_pos.le)) he₀
    rwa [cos_zero] at h'
  let c := sinh p.1 * sinh (p.1/2)
  have hc : 0 < c := mul_pos (spos hp) (sinh_pos_iff.mpr (half_pos (rad hp)))
  have hk : 1 < 1 + c * (1 - cos e) := lt_add_of_pos_right _ (mul_pos hc (sub_pos.mpr h))
  refine ⟨min (min ε (p.1/2)) (arcosh (1+c*(1-cos e))),
    lt_min (lt_min he (half_pos (rad hp))) (arcosh_pos hk),?_⟩
  intro q hq hq'
  obtain ⟨⟨hδ,hδ'⟩,ht⟩ := (show (d p q < ε ∧ d p q < p.1/2) ∧
    d p q < arcosh (1+c*(1-cos e)) by simpa only [lt_min_iff] using hq')
  rw [Prod.dist_eq,max_lt_iff,Real.dist_eq,dist_eq_norm]
  refine ⟨(radial hp hq).trans_lt hδ,?_⟩
  have hq₁ : p.1/2 < q.1 := by linarith [abs_lt.mp ((radial hp hq).trans_lt hδ') |>.2]
  have hs : c ≤ sinh p.1 * sinh q.1 :=
    mul_le_mul_of_nonneg_left (sinh_le_sinh.mpr hq₁.le) (spos hp).le
  have hq₂ := (c_lt (dn hp hq) (arcosh_pos hk).le).mpr ht
  rw [law hp hq,cosh_arcosh hk.le] at hq₂
  have hq₃ := one_le_cosh (p.1-q.1)
  rw [cosh_sub] at hq₃
  by_contra! hn
  have hh := cos_le_cos_of_nonneg_of_le_pi he₀.le (angle_lt hp.2 hq.2).le (he₁.trans hn)
  linarith only [hq₂,hq₃,mul_le_mul hs (sub_le_sub_left hh 1) (sub_nonneg.mpr h.le)
    (hc.le.trans hs)]

lemma distance_ok : RiemannianDistance :=
  ⟨fun _ hp _ hq => ⟨dn hp hq,dz hp hq,ds _ _⟩,fun _ hp _ hq _ => tri hp hq,
    fun _ => expansion,fun _ => chart_bound⟩

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- Curvature in the global coordinates. All vectors in the directional
   derivatives are constant fields. -/
variable {p : P}

lemma positive (hp : p ∈ domain) (u : P) (hu : u ≠ 0) : 0 < g p u u := by
  rw [g,real_inner_self_eq_norm_sq,← sq]
  by_cases e : u.1 = 0
  · have he : u.2 ≠ 0 := fun he => hu (Prod.ext e he)
    exact add_pos_of_nonneg_of_pos (sq_nonneg _)
      (mul_pos (sq_pos_of_pos (spos hp)) (sq_pos_of_pos (norm_pos_iff.mpr he)))
  · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero e) (mul_nonneg (sq_nonneg _) (sq_nonneg _))

lemma torsion (p u v : P) : Γ p u v = Γ p v u := by
  simp only [Γ,real_inner_comm u.2 v.2,add_comm (v.1 • u.2)]

lemma dr (p u : P) : HasDerivAt (fun t : ℝ => p.1 + t*u.1) u.1 0 := by
  simpa using (((hasDerivAt_id' (0:ℝ)).mul_const u.1).const_add p.1)

lemma compat (hp : p ∈ domain) (u v w : P) :
    HasDerivAt (fun t : ℝ => g (p + t • u) v w) (g p (Γ p u v) w + g p v (Γ p u w)) 0 := by
  have h := ((((dr p u).sinh.pow 2).mul_const ⟪v.2,w.2⟫).const_add (v.1*w.1))
  apply h.congr_deriv
  have hne := (spos hp).ne'
  simp only [g,Γ,zero_mul,add_zero,inner_add_left,inner_add_right,
    real_inner_smul_left,real_inner_smul_right,real_inner_comm u.2 v.2]
  push_cast
  field_simp
  ring

lemma dChrist (hp : p ∈ domain) (u v w : P) :
    deriv (fun t : ℝ => Γ (p+t • u) v w) 0 =
    (-(cosh p.1 ^ 2 + sinh p.1 ^ 2) * u.1 * ⟪v.2,w.2⟫,
      (-u.1 / sinh p.1 ^ 2) • (v.1 • w.2 + w.1 • v.2)) := by
  have hne := (spos hp).ne'
  have h := dr p u
  have h₁ := ((h.sinh.mul h.cosh).neg).mul_const ⟪v.2,w.2⟫
  have h₂ := (h.cosh.div h.sinh (by simpa using hne)).smul_const (v.1 • w.2 + w.1 • v.2)
  apply HasDerivAt.deriv
  apply (h₁.prodMk h₂).congr_deriv
  simp only [Prod.mk.injEq,zero_mul,add_zero]
  constructor
  · ring
  · congr 2
    linear_combination -u.1 * (cosh_sq_sub_sinh_sq p.1)

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

variable {p : P}

/- Radial planes have curvature -1. For general planes the extra term is
   minus a nonnegative multiple of a Gram determinant. -/
set_option maxHeartbeats 900000 in
lemma numerator (hp : p ∈ domain) (u v : P) :
    g p (curvature p u v v) u =
      g p u v ^ 2 - g p u u * g p v v -
        sinh p.1 ^ 2 * (⟪u.2,u.2⟫ * ⟪v.2,v.2⟫ - ⟪u.2,v.2⟫ ^ 2) := by
  have hne := (spos hp).ne'
  rw [curvature,dChrist hp,dChrist hp]
  simp only [g,Γ,Prod.fst_add,Prod.snd_add,Prod.fst_sub,Prod.snd_sub,
    inner_add_left,inner_sub_left,inner_add_right,
    real_inner_smul_left,real_inner_smul_right,real_inner_comm u.2 v.2]
  field_simp
  ring_nf
  simp only [Real.cosh_sq]
  ring

lemma negative : NegativelyCurved := by
  refine ⟨fun u v => ?_,fun _ hp => positive hp,fun p _ => torsion p,
    fun _ hp => compat hp,?_⟩
  · unfold g
    fun_prop
  intro p hp u v h
  have h₀ : 0 ≤ ⟪u.2,u.2⟫ * ⟪v.2,v.2⟫ - ⟪u.2,v.2⟫^2 := by
    rw [real_inner_self_eq_norm_sq,real_inner_self_eq_norm_sq,← mul_pow,← sq_abs ⟪u.2,v.2⟫]
    exact sub_nonneg.mpr (pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm _ _) 2)
  rw [numerator hp]
  exact sub_neg_of_lt (lt_of_lt_of_le (sub_neg.mpr h) (mul_nonneg (sq_nonneg _) h₀))

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- Five directions near different vertices. For every x in the link, the
   sum of their cosines seen from x is at most -3/10. -/
def ray (i : Fin 5) : E :=
  WithLp.toLp 2 (fun j => (1/100 : ℝ) + if i=j then 2*π/3 else 0)

def atoms (i : Fin 5) : P := (1,ray i)

lemma ray_in (i : Fin 5) : ray i ∈ base := by
  constructor
  · intro j
    change 0 < (1/100 : ℝ) + if i=j then 2*π/3 else 0
    split <;> positivity
  · change ∑ j : Fin 5, ((1/100 : ℝ) + if i=j then 2*π/3 else 0) < 11/5
    rw [Finset.sum_add_distrib]
    simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
      Nat.cast_ofNat,Finset.sum_ite_eq,Finset.mem_univ,if_true]
    linarith [Real.pi_lt_d2]

lemma atoms_in (i : Fin 5) : atoms i ∈ domain := ⟨show (0:ℝ) < 1 by norm_num,ray_in i⟩

lemma tilt {x : E} (hx : x ∈ base) (i : Fin 5) : cos ‖x-ray i‖ ≤ x i - 1/2 := by
  have ce : cos (2*π/3) = -(1/2) := by
    rw [show 2*π/3 = π-π/3 by ring,cos_pi_sub,cos_pi_div_three]
  rcases le_total (2*π/3) ‖x-ray i‖ with h|h
  · linarith [cos_le_cos_of_nonneg_of_le_pi (by positivity)
      (angle_lt hx (ray_in i)).le h,hx.1 i]
  · have hv := PiLp.norm_apply_le (x-ray i) i
    have hr : ray i i = 1/100 + 2*π/3 := by simp [ray]
    rw [PiLp.sub_apply,Real.norm_eq_abs,hr] at hv
    have hc := (le_abs_self _).trans (abs_cos_sub_cos_le ‖x-ray i‖ (2*π/3))
    rw [abs_of_nonpos (sub_nonpos.mpr h),ce] at hc
    linarith [(abs_le.mp hv).1]

lemma combo {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a+b=1) (x y : ℝ) :
    cosh (a*x + b*y) ≤ a*cosh x + b*cosh y := by
  have he (u v : ℝ) : exp (a*u+b*v) ≤ a * exp u + b * exp v :=
    convexOn_exp.2 (mem_univ u) (mem_univ v) ha hb h
  simp only [cosh_eq]
  rw [show -(a*x+b*y) = a*(-x)+b*(-y) by ring]
  linarith only [he x y,he (-x) (-y)]

lemma linear_support {p q : P} (hp : p ∈ domain) (hq : q ∈ domain) :
    q.1 - p.1 * cos ‖p.2-q.2‖ ≤ d p q := by
  let c := cos ‖p.2-q.2‖
  have h := combo (a := (1+c)/2) (b := (1-c)/2)
    (by dsimp [c]; linarith [neg_one_le_cos ‖p.2-q.2‖])
    (by dsimp [c]; linarith [cos_le_one ‖p.2-q.2‖])
    (by ring) (q.1 - p.1) (q.1+p.1)
  rw [cosh_add q.1,cosh_sub q.1,
    show (1+c)/2*(q.1-p.1)+(1-c)/2*(q.1+p.1) = q.1 - p.1*c by ring] at h
  refine (le_abs_self _).trans ?_
  rw [← c_le (abs_nonneg _) (dn hp hq),cosh_abs,law hp hq]
  dsimp only [c] at h
  exact h.trans_eq (by ring)

lemma above_tip {p : P} (hp : p ∈ domain) : 1/2 < energy atoms p := by
  have h (i : Fin 5) : 1 + 2*p.1*(1/2-p.2 i) ≤ d p (atoms i)^2 := by
    have hs : 1 - p.1*cos ‖p.2-ray i‖ ≤ d p (atoms i) := linear_support hp (atoms_in i)
    linarith [sq_nonneg (d p (atoms i)-1),mul_le_mul_of_nonneg_left (tilt hp.2 i) (rad hp).le]
  have hc := Finset.sum_le_sum (s := Finset.univ) (fun i _ => h i)
  rw [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_sub_distrib] at hc
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    Nat.cast_ofNat] at hc
  have h₁ : ∑ i, p.2 i < 11/5 := hp.2.2
  unfold energy
  linarith only [hc,mul_pos (rad hp) (show 0 < 5*(1/2)-∑ i, p.2 i by linarith)]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

lemma tip_upper {r : ℝ} (hr : 0 < r) :
    energy atoms (r,ray 0) ≤ (r+1)^2/2 := by
  have hx : (r,ray 0) ∈ domain := ⟨hr,ray_in 0⟩
  have h (i : Fin 5) : d (r,ray 0) (atoms i) ^ 2 ≤ (r+1)^2 := by
    apply pow_le_pow_left₀ (dn hx (atoms_in i))
    rw [← c_le (dn hx (atoms_in i)) (by positivity),law hx (atoms_in i),cosh_add]
    have hn := mul_le_mul_of_nonneg_left (neg_one_le_cos ‖ray 0 - ray i‖)
      (mul_pos (spos hx) (spos (atoms_in i))).le
    simp only [atoms] at hn ⊢
    linarith
  have hs := Finset.sum_le_sum (s := Finset.univ) fun i _ => h i
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat] at hs
  unfold energy
  linarith

theorem no_mean : ¬ ∃ x ∈ domain, IsMinOn (energy atoms) domain x := by
  rintro ⟨x,hx,hm⟩
  let r := min (1:ℝ) ((energy atoms x - 1/2)/2)
  have hr : 0 < r := lt_min zero_lt_one (half_pos (sub_pos.mpr (above_tip hx)))
  have h₁ : r ≤ 1 := min_le_left _ _
  have h₂ : r ≤ (energy atoms x - 1/2)/2 := min_le_right _ _
  have h₃ : energy atoms x ≤ energy atoms (r,ray 0) :=
    hm (show (r,ray 0) ∈ domain from ⟨hr,ray_in 0⟩)
  nlinarith [tip_upper hr]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

/- The final question of the post asks also about exhaustion by compact
   convex sets. In fact every geodesically convex set containing these
   five points has radii arbitrarily close to zero. -/
def segmentClosed (K : Set P) : Prop :=
  ∀ p ∈ K, ∀ q ∈ K, ∀ z ∈ domain, d p z + d z q = d p q → z ∈ K

lemma short_step {p : P} (hp : p ∈ domain) :
    ∃ i : Fin 5, ∃ z ∈ domain, d p z + d z (atoms i) = d p (atoms i) ∧
      sinh (p.1/20+1) * (cosh z.1-1) ≤ sinh 1 * (cosh p.1-1) := by
  obtain ⟨i,hi⟩ : ∃ i, p.2 i < 9/20 := by
    by_contra! hn
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ => hn i
    norm_num at h
    linarith [show ∑ i, p.2 i < 11/5 from hp.2.2]
  let q := atoms i
  have hq := atoms_in i
  have hl : p.1/20 + 1 ≤ d p q := by
    have h : 1 - p.1 * cos ‖p.2-ray i‖ ≤ d p q := linear_support hp hq
    linarith [mul_le_mul_of_nonneg_left (tilt hp.2 i) (rad hp).le,
      mul_lt_mul_of_pos_left hi (rad hp)]
  let a := d p q - 1
  have ha : 0 < a := sub_pos.mpr (by linarith [rad hp])
  have hab : a+1 = d p q := by dsimp [a]; ring
  have hb : 0 < (1:ℝ) := by norm_num
  obtain ⟨u,v,hu,hv,huv,e,hs⟩ := split_angles
    (mul_pos (sinh_pos_iff.mpr hb) (spos hp)) (mul_pos (sinh_pos_iff.mpr ha) (spos hq))
    (norm_nonneg _) (angle_lt hp.2 hq.2)
  have h : cosh (a+1) = cosh p.1 * cosh q.1 - sinh p.1 * sinh q.1 * cos (u+v) := by
    rw [hab,law hp hq,huv]
  obtain ⟨r,hr,hc,_,h₁,h₂⟩ := interp ha hb h e hs
  obtain ⟨y,hy,hy₁,hy₂,_⟩ := dirpoint hp.2 hq.2 hu hv huv
  have hz : (r,y) ∈ domain := ⟨hr,hy⟩
  have h₃ : d p (r,y) = a := c_eq (dn hp hz) ha.le (by
    rw [law hp hz]; simpa only [hy₁] using h₁)
  have h₄ : d (atoms i) (r,y) = 1 := c_eq (dn hq hz) hb.le (by
    rw [law hq hz]; simpa only [hy₂] using h₂)
  refine ⟨i,_,hz,by rw [ds (r,y),h₃,h₄];exact hab,?_⟩
  refine (mul_le_mul_of_nonneg_right (sinh_le_sinh.mpr (hl.trans_eq hab.symm))
    (sub_nonneg.mpr (one_le_cosh r))).trans ?_
  have hw := mul_le_mul_of_nonneg_right (one_le_cosh a) (sinh_pos_iff.mpr hb).le
  change sinh (a+1) * cosh r = sinh 1 * cosh p.1 + sinh a * cosh 1 at hc
  rw [mul_sub,hc,mul_one,sinh_add]
  linarith only [hw]

end
end ConeMean

namespace ConeMean
open OMA.S_mo_277510
open Real Set Filter Topology
open scoped Real RealInnerProductSpace ContDiff
noncomputable section

theorem approaches_tip {K : Set P} (hk : K ⊆ domain) (hd : segmentClosed K)
    (ha : ∀ i, atoms i ∈ K) {ε : ℝ} (hε : 0 < ε) : ∃ p ∈ K, p.1 < ε := by
  by_contra! hr
  let S := (fun p : P => cosh p.1 - 1) '' K
  have hS : S.Nonempty := ⟨_,_,ha 0,rfl⟩
  have hb : cosh ε - 1 ∈ lowerBounds S := by
    rintro _ ⟨p,hp,rfl⟩
    exact sub_le_sub_right ((c_le hε.le (rad (hk hp)).le).mpr (hr p hp)) 1
  have hs : 0 < sInf S :=
    (sub_pos.mpr (one_lt_cosh.mpr hε.ne')).trans_le (le_csInf hS fun _ h => hb h)
  have h₁ := sinh_pos_iff.mpr (show (0:ℝ) < 1 by norm_num)
  have h₂ : sinh 1 < sinh (ε/20+1) := sinh_lt_sinh.mpr (by linarith)
  have h₃ : sInf S < sinh (ε/20+1) * sInf S / sinh 1 :=
    (lt_div_iff₀ h₁).mpr (by rw [mul_comm (sInf S)]; exact mul_lt_mul_of_pos_right h₂ hs)
  obtain ⟨_,⟨p,hp,rfl⟩,hlt⟩ := exists_lt_of_csInf_lt hS h₃
  obtain ⟨i,z,hz,he,hu⟩ := short_step (hk hp)
  have hzK := hd p hp _ (ha i) z hz he
  have hmin : sInf S ≤ cosh z.1-1 := csInf_le ⟨_,hb⟩ ⟨z,hzK,rfl⟩
  have hw : sinh (ε/20+1) ≤ sinh (p.1/20+1) := sinh_le_sinh.mpr (by linarith [hr p hp])
  have h₄ := (mul_le_mul_of_nonneg_left hmin (h₁.trans h₂).le).trans
    (mul_le_mul_of_nonneg_right hw (hs.le.trans hmin))
  have h₅ := (lt_div_iff₀ h₁).mp hlt
  exact h₅.not_ge ((h₄.trans hu).trans_eq (mul_comm _ _))

theorem no_compact_convex_hull :
    ¬ ∃ K : Set P, IsCompact K ∧ K ⊆ domain ∧ segmentClosed K ∧ ∀ i, atoms i ∈ K := by
  rintro ⟨K,hc,hk,hd,ha⟩
  obtain ⟨p,hp,hmin⟩ := hc.exists_isMinOn ⟨_,ha 0⟩ continuous_fst.continuousOn
  obtain ⟨z,hz,h⟩ := approaches_tip hk hd ha (rad (hk hp))
  exact h.not_ge (hmin hz)

end
end ConeMean

theorem OMA.solution : type_of% @OMA.S_mo_277510.main := by
  exact ⟨ConeMean.open_dom, (convex_Ioi _).prod ConeMean.base_convex,
    ConeMean.negative, ConeMean.distance_ok, ConeMean.geodesic,
    ConeMean.atoms, ConeMean.atoms_in, ConeMean.no_mean⟩

