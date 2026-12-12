import OMAStatements.S_mo_492841

/-!
# A six-parallelogram development of the cube

For u in [0,6], let w(u) be the triangular wave with values 0,1,0,1,0,1,0
at consecutive integers. The net w(u) ≤ v ≤ w(u)+1 is a chain of six
parallelograms. On each one sort the three cube coordinates as H ≥ M ≥ L.
Set M = w(u), H = min(1,v), L = max(0,v-1). The six orders are traversed
cyclically. At the seams the two coordinates to be exchanged are equal.

All the strips i/n ≤ v-w(u) ≤ (i+1)/n are translates. A surface point
determines its level H+L-M uniquely, and determines (u,v) uniquely at
every interior point of the net. This includes the folds between faces.

Source: https://mathoverflow.net/questions/492841
Credit: @jaykobdetar
-/

namespace ZigzagCube

open OMA.S_mo_492841 Set

noncomputable section

def wave (u : ℝ) : ℝ :=
  if u ≤ 1 then u else if u ≤ 2 then 2-u else if u ≤ 3 then u-2
  else if u ≤ 4 then 4-u else if u ≤ 5 then u-4 else 6-u

theorem wave_cont : Continuous wave := by
  unfold wave
  refine Continuous.if_le (by fun_prop) ?_ (by fun_prop) (by fun_prop) ?_
  · refine Continuous.if_le (by fun_prop) ?_ (by fun_prop) (by fun_prop) ?_
    · refine Continuous.if_le (by fun_prop) ?_ (by fun_prop) (by fun_prop) ?_
      · refine Continuous.if_le (by fun_prop) ?_ (by fun_prop) (by fun_prop) ?_
        · refine Continuous.if_le (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) ?_
          intro x hx
          subst x
          norm_num
        · intro x hx
          subst x
          norm_num
      · intro x hx
        subst x
        norm_num
    · intro x hx
      subst x
      norm_num
  · intro x hx
    subst x
    norm_num

def flatten : Plane ≃ₜ Plane where
  toFun p := (p.1, p.2 - wave p.1)
  invFun p := (p.1, p.2 + wave p.1)
  left_inv p := by simp
  right_inv p := by simp
  continuous_toFun := continuous_fst.prodMk (continuous_snd.sub (wave_cont.comp continuous_fst))
  continuous_invFun := continuous_fst.prodMk (continuous_snd.add (wave_cont.comp continuous_fst))

def strip (d : ℝ) : Set Plane := flatten ⁻¹' (Icc 0 6 ×ˢ Icc 0 d)

theorem mem_strip {p : Plane} {d : ℝ} :
    p ∈ strip d ↔ (0 ≤ p.1 ∧ p.1 ≤ 6) ∧ (0 ≤ p.2-wave p.1 ∧ p.2-wave p.1 ≤ d) := Iff.rfl

theorem interior_strip (d : ℝ) :
    interior (strip d) = flatten ⁻¹' (Ioo 0 6 ×ˢ Ioo 0 d) := by
  rw [strip, ← flatten.preimage_interior, interior_prod_eq, interior_Icc, interior_Icc]

theorem open_strip {p : Plane} {d : ℝ} :
    p ∈ interior (strip d) ↔ (0 < p.1 ∧ p.1 < 6) ∧ (0 < p.2-wave p.1 ∧ p.2-wave p.1 < d) := by
  rw [interior_strip]
  rfl

theorem region {d : ℝ} (hd : 0 < d) : Region (strip d) := by
  refine ⟨flatten.isCompact_preimage.mpr (isCompact_Icc.prod isCompact_Icc), ?_, ?_⟩
  · rw [interior_strip, flatten.isPathConnected_preimage]
    exact ((convex_Ioo (0:ℝ) 6).isPathConnected (nonempty_Ioo.mpr (by norm_num))).prod
      ((convex_Ioo (0:ℝ) d).isPathConnected (nonempty_Ioo.mpr hd))
  · rw [interior_strip, ← flatten.preimage_closure, closure_prod_eq,
      closure_Ioo (by norm_num : (0:ℝ) ≠ 6), closure_Ioo hd.ne]
    rfl

/-- Clamp against the middle coordinate as well, so adjacent formulas coincide
    on the entire vertical seam even outside the net. -/
def high (p : Plane) := max (wave p.1) (min 1 p.2)
def low (p : Plane) := min (wave p.1) (max 0 (p.2-1))

def wrap (p : Plane) : Space :=
  if p.1 ≤ 1 then (high p,wave p.1,low p)
  else if p.1 ≤ 2 then (wave p.1,high p,low p)
  else if p.1 ≤ 3 then (low p,high p,wave p.1)
  else if p.1 ≤ 4 then (low p,wave p.1,high p)
  else if p.1 ≤ 5 then (wave p.1,low p,high p)
  else (high p,low p,wave p.1)

theorem wrap_cont : Continuous wrap := by
  have W := wave_cont.comp (continuous_fst (X:=ℝ) (Y:=ℝ))
  have U : Continuous high := W.max (continuous_const.min continuous_snd)
  have L : Continuous low := W.min (continuous_const.max (continuous_snd.sub continuous_const))
  change Continuous (fun p : Plane => wave p.1) at W
  unfold wrap
  refine Continuous.if_le (by fun_prop) ?_ continuous_fst continuous_const ?_
  · refine Continuous.if_le (by fun_prop) ?_ continuous_fst continuous_const ?_
    · refine Continuous.if_le (by fun_prop) ?_ continuous_fst continuous_const ?_
      · refine Continuous.if_le (by fun_prop) ?_ continuous_fst continuous_const ?_
        · refine Continuous.if_le (by fun_prop) (by fun_prop) continuous_fst continuous_const ?_
          intro p hp
          norm_num [high, low, hp, wave, max_eq_left (min_le_left (1:ℝ) p.2)]
        · intro p hp
          norm_num [high, low, hp, wave, min_eq_left (le_max_left (0:ℝ) (p.2-1))]
      · intro p hp
        norm_num [high, low, hp, wave, max_eq_left (min_le_left (1:ℝ) p.2)]
    · intro p hp
      norm_num [high, low, hp, wave, min_eq_left (le_max_left (0:ℝ) (p.2-1))]
  · intro p hp
    norm_num [high, low, hp, wave, max_eq_left (min_le_left (1:ℝ) p.2)]

/-- A closed chamber, with coordinates in decreasing order. -/
def Ordered (a b c : ℝ) : Prop :=
  0 ≤ c ∧ c ≤ b ∧ b ≤ a ∧ a ≤ 1 ∧ (a = 1 ∨ c = 0)

def Panel (a b c x y : ℝ) : Prop := Ordered a b c ∧ b = x ∧ a+c = y

/-- Six choices of the ordering. Adjacent choices swap two tied coordinates. -/
def Represents (p : Plane) (q : Space) : Prop :=
  let a := q.1
  let b := q.2.1
  let c := q.2.2
  let x := p.1
  let y := p.2
  Panel a b c x y ∨ Panel b a c (2-x) y ∨ Panel b c a (x-2) y ∨
    Panel c b a (4-x) y ∨ Panel c a b (x-4) y ∨ Panel a c b (6-x) y

theorem limits {p : Plane} (hp : p ∈ strip 1) :
    Panel (high p) (wave p.1) (low p) (wave p.1) p.2 := by
  obtain ⟨⟨lo,hi⟩,h⟩ := mem_strip.mp hp
  have mid : 0 ≤ wave p.1 ∧ wave p.1 ≤ 1 := by
    unfold wave
    split_ifs <;> constructor <;> linarith
  unfold Panel Ordered high low
  rw [max_eq_right (le_min mid.2 (by linarith [h.1] : wave p.1 ≤ p.2)),
      min_eq_right (max_le mid.1 (by linarith [h.2] : p.2-1 ≤ wave p.1))]
  rcases le_total p.2 1 with a|a
  · rw [min_eq_right a, max_eq_left (by linarith : p.2-1 ≤ 0)]
    exact ⟨⟨le_rfl,mid.1,by linarith [h.1],a,Or.inr rfl⟩,rfl,by ring⟩
  · rw [min_eq_left a, max_eq_right (by linarith : 0 ≤ p.2-1)]
    exact ⟨⟨by linarith,by linarith [h.2],mid.2,le_rfl,Or.inl rfl⟩,rfl,by ring⟩

theorem represents_wrap {p : Plane} (hp : p ∈ strip 1) : Represents p (wrap p) := by
  have h := limits hp
  unfold wrap
  split_ifs <;> simp only [Represents]
  · left
    simpa [wave, *] using h
  · right; left
    simpa [wave, *] using h
  · right; right; left
    simpa [wave, *] using h
  · right; right; right; left
    simpa [wave, *] using h
  · right; right; right; right; left
    simpa [wave, *] using h
  · right; right; right; right; right
    simpa [wave, *] using h

theorem Represents.onCube {p : Plane} {q : Space} (h : Represents p q) : q ∈ surface := by
  simp only [surface, mem_ofPred]
  simp only [Represents, Panel, Ordered] at h
  grind only

theorem covers (q : Space) (hq : q ∈ surface) : ∃ p, Represents p q := by
  rcases q with ⟨a,b,c⟩
  simp only [surface, mem_ofPred] at hq
  have cases' : (c ≤ b ∧ b ≤ a) ∨ (c ≤ a ∧ a ≤ b) ∨ (a ≤ c ∧ c ≤ b) ∨
      (a ≤ b ∧ b ≤ c) ∨ (b ≤ a ∧ a ≤ c) ∨ (b ≤ c ∧ c ≤ a) := by grind only
  rcases cases' with h|h|h|h|h|h
  · refine ⟨(b,a+c), Or.inl ?_⟩
    simp only [Panel, Ordered]
    grind only
  · refine ⟨(2-a,b+c), Or.inr (Or.inl ?_)⟩
    simp only [Panel, Ordered]
    grind only
  · refine ⟨(c+2,b+a), Or.inr (Or.inr (Or.inl ?_))⟩
    simp only [Panel, Ordered]
    grind only
  · refine ⟨(4-b,c+a), Or.inr (Or.inr (Or.inr (Or.inl ?_)))⟩
    simp only [Panel, Ordered]
    grind only
  · refine ⟨(a+4,c+b), Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_))))⟩
    simp only [Panel, Ordered]
    grind only
  · refine ⟨(6-c,a+b), Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_))))⟩
    simp only [Panel, Ordered]
    grind only

theorem Represents.inNet {p : Plane} {q : Space} (h : Represents p q) :
    p ∈ strip 1 := by
  simp only [Represents, Panel, Ordered] at h
  rw [mem_strip]
  unfold wave
  split_ifs <;> grind only

/- Formulae on a shared side of two parallelograms agree. -/
set_option maxHeartbeats 2000000 in
theorem Represents.unique {p : Plane} {q r : Space} (h : Represents p q)
    (g : Represents p r) : q = r := by
  simp only [Represents, Panel, Ordered] at h g
  simp only [Prod.ext_iff]
  rcases h with h|h|h|h|h|h <;> grind only

theorem netOnto {s : Space} (hs : s ∈ surface) : ∃ p ∈ strip 1, wrap p = s := by
  obtain ⟨p,h⟩ := covers s hs
  exact ⟨p,h.inNet,(represents_wrap h.inNet).unique h⟩

/- Equal wrapped points have equal planar preimages if the first preimage
    is interior. In particular the long sides and the end cut are harmless. -/
set_option maxHeartbeats 3000000 in
theorem netInjective {p q : Plane} (hp : p ∈ interior (strip 1)) (hq : q ∈ strip 1)
    (e : wrap p = wrap q) : p = q := by
  have a := represents_wrap (interior_subset hp)
  have b := represents_wrap hq
  rw [←e] at b
  simp only [Represents, Panel, Ordered] at a b
  rw [open_strip] at hp
  simp only [Prod.ext_iff]
  unfold wave at hp
  split_ifs at hp <;> grind (splits := 24) only

/-- One rigid map for each half-face of the cube. -/
def panels : Set (Plane → Space) :=
  {(fun p => (1, p.1, p.2-1)),
   (fun p => (p.2, p.1, 0)),
   (fun p => (2-p.1, 1, p.2-1)),
   (fun p => (2-p.1, p.2, 0)),
   (fun p => (p.2-1, 1, p.1-2)),
   (fun p => (0, p.2, p.1-2)),
   (fun p => (p.2-1, 4-p.1, 1)),
   (fun p => (0, 4-p.1, p.2)),
   (fun p => (p.1-4, p.2-1, 1)),
   (fun p => (p.1-4, 0, p.2)),
   (fun p => (1, p.2-1, 6-p.1)),
   (fun p => (p.2, 0, 6-p.1))}

theorem panels_rigid (g : Plane → Space) (hg : g ∈ panels) : Rigid g := by
  simp only [panels, mem_insert_iff, mem_singleton_iff] at hg
  rcases hg with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    intro p q <;> dsimp only <;> ring

theorem folded : Folds (strip 1) wrap := by
  refine ⟨wrap_cont.continuousOn, panels, by simp [panels], panels_rigid, ?_⟩
  intro p hp
  have h := represents_wrap hp
  simp only [Represents, Panel, Ordered] at h
  rcases h with h|h|h|h|h|h <;> rcases h with ⟨⟨_,_,_,_,h|h⟩,m,t⟩
  · refine ⟨(fun p => (1, p.1, p.2-1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.2, p.1, 0)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (2-p.1, 1, p.2-1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (2-p.1, p.2, 0)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.2-1, 1, p.1-2)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (0, p.2, p.1-2)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.2-1, 4-p.1, 1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (0, 4-p.1, p.2)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.1-4, p.2-1, 1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.1-4, 0, p.2)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (1, p.2-1, 6-p.1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only
  · refine ⟨(fun p => (p.2, 0, 6-p.1)), by simp [panels], ?_⟩
    simp only [Prod.ext_iff]
    grind only

/- Subdivide the full net by vertical translation. -/

variable {n : ℕ} {d : ℝ}

def shift (d : ℝ) (i : Fin n) (p : Plane) : Plane := (p.1,p.2+i.val*d)

theorem bounds (hd : 0 < d) (tot : (n:ℝ)*d = 1) (i : Fin n) :
    0 ≤ (i.val:ℝ)*d ∧ (i.val:ℝ)*d+d ≤ 1 := by
  have hi : (i.val:ℝ)+1 ≤ n := by exact_mod_cast i.isLt
  exact ⟨by positivity, by linarith [mul_le_mul_of_nonneg_right hi hd.le]⟩

theorem into (hd : 0 < d) (tot : (n:ℝ)*d = 1) (i : Fin n) {p : Plane} (hp : p ∈ strip d) :
    shift d i p ∈ strip 1 := by
  have h := bounds hd tot i
  rw [mem_strip] at hp ⊢
  refine ⟨hp.1, ?_, ?_⟩ <;> dsimp only [shift] <;> linarith [h.1,h.2,hp.2.1,hp.2.2]

theorem intoInterior (hd : 0 < d) (tot : (n:ℝ)*d = 1) (i : Fin n) {p : Plane}
    (hp : p ∈ interior (strip d)) : shift d i p ∈ interior (strip 1) := by
  have h := bounds hd tot i
  rw [open_strip] at hp ⊢
  refine ⟨hp.1, ?_, ?_⟩ <;> dsimp only [shift] <;> linarith [h.1,h.2,hp.2.1,hp.2.2]

theorem oneCopy (hd : 0 < d) (tot : (n:ℝ)*d = 1) (i : Fin n) :
    Folds (strip d) (fun p => wrap (shift d i p)) := by
  obtain ⟨_,G,fin,rig,rep⟩ := folded
  have hc : Continuous (shift d i) := by unfold shift; fun_prop
  refine ⟨(wrap_cont.comp hc).continuousOn, (fun g => g ∘ shift d i) '' G, fin.image _, ?_, ?_⟩
  · rintro _ ⟨g,hg,rfl⟩ p q
    simp only [Function.comp_apply]
    rw [rig g hg]
    dsimp only [shift]
    ring
  · intro p hp
    obtain ⟨g,hg,eq⟩ := rep _ (into hd tot i hp)
    exact ⟨_,mem_image_of_mem _ hg,eq⟩

theorem locate (hn : 0 < n) (hd : 0 < d) {v : ℝ} (lo : 0 ≤ v) (hi : v ≤ (n:ℝ)*d) :
    ∃ i : Fin n, (i.val:ℝ)*d ≤ v ∧ v ≤ (i.val:ℝ)*d+d := by
  rcases hi.eq_or_lt with h|h
  · refine ⟨⟨n-1,by omega⟩,?_⟩
    dsimp
    rw [Nat.cast_sub (by omega : 1 ≤ n), Nat.cast_one]
    constructor <;> linarith
  · have a := div_nonneg lo hd.le
    have b := (Nat.floor_lt a).mpr ((div_lt_iff₀ hd).mpr h)
    refine ⟨⟨⌊v/d⌋₊,b⟩, (le_div_iff₀ hd).mp (Nat.floor_le a), ?_⟩
    have t := (div_lt_iff₀ hd).mp (Nat.lt_floor_add_one (v/d))
    dsimp
    linarith

theorem subdivide (hn : 0 < n) (hd : 0 < d) (tot : (n:ℝ)*d = 1) {q : Plane}
    (hq : q ∈ strip 1) : ∃ i : Fin n, ∃ p ∈ strip d, shift d i p = q := by
  obtain ⟨hx,lo,hi⟩ := mem_strip.mp hq
  obtain ⟨i,a,b⟩ := locate hn hd lo (by rw [tot]; exact hi)
  refine ⟨i,(q.1,q.2-i.val*d),mem_strip.mpr ⟨hx,?_,?_⟩,?_⟩
  · dsimp only
    linarith
  · dsimp only
    linarith
  · simp [shift]

theorem separate (hd : 0 < d) (i j : Fin n) {p q : Plane} (hp : p ∈ interior (strip d))
    (hq : q ∈ strip d) (e : shift d i p = shift d j q) : i = j ∧ p = q := by
  obtain ⟨_,a,b⟩ := open_strip.mp hp
  obtain ⟨_,c,f⟩ := mem_strip.mp hq
  simp only [shift, Prod.mk.injEq] at e
  rw [e.1] at a b
  have same : i = j := by
    apply Fin.ext
    rcases lt_trichotomy i.val j.val with h|h|h
    · have le : (i.val:ℝ)+1 ≤ j.val := by exact_mod_cast h
      linarith [e.2,mul_le_mul_of_nonneg_right le hd.le]
    · exact h
    · have le : (j.val:ℝ)+1 ≤ i.val := by exact_mod_cast h
      linarith [e.2,mul_le_mul_of_nonneg_right le hd.le]
  subst j
  exact ⟨rfl,Prod.ext e.1 (add_right_cancel e.2)⟩

theorem partition (n : ℕ) (hn : 0 < n) : Dissection n := by
  let d := (n:ℝ)⁻¹
  have hd : 0 < d := by unfold d; positivity
  have tot : (n:ℝ)*d = 1 := mul_inv_cancel₀ (by positivity)
  refine ⟨strip d,region hd,fun i p => wrap (shift d i p),oneCopy hd tot,?_,?_⟩
  · intro s
    constructor
    · intro hs
      obtain ⟨q,hq,rfl⟩ := netOnto hs
      obtain ⟨i,p,hp,rfl⟩ := subdivide hn hd tot hq
      exact ⟨i,p,hp,rfl⟩
    · rintro ⟨i,p,hp,rfl⟩
      exact (represents_wrap (into hd tot i hp)).onCube
  · intro i j p hp q hq e
    exact separate hd i j hp hq (netInjective (intoInterior hd tot i hp) (into hd tot j hq) e)

end

end ZigzagCube

theorem OMA.solution : type_of% @OMA.S_mo_492841.main := by
  exact ZigzagCube.partition
