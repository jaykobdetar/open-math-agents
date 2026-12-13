import OMAStatements.S_mo_347886

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section


/-- Each backward generation of the sample is countable. -/
lemma pull (f : ℝ → ℝ) (hf : Unimodal f) {T : Set ℝ} (ht : T.Countable) :
    ((Set.Icc (0 : ℝ) 1) ∩ f ⁻¹' T).Countable := by
  obtain ⟨_,c,_,hl,hr⟩ := hf
  have aux {s : Set ℝ} (hs : InjOn f s) : (s ∩ f ⁻¹' T).Countable :=
    (show MapsTo f (s ∩ f ⁻¹' T) T from fun _ h => h.2).countable_of_injOn
      (hs.mono inter_subset_left) ht
  refine (((aux hl.injOn).union (aux hr.injOn)).insert c).mono ?_
  rintro x ⟨⟨hx,hx'⟩,h⟩
  rcases lt_trichotomy x c with hxc | hxc | hxc
  · exact .inr (.inl ⟨⟨hx,hxc⟩,h⟩)
  · exact .inl hxc
  · exact .inr (.inr ⟨⟨hxc,hx'⟩,h⟩)

lemma makeNet (f : ℝ → ℝ) (hf : Unimodal f) : ∃ D, Net f D := by
  obtain ⟨c,_,hl,hr⟩ := hf.2
  let L := {x ∈ Ico 0 c | ¬ ContinuousWithinAt f (Ico 0 c) x}
  let R := {x ∈ Ioc c 1 | ¬ ContinuousWithinAt f (Ioc c 1) x}
  have hL : L.Countable := hl.monotoneOn.countable_not_continuousWithinAt
  have hR : R.Countable := hr.antitoneOn.countable_not_continuousWithinAt
  let S : Set ℝ := range ((↑) : ℚ → ℝ) ∪ insert c (L ∪ R)
  have hS : S.Countable := (countable_range _).union ((hL.union hR).insert c)
  have hreg : ∀ x ∈ (Set.Icc (0 : ℝ) 1), x ∉ S → Regular f x := by
    intro x hx h
    have hx0 : 0 < x := hx.1.lt_of_ne (by
      rintro rfl
      exact h (.inl ⟨0, Rat.cast_zero⟩))
    have hx1 : x < 1 := hx.2.lt_of_ne (by
      rintro rfl
      exact h (.inl ⟨1, Rat.cast_one⟩))
    rcases lt_trichotomy x c with hxc | hxc | hxc
    · have hm := Ico_mem_nhds hx0 hxc
      have hc : ContinuousWithinAt f (Ico 0 c) x := by
        by_contra w
        exact h (.inr (.inr (.inl ⟨⟨hx.1,hxc⟩,w⟩)))
      exact ⟨hc.continuousAt hm, _, hm, .inl hl⟩
    · exact (h (.inr (.inl hxc))).elim
    · have hm := Ioc_mem_nhds hxc hx1
      have hc : ContinuousWithinAt f (Ioc c 1) x := by
        by_contra w
        exact h (.inr (.inr (.inr ⟨⟨hxc,hx.2⟩,w⟩)))
      exact ⟨hc.continuousAt hm, _, hm, .inr hr⟩
  let P := fun T : Set ℝ => (Set.Icc (0 : ℝ) 1) ∩ f ⁻¹' T
  let D := ⋃ n : ℕ, (P^[n]) S
  have hSD : S ⊆ D := subset_iUnion (fun n : ℕ => (P^[n]) S) 0
  refine ⟨D, countable_iUnion ?_, Dense.mono ?_ Rat.denseRange_cast, ?_⟩
  · intro n
    induction n with
    | zero => exact hS
    | succ n ih =>
      rw [iterate_succ_apply']
      exact pull f hf ih
  · exact (show range ((↑) : ℚ → ℝ) ⊆ S from subset_union_left).trans hSD
  · intro x hx h
    refine ⟨hreg x hx (mt (@hSD x) h), fun hx' => h ?_⟩
    obtain ⟨n,hn⟩ := mem_iUnion.mp hx'
    apply mem_iUnion.mpr
    refine ⟨n+1, ?_⟩
    rw [iterate_succ_apply']
    exact ⟨hx,hn⟩

lemma iterateRegular {D : Set ℝ} {f : ℝ → ℝ} (hf : MapsTo f (Set.Icc (0 : ℝ) 1) (Set.Icc (0 : ℝ) 1)) (hD : Net f D)
    (n : ℕ) : Net (f^[n]) D := by
  refine ⟨hD.1, hD.2.1, ?_⟩
  induction n with
  | zero =>
    intro x _ hx
    exact ⟨⟨continuousAt_id, univ, univ_mem, .inl (strictMono_id.strictMonoOn _)⟩,hx⟩
  | succ n ih =>
    intro x hx h
    obtain ⟨⟨hfx,U,hU,hu⟩,hn⟩ := hD.2.2 x hx h
    obtain ⟨⟨hg,V,hV,hv⟩,hn'⟩ := ih (f x) (hf hx) hn
    have ht : MapsTo f (U ∩ f ⁻¹' V) V := fun _ hx' => hx'.2
    rw [iterate_succ]
    refine ⟨⟨hg.comp hfx, U ∩ f ⁻¹' V, inter_mem hU (hfx hV), ?_⟩,hn'⟩
    rcases hu with h|h <;> rcases hv with g|g
    · exact .inl (g.comp (h.mono inter_subset_left) ht)
    · exact .inr (g.comp_strictMonoOn (h.mono inter_subset_left) ht)
    · exact .inr (g.comp_strictAntiOn (h.mono inter_subset_left) ht)
    · exact .inl (g.comp (h.mono inter_subset_left) ht)

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {D S : Set ℝ} {g : ℝ → ℝ} {a b c : ℝ} {t : Bool}

lemma turnMarker (hD : Net g D) (hc : c ∈ (Set.Icc (0 : ℝ) 1)) (ha : a < c) (hb : c < b)
    (h : Turns g (Icc a b) c) : c ∈ D := by
  by_contra e
  obtain ⟨U,hU,hs⟩ := (hD.2.2 c hc e).1.2
  obtain ⟨l,r,⟨hl,hr⟩,hsub⟩ :=
    mem_nhds_iff_exists_Ioo_subset.mp (inter_mem hU (Icc_mem_nhds ha hb))
  obtain ⟨x,hx,hxc⟩ := exists_between hl
  obtain ⟨y,hxy,hy⟩ := exists_between hxc
  obtain ⟨p,hcp,hp⟩ := exists_between hr
  obtain ⟨q,hpq,hq⟩ := exists_between hp
  have X := hsub (show x ∈ Ioo l r from ⟨hx,hxc.trans hr⟩)
  have Y := hsub (show y ∈ Ioo l r from ⟨hx.trans hxy,hy.trans hr⟩)
  have P := hsub (show p ∈ Ioo l r from ⟨hl.trans hcp,hp⟩)
  have Q := hsub (show q ∈ Ioo l r from ⟨hl.trans (hcp.trans hpq),hq⟩)
  rcases hs with hm | hm <;> rcases h with h | h
  · exact (hm P.1 Q.1 hpq).asymm (h.2 ⟨P.2,hcp⟩ ⟨Q.2,hcp.trans hpq⟩ hpq)
  · exact (hm X.1 Y.1 hxy).asymm (h.1 ⟨X.2,hxc⟩ ⟨Y.2,hy⟩ hxy)
  · exact (hm X.1 Y.1 hxy).asymm (h.1 ⟨X.2,hxc⟩ ⟨Y.2,hy⟩ hxy)
  · exact (hm P.1 Q.1 hpq).asymm (h.2 ⟨P.2,hcp⟩ ⟨Q.2,hcp.trans hpq⟩ hpq)

lemma remain (hs : S ⊆ Icc a b) (hg : MapsTo g (Icc a b) (Icc a b)) :
    {x | Grow D t g S x} ⊆ Icc a b := by
  intro x hx
  change Grow D t g S x at hx
  induction hx with
  | seed h => exact hs h
  | fill _ _ _ h1 h2 ih jh => exact ⟨ih.1.trans h1.le,h2.le.trans jh.2⟩
  | move _ _ hy ih => exact ordConnected_Icc.uIcc_subset ih (hg ih) hy
  | lim y _ _ _ hy ih => exact isClosed_Icc.mem_of_tendsto hy (Eventually.of_forall ih)

lemma restrictTurns (h : Turns g (Icc a b) c) (hs : S ⊆ Icc a b) :
    Turns g S c := by
  rcases h with h|h
  · exact .inl ⟨h.1.mono (inter_subset_inter_left _ hs),h.2.mono (inter_subset_inter_left _ hs)⟩
  · exact .inr ⟨h.1.mono (inter_subset_inter_left _ hs),h.2.mono (inter_subset_inter_left _ hs)⟩

/-- The separation from the next smaller interval can be witnessed by one
of the two outside markers. -/
lemma markers (hd : Dense D) (ha : a < c) (hb : c < b) (h : Gap D a b S) :
    ∃ u ∈ D, ∃ v ∈ D, a < u ∧ u < c ∧ c < v ∧ v < b ∧ Gap D u v S := by
  rcases h with ⟨d,hd',had,hs⟩|⟨d,hd',hdb,hs⟩
  · obtain ⟨u,hu,hau,hu'⟩ := hd.exists_between (lt_min ha had)
    obtain ⟨v,hv,hcv,hvb⟩ := hd.exists_between hb
    exact ⟨u,hu,v,hv,hau,(lt_min_iff.mp hu').1,hcv,hvb,
      .inl ⟨d,hd',(lt_min_iff.mp hu').2,hs⟩⟩
  · obtain ⟨u,hu,hau,huc⟩ := hd.exists_between ha
    obtain ⟨v,hv,hv',hvb⟩ := hd.exists_between (max_lt hb hdb)
    exact ⟨u,hu,v,hv,hau,huc,(max_lt_iff.mp hv').1,hvb,
      .inr ⟨d,hd',(max_lt_iff.mp hv').2,hs⟩⟩

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section


/-- Shrink each interval to what its two markers and the inner sample force. -/
lemma encode {D : Set ℝ} (t : Bool) (k : ℕ) {f : ℝ → ℝ} {l r : ℝ}
    (hf : MapsTo f (Set.Icc (0 : ℝ) 1) (Set.Icc (0 : ℝ) 1)) (hD : Net f D) (hL : 0 ≤ l) (hlr : l < r) (hR : r ≤ 1)
    (h : Depth k f l r) :
    ∃ w : List (Letter D), w.length = k ∧ Valid t f w ∧
      sample t f w ⊆ Icc l r ∧ Gap D l r (sample t f w) := by
  induction k generalizing f l r with
  | zero =>
    obtain ⟨d,hd,hd',_⟩ := hD.2.1.exists_between hlr
    refine ⟨[],rfl,?_,?_,.inl ⟨d,hd,hd',?_⟩⟩
    · simp [Valid]
    · simp [sample]
    · simp [sample]
  | succ k ih =>
    rw [Depth] at h
    obtain ⟨n,a,c,b,hla,hac,hcb,hbr,gap,hg,turn,inner⟩ := h
    have h0 := hL.trans hla
    have h1 := hbr.trans hR
    have net := iterateRegular hf hD (n+2)
    have hc := turnMarker net ⟨h0.trans hac.le,hcb.le.trans h1⟩ hac hcb turn
    obtain ⟨w,hw,vw,inside,sep⟩ :=
      ih (hf.iterate (n+2)) net h0 (hac.trans hcb) h1 inner
    obtain ⟨u,hu,v,hv,hau,huc,hcv,hvb,sep'⟩ := markers hD.2.1 hac hcb sep
    let letter : Letter D := (n,⟨u,hu⟩,⟨c,hc⟩,⟨v,hv⟩)
    have hs : sample t f (letter::w) ⊆ Icc a b := by
      rw [show letter = (n,⟨u,hu⟩,⟨c,hc⟩,⟨v,hv⟩) from rfl, sample]
      exact remain (insert_subset ⟨hau.le,(huc.trans hcb).le⟩
        (insert_subset ⟨(hac.trans hcv).le,hvb.le⟩ inside)) hg
    refine ⟨letter::w, by simp [hw], ?_, hs.trans (Icc_subset_Icc hla hbr), ?_⟩
    · rw [show letter = (n,⟨u,hu⟩,⟨c,hc⟩,⟨v,hv⟩) from rfl, Valid]
      exact ⟨huc,hcv,sep',restrictTurns turn hs,vw⟩
    · rcases gap with gl|gr
      · obtain ⟨d,hd,hld,hda⟩ := hD.2.1.exists_between gl
        exact .inl ⟨d,hd,hld,fun _ hx => hda.le.trans (hs hx).1⟩
      · obtain ⟨d,hd,hbd,hdr⟩ := hD.2.1.exists_between gr
        exact .inr ⟨d,hd,hdr,fun _ hx => (hs hx).2.trans hbd.le⟩

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {S D A : Set ℝ} {g : ℝ → ℝ} {a b c : ℝ} {t : Bool}

lemma closeSpan (hd : Dense D) (h : a < b) (hs : Ioo a b ∩ D ⊆ A) :
    Icc a b ⊆ closure A := by
  have hi : Ioo a b ⊆ closure A := by
    intro x hx
    exact closure_mono hs (isOpen_Ioo.inter_closure ⟨hx,hd x⟩)
  simpa only [closure_Ioo h.ne] using closure_minimal hi isClosed_closure

lemma filled (ha : a ∈ closure {x | Grow D t g S x})
    (hb : b ∈ closure {x | Grow D t g S x}) :
    Ioo a b ∩ D ⊆ {x | Grow D t g S x} := by
  rintro x ⟨⟨h₁,h₂⟩,hd⟩
  obtain ⟨u,hu,hu'⟩ := (closure_inter_open_nonempty_iff isOpen_Iio).mp ⟨a,ha,h₁⟩
  obtain ⟨v,hv,hv'⟩ := (closure_inter_open_nonempty_iff isOpen_Ioi).mp ⟨b,hb,h₂⟩
  exact Grow.fill hu hv hd hu' hv'

lemma intervalOfGrow (hd : Dense D) {l r : ℝ}
    (hs : {x | Grow D t g S x} ⊆ Icc l r)
    (hu : Grow D t g S a) (hv : Grow D t g S b) (hab : a < b) :
    ∃ L R : ℝ, closure {x | Grow D t g S x} = Icc L R ∧
      l ≤ L ∧ L ≤ a ∧ b ≤ R ∧ R ≤ r := by
  let A := {x | Grow D t g S x}
  have hc : closure A ⊆ Icc l r := closure_minimal hs isClosed_Icc
  have hk := isCompact_Icc.of_isClosed_subset isClosed_closure hc
  have H : a ∈ closure A := subset_closure hu
  have H' : b ∈ closure A := subset_closure hv
  have hl := hk.sInf_mem ⟨a,H⟩
  have hr := hk.sSup_mem ⟨a,H⟩
  have h1 := csInf_le hk.bddBelow H
  have h2 := le_csSup hk.bddAbove H'
  refine ⟨_,_,Subset.antisymm ?_ ?_,(hc hl).1,h1,h2,(hc hr).2⟩
  · exact fun _ h => ⟨csInf_le hk.bddBelow h, le_csSup hk.bddAbove h⟩
  · exact closeSpan hd (h1.trans_lt (hab.trans_le h2)) (filled hl hr)

lemma stepImage (hd : Dense D) (ha : Grow D t g S a) :
    g a ∈ closure {x | Grow D t g S x} := by
  rcases lt_trichotomy a (g a) with ha'|ha'|ha'
  · refine closeSpan hd ha' ?_ (right_mem_Icc.mpr ha'.le)
    rintro x ⟨⟨h,k⟩,hx⟩
    exact Grow.move ha hx (by rw [uIcc_of_le ha'.le]; exact ⟨h.le,k.le⟩)
  · rw [← ha']
    exact subset_closure ha
  · refine closeSpan hd ha' ?_ (left_mem_Icc.mpr ha'.le)
    rintro x ⟨⟨h,k⟩,hx⟩
    exact Grow.move ha hx (by rw [uIcc_of_ge ha'.le]; exact ⟨h.le,k.le⟩)

/-- Only at an unsampled discontinuity could ordinary graph closure miss a
value. In the general test this possibility is removed by the limit rule. -/
def Liftable (g : ℝ → ℝ) (A : Set ℝ) : Prop :=
  ∀ x ∈ closure A, ∃ y : ℕ → ℝ, (∀ n, y n ∈ A) ∧ Tendsto y atTop (𝓝 x) ∧
    Tendsto (g ∘ y) atTop (𝓝 (g x))

lemma liftGrow (hD : Net g D) (ht : t = true ∨ ContinuousOn g (Set.Icc (0 : ℝ) 1))
    (hs : {x | Grow D t g S x} ⊆ (Set.Icc (0 : ℝ) 1)) : Liftable g {x | Grow D t g S x} := by
  intro x hx
  obtain ⟨y,hy,hy'⟩ := mem_closure_iff_seq_limit.mp hx
  have hx' := closure_minimal hs isClosed_Icc hx
  by_cases h : Grow D t g S x
  · exact ⟨fun _ => x, fun _ => h, tendsto_const_nhds, tendsto_const_nhds⟩
  refine ⟨y,hy,hy',?_⟩
  rcases ht with ht|ht
  · have hh : x ∉ D := fun e => h (Grow.lim y ht e hy hy')
    exact (hD.2.2 x hx' hh).1.1.tendsto.comp hy'
  · exact (ht x hx').tendsto.comp
      (tendsto_nhdsWithin_iff.mpr ⟨hy',Eventually.of_forall (fun i => hs (hy i))⟩)

lemma invariantGrow (hd : Dense D) (h : Liftable g {x | Grow D t g S x}) :
    MapsTo g (closure {x | Grow D t g S x}) (closure {x | Grow D t g S x}) := by
  intro x hx
  obtain ⟨y,hy,_,hlim⟩ := h x hx
  exact isClosed_closure.mem_of_tendsto hlim
    (Eventually.of_forall (fun n => stepImage hd (hy n)))

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {S D A : Set ℝ} {g : ℝ → ℝ} {c : ℝ} {t : Bool}

/-- Two interior witnesses preserve *strict* monotonicity on passing to limits. -/
lemma liftMono (hd : Dense D) (h : Liftable g A)
    (hfill : ∀ a ∈ closure A, ∀ b ∈ closure A, Ioo a b ∩ D ⊆ A)
    {U : Set ℝ} (ho : IsOpen U) (hu : OrdConnected U)
    (hm : StrictMonoOn g (A ∩ U)) : StrictMonoOn g (closure A ∩ U) := by
  intro a ha b hb hab
  obtain ⟨p,hp,hap,hpb⟩ := hd.exists_between hab
  obtain ⟨q,hq,hpq,hqb⟩ := hd.exists_between hpb
  have pA : p ∈ A ∩ U := ⟨hfill a ha.1 b hb.1 ⟨⟨hap,hpb⟩,hp⟩,
    hu.out ha.2 hb.2 ⟨hap.le,hpb.le⟩⟩
  have qA : q ∈ A ∩ U := ⟨hfill a ha.1 b hb.1 ⟨⟨hap.trans hpq,hqb⟩,hq⟩,
    hu.out ha.2 hb.2 ⟨(hap.trans hpq).le,hqb.le⟩⟩
  obtain ⟨x,hx,ax,gx⟩ := h a ha.1
  obtain ⟨y,hy,by',gy⟩ := h b hb.1
  have h₁ : g a ≤ g p := by
    apply le_of_tendsto gx
    filter_upwards [ax.eventually (ho.mem_nhds ha.2), ax.eventually_lt_const hap] with i hi hi'
    exact (hm ⟨hx i,hi⟩ pA hi').le
  have h₂ : g q ≤ g b := by
    apply ge_of_tendsto gy
    filter_upwards [by'.eventually (ho.mem_nhds hb.2), by'.eventually_const_lt hqb] with i hi hi'
    exact (hm qA ⟨hy i,hi⟩ hi').le
  exact h₁.trans_lt ((hm pA qA hpq).trans_le h₂)

lemma liftAnti (hd : Dense D) (h : Liftable g A)
    (hfill : ∀ a ∈ closure A, ∀ b ∈ closure A, Ioo a b ∩ D ⊆ A)
    {U : Set ℝ} (ho : IsOpen U) (hu : OrdConnected U)
    (hm : StrictAntiOn g (A ∩ U)) : StrictAntiOn g (closure A ∩ U) := by
  have hn : Liftable (fun x => -g x) A := by
    intro x hx
    obtain ⟨y,hy,h1,h2⟩ := h x hx
    exact ⟨y,hy,h1,h2.neg⟩
  simpa only [neg_neg] using (liftMono hd hn hfill ho hu hm.neg).neg

lemma liftTurns (hd : Dense D) (h : Liftable g {x | Grow D t g S x})
    (ht : Turns g {x | Grow D t g S x} c) : Turns g (closure {x | Grow D t g S x}) c := by
  have H := fun (a : ℝ) (ha : a ∈ closure {x | Grow D t g S x})
    (b : ℝ) (hb : b ∈ closure {x | Grow D t g S x}) => filled ha hb
  rcases ht with ht|ht
  · exact .inl ⟨liftMono hd h H isOpen_Iio ordConnected_Iio ht.1,
      liftAnti hd h H isOpen_Ioi ordConnected_Ioi ht.2⟩
  · exact .inr ⟨liftAnti hd h H isOpen_Iio ordConnected_Iio ht.1,
      liftMono hd h H isOpen_Ioi ordConnected_Ioi ht.2⟩

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section


lemma decode {D : Set ℝ} {t : Bool} (w : List (Letter D)) {f : ℝ → ℝ} {l r : ℝ}
    (hf : MapsTo f (Set.Icc (0 : ℝ) 1) (Set.Icc (0 : ℝ) 1)) (hD : Net f D) (ht : t = true ∨ ContinuousOn f (Set.Icc (0 : ℝ) 1))
    (hL : 0 ≤ l) (hR : r ≤ 1) (hw : Valid t f w)
    (hs : sample t f w ⊆ Icc l r) (hgap : Gap D l r (sample t f w)) :
    Depth w.length f l r := by
  induction w generalizing f l r with
  | nil => simp [Depth]
  | cons letter w ih =>
    obtain ⟨n,u,c,v⟩ := letter
    rw [Valid] at hw
    obtain ⟨huc,hcv,sep,turn,inner⟩ := hw
    let g := f^[n+2]
    let S := insert (u : ℝ) (insert (v : ℝ) (sample t g w))
    let A := {x | Grow D t g S x}
    rw [sample] at hs hgap turn
    change A ⊆ Icc l r at hs
    have hu : (u : ℝ) ∈ A := Grow.seed (mem_insert _ _)
    have hv : (v : ℝ) ∈ A := Grow.seed (mem_insert_of_mem _ (mem_insert _ _))
    have hi : sample t g w ⊆ A := fun _ hx =>
      Grow.seed (mem_insert_of_mem _ (mem_insert_of_mem _ hx))
    have net := iterateRegular hf hD (n+2)
    have ht' : t = true ∨ ContinuousOn g (Set.Icc (0 : ℝ) 1) := ht.imp_right fun h => h.iterate hf (n+2)
    have lift : Liftable g A := liftGrow net ht' (hs.trans (Icc_subset_Icc hL hR))
    obtain ⟨a,b,h,hla,hau,hvb,hbr⟩ :=
      intervalOfGrow hD.2.1 hs hu hv (huc.trans hcv)
    have hac := hau.trans_lt huc
    have hcb := hcv.trans_le hvb
    rw [List.length_cons, Depth]
    refine ⟨n,a,c,b,hla,hac,hcb,hbr,?_,?_,?_,?_⟩
    · rcases hgap with ⟨d,_,hd,hd'⟩|⟨d,_,hd,hd'⟩
      · have H : closure A ⊆ Ici d := closure_minimal (fun x hx => hd' x hx) isClosed_Ici
        rw [h] at H
        exact .inl (hd.trans_le (H (left_mem_Icc.mpr (hac.trans hcb).le)))
      · have H : closure A ⊆ Iic d := closure_minimal (fun x hx => hd' x hx) isClosed_Iic
        rw [h] at H
        exact .inr (lt_of_le_of_lt (H (right_mem_Icc.mpr (hac.trans hcb).le)) hd)
    · rw [← h]
      exact invariantGrow hD.2.1 lift
    · rw [← h]
      exact liftTurns hD.2.1 lift turn
    · refine ih (hf.iterate (n+2)) net ht' (hL.trans hla) (hbr.trans hR) inner ?_ ?_
      · rw [← h]
        exact hi.trans subset_closure
      · rcases sep with ⟨d,hd,hd',s⟩|⟨d,hd,hd',s⟩
        · exact .inl ⟨d,hd,hau.trans_lt hd',s⟩
        · exact .inr ⟨d,hd,hd'.trans_le hvb,s⟩

theorem criterion (f : ℝ → ℝ) (hf : Unimodal f) (D : Set ℝ) (hD : Net f D)
    (t : Bool) (ht : t = true ∨ ContinuousOn f (Set.Icc (0 : ℝ) 1)) (k : ℕ) :
    Depth k f 0 1 ↔ Pass D t f k := by
  constructor
  · exact encode t k hf.1 hD le_rfl zero_lt_one le_rfl
  · rintro ⟨w,rfl,hw,hs,hg⟩
    exact decode w hf.1 hD ht le_rfl le_rfl hw hs hg

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section


def tent (x : ℝ) := min (2*x) (2-2*x)
def phi (x : ℝ) := sin (π/2*x) ^ 2

lemma tentLeft {x : ℝ} (h : x ≤ 1/2) : tent x = 2*x :=
  min_eq_left (by linarith)

lemma tentRight {x : ℝ} (h : 1/2 ≤ x) : tent x = 2-2*x :=
  min_eq_right (by linarith)

lemma tentI : MapsTo tent (Set.Icc (0 : ℝ) 1) (Set.Icc (0 : ℝ) 1) := by
  rintro x ⟨hx,hx'⟩
  rcases le_total x (1/2) with h|h
  · rw [tentLeft h]; exact ⟨by linarith,by linarith⟩
  · rw [tentRight h]; exact ⟨by linarith,by linarith⟩

lemma tentDoubleAux {x y : ℝ} (hxy : x ≤ y) (h : InjOn tent (Icc x y)) :
    |tent x - tent y| = 2 * |x-y| := by
  by_cases hy : y ≤ 1/2
  · rw [tentLeft (hxy.trans hy),tentLeft hy,← mul_sub,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<2)]
  by_cases hx : 1/2 ≤ x
  · rw [tentRight hx,tentRight (hx.trans hxy),
      show 2-2*x-(2-2*y) = -(2*(x-y)) by ring,abs_neg,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<2)]
  push Not at hx hy
  let d := min (1/2-x) (y-1/2)
  have hd : 0 < d := lt_min (by linarith) (by linarith)
  have hdx : d ≤ 1/2-x := min_le_left _ _
  have hdy : d ≤ y-1/2 := min_le_right _ _
  have he : tent (1/2-d) = tent (1/2+d) := by
    rw [tentLeft (by linarith : 1/2-d ≤ 1/2), tentRight (by linarith : 1/2 ≤ 1/2+d)]
    ring
  have := h ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩ he
  linarith

lemma tentDouble (x y : ℝ) (h : InjOn tent (uIcc x y)) :
    |tent x - tent y| = 2 * |x-y| := by
  rcases le_total x y with hxy|hxy
  · rw [uIcc_of_le hxy] at h
    exact tentDoubleAux hxy h
  · rw [uIcc_of_ge hxy] at h
    rw [abs_sub_comm,abs_sub_comm x y]
    exact tentDoubleAux hxy h

lemma stretch (n : ℕ) (x y : ℝ) (h : InjOn (tent^[n]) (uIcc x y)) :
    |(tent^[n]) x - (tent^[n]) y| = 2^n * |x-y| := by
  induction n generalizing x y with
  | zero => simp
  | succ n ih =>
    rw [iterate_succ] at h
    have hc : Continuous tent := by unfold tent; fun_prop
    have ht := h.image_of_comp.mono (intermediate_value_uIcc
      (a := x) (b := y) hc.continuousOn)
    rw [iterate_succ_apply,iterate_succ_apply,ih _ _ ht,tentDouble _ _ h.of_comp,pow_succ,mul_assoc]

lemma phiMono : StrictMonoOn phi (Set.Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  have aux (z : ℝ) (hz : z ∈ (Set.Icc (0 : ℝ) 1)) : π/2*z ∈ Icc (-(π/2)) (π/2) := by
    obtain ⟨h0,h1⟩ := hz
    exact ⟨by nlinarith [Real.pi_pos],by nlinarith [Real.pi_pos]⟩
  have h := Real.strictMonoOn_sin (aux x hx) (aux y hy)
    (mul_lt_mul_of_pos_left hxy (by positivity))
  have h0 : 0 ≤ sin (π/2*x) :=
    Real.sin_nonneg_of_nonneg_of_le_pi (mul_nonneg (by positivity) hx.1)
      ((aux x hx).2.trans (by linarith [Real.pi_pos]))
  exact pow_lt_pow_left₀ h h0 (by decide : (2:ℕ) ≠ 0)

lemma phiOnto {x : ℝ} (hx : x ∈ (Set.Icc (0 : ℝ) 1)) : ∃ t ∈ (Set.Icc (0 : ℝ) 1), phi t = x := by
  have hc : Continuous phi := by unfold phi; fun_prop
  apply intermediate_value_Icc zero_le_one hc.continuousOn
  simpa [phi] using hx

lemma conjugate : Semiconj phi tent (logistic 4) := by
  intro x
  have h : phi (tent x) = sin (2*(π/2*x))^2 := by
    unfold phi
    rcases le_total x (1/2) with h|h
    · rw [tentLeft h,show π/2*(2*x) = 2*(π/2*x) by ring]
    · rw [tentRight h,show π/2*(2-2*x) = π-2*(π/2*x) by ring,Real.sin_pi_sub]
  rw [h,Real.sin_two_mul,mul_pow,Real.cos_sq']
  unfold logistic phi
  ring

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section


lemma width (n : ℕ) {a b : ℝ} (ha : a ∈ (Set.Icc (0 : ℝ) 1)) (hb : b ∈ (Set.Icc (0 : ℝ) 1))
    (hg : MapsTo ((logistic 4)^[n+2]) (Icc (phi a) (phi b)) (Icc (phi a) (phi b)))
    {x y : ℝ} (hax : a ≤ x) (hxy : x ≤ y) (hyb : y ≤ b)
    (hi : InjOn ((logistic 4)^[n+2]) (phi '' Icc x y)) :
    4*(y-x) ≤ b-a := by
  have hsub : Icc a b ⊆ (Set.Icc (0 : ℝ) 1) := Icc_subset_Icc ha.1 hb.2
  have hT : MapsTo (tent^[n+2]) (Icc a b) (Icc a b) := by
    intro z hz
    have hz' := hsub hz
    have hφ : phi z ∈ Icc (phi a) (phi b) :=
      ⟨phiMono.monotoneOn ha hz' hz.1,phiMono.monotoneOn hz' hb hz.2⟩
    have h1 := hg hφ
    rw [← conjugate.iterate_right (n+2) z] at h1
    have h₂ := tentI.iterate (n+2) hz'
    exact ⟨(phiMono.le_iff_le ha h₂).mp h1.1, (phiMono.le_iff_le h₂ hb).mp h1.2⟩
  have hJ : Icc x y ⊆ (Set.Icc (0 : ℝ) 1) := (Icc_subset_Icc hax hyb).trans hsub
  have hin : InjOn (tent^[n+2]) (uIcc x y) := by
    rw [uIcc_of_le hxy]
    intro u hu v hv he
    refine phiMono.injOn (hJ hu) (hJ hv)
      (hi (mem_image_of_mem _ hu) (mem_image_of_mem _ hv) ?_)
    rw [← conjugate.iterate_right (n+2) u,← conjugate.iterate_right (n+2) v,he]
  have hx := hT (show x ∈ Icc a b from ⟨hax,hxy.trans hyb⟩)
  have hy := hT (show y ∈ Icc a b from ⟨hax.trans hxy,hyb⟩)
  have hp : (4:ℝ) ≤ 2^(n+2) := by
    rw [pow_add]
    nlinarith [one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2) (n := n)]
  calc
    _ ≤ 2^(n+2)*(y-x) := mul_le_mul_of_nonneg_right hp (sub_nonneg.mpr hxy)
    _ = |(tent^[n+2]) x - (tent^[n+2]) y| := by
      rw [stretch _ _ _ hin,abs_sub_comm x y,abs_of_nonneg (sub_nonneg.mpr hxy)]
    _ ≤ _ := abs_le.mpr ⟨by linarith [hx.1,hy.2],by linarith [hx.2,hy.1]⟩

theorem four : ¬ Depth 1 (logistic 4) 0 1 := by
  rw [Depth]
  rintro ⟨n,a,c,b,ha,hac,hcb,hb,_,hg,ht,_⟩
  obtain ⟨l,hl,rfl⟩ := phiOnto (x := a) ⟨ha,(hac.trans hcb).le.trans hb⟩
  obtain ⟨m,hm,rfl⟩ := phiOnto (x := c) ⟨ha.trans hac.le,hcb.le.trans hb⟩
  obtain ⟨r,hr,rfl⟩ := phiOnto (x := b) ⟨ha.trans (hac.trans hcb).le,hb⟩
  have hlm := (phiMono.lt_iff_lt hl hm).mp hac
  have hmr := (phiMono.lt_iff_lt hm hr).mp hcb
  have hsub : Icc l r ⊆ (Set.Icc (0 : ℝ) 1) := Icc_subset_Icc hl.1 hr.2
  have h₁ : 4*((l+3*m)/4-l) ≤ r-l := by
    apply width n hl hr hg le_rfl (by linarith) (by linarith)
    have hi : InjOn ((logistic 4)^[n+2]) (Icc (phi l) (phi r) ∩ Iio (phi m)) := by
      rcases ht with h|h <;> exact h.1.injOn
    apply hi.mono
    rintro _ ⟨z,⟨hz,hz'⟩,rfl⟩
    have hzI := hsub (show z ∈ Icc l r from ⟨hz,by linarith⟩)
    have h := phiMono hzI hm (by linarith)
    exact ⟨⟨phiMono.monotoneOn hl hzI hz,(h.trans hcb).le⟩,h⟩
  have h₂ : 4*(r-(3*m+r)/4) ≤ r-l := by
    apply width n hl hr hg (by linarith) (by linarith) le_rfl
    have hi : InjOn ((logistic 4)^[n+2]) (Icc (phi l) (phi r) ∩ Ioi (phi m)) := by
      rcases ht with h|h <;> exact h.2.injOn
    apply hi.mono
    rintro _ ⟨z,⟨hz,hz'⟩,rfl⟩
    have hzI := hsub (show z ∈ Icc l r from ⟨by linarith,hz'⟩)
    have h := phiMono hm hzI (by linarith)
    exact ⟨⟨(hac.trans h).le, phiMono.monotoneOn hzI hr hz'⟩,h⟩
  linarith

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {p : ℝ}

lemma logLeft (hp : 0 < p) : StrictMonoOn (logistic p) (Iic (1/2 : ℝ)) := by
  intro x hx y hy h
  change y ≤ (1/2 : ℝ) at hy
  have h' : 0 < (y-x)*(1-y-x) := mul_pos (by linarith) (by linarith)
  unfold logistic
  linarith [mul_pos hp h']

lemma logRight (hp : 0 < p) : StrictAntiOn (logistic p) (Ici (1/2 : ℝ)) := by
  intro x hx y hy h
  change (1/2 : ℝ) ≤ x at hx
  have h' : 0 < (y-x)*(y+x-1) := mul_pos (by linarith) (by linarith)
  unfold logistic
  linarith [mul_pos hp h']

lemma logContinuous (p : ℝ) : Continuous (logistic p) := by
  unfold logistic
  fun_prop

lemma logisticFacts (p : ℝ) (hp : p ∈ Ioc (0:ℝ) 4) :
    Unimodal (logistic p) ∧ Continuous (logistic p) := by
  refine ⟨⟨?_,(1/2 : ℝ),⟨by norm_num,by norm_num⟩,
    (logLeft hp.1).mono (fun _ h => h.2.le),
    (logRight hp.1).mono (fun _ h => h.1.le)⟩,logContinuous p⟩
  rintro x ⟨hx,hx'⟩
  unfold logistic
  exact ⟨mul_nonneg (mul_nonneg hp.1.le hx) (sub_nonneg.mpr hx'),
    by linarith [mul_nonneg hp.1.le (sq_nonneg (x-(1/2 : ℝ))),hp.2]⟩

lemma criticalContinuous (n : ℕ) : Continuous (fun p => (logistic p)^[n] (1/2 : ℝ)) := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
    simp only [iterate_succ_apply']
    exact (continuous_id.mul ih).mul (continuous_const.sub ih)

lemma criticalFour (n : ℕ) : (logistic 4)^[n+2] (1/2 : ℝ) = 0 := by
  rw [iterate_add_apply,show (logistic 4)^[2] (1/2 : ℝ) = 0 by norm_num [iterate_succ_apply,logistic]]
  exact iterate_fixed (by norm_num [logistic] : logistic 4 0 = 0) n

lemma passHalf (h3 : 3 < p) (h4 : p < 4) :
    ∃ n : ℕ, (1/2 : ℝ) ≤ (logistic p)^[n+2] (1/2 : ℝ) := by
  have hp : 0 < p := by linarith
  let x := fun n : ℕ => (logistic p)^[n+2] (1/2 : ℝ)
  have hx : 0 < x 0 := by
    change 0 < logistic p (logistic p (1/2 : ℝ))
    have hh : 0 < logistic p (1/2 : ℝ) := by unfold logistic; positivity
    exact mul_pos (mul_pos hp hh) (by unfold logistic; linarith)
  by_contra! H
  have bound (n : ℕ) : (3/2 : ℝ)^n * x 0 ≤ x n := by
    induction n with
    | zero => simp
    | succ n ih =>
      have hx' : 0 < x n := lt_of_lt_of_le (by positivity) ih
      have hxn : x n < (1/2 : ℝ) := H n
      have hcoef : (3/2:ℝ) ≤ p*(1-x n) := by
        nlinarith [mul_nonneg hp.le (sub_nonneg.mpr hxn.le)]
      have step : x (n+1) = logistic p (x n) :=
        iterate_succ_apply' (logistic p) (n+2) (1/2 : ℝ)
      rw [step,pow_succ]
      unfold logistic
      linarith [mul_le_mul_of_nonneg_right hcoef hx'.le]
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt ((1/2 : ℝ) / x 0) (by norm_num : (1:ℝ) < 3/2)
  exact (H n).not_ge (((div_lt_iff₀ hx).mp hn).le.trans (bound n))

/-- Arbitrarily close to the full map, the critical point returns exactly. -/
lemma returns (ε : ℝ) (hε : 0 < ε) :
    ∃ p ∈ Ioo (max 0 (4-ε)) 4, ∃ n : ℕ, (logistic p)^[n+2] (1/2 : ℝ) = (1/2 : ℝ) := by
  obtain ⟨q,hq,hq'⟩ := exists_between (max_lt (by norm_num : (3:ℝ) < 4)
    (show 4-ε < 4 by linarith))
  obtain ⟨h3,hε'⟩ := max_lt_iff.mp hq
  obtain ⟨n,hn⟩ := passHalf h3 hq'
  obtain ⟨p,⟨hqp,hp⟩,he⟩ := intermediate_value_Icc' hq'.le
    (criticalContinuous (n+2)).continuousOn (show (1/2 : ℝ) ∈ Icc ((logistic 4)^[n+2] (1/2 : ℝ))
      ((logistic q)^[n+2] (1/2 : ℝ)) from ⟨by rw [criticalFour]; norm_num,hn⟩)
  refine ⟨p,⟨max_lt (by linarith) (hε'.trans_le hqp),hp.lt_of_ne ?_⟩,n,he⟩
  rintro rfl
  exact (by norm_num : (0:ℝ) ≠ (1/2 : ℝ)) ((criticalFour n).symm.trans he)

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {p : ℝ}

lemma oneSide {g : ℝ → ℝ} (hc : Continuous g) {U : Set ℝ} (hu : U ∈ 𝓝 (1/2 : ℝ))
    (hm : StrictMonoOn g (U ∩ Ici (1/2 : ℝ)) ∨ StrictAntiOn g (U ∩ Ici (1/2 : ℝ))) :
    ∃ V ∈ 𝓝 (1/2 : ℝ), V ⊆ U ∧ (MapsTo g (V ∩ Ici (1/2 : ℝ)) (Iic (1/2 : ℝ)) ∨ MapsTo g (V ∩ Ici (1/2 : ℝ)) (Ici (1/2 : ℝ))) := by
  rcases lt_trichotomy (g (1/2 : ℝ)) (1/2 : ℝ) with h|h|h
  · refine ⟨U ∩ g ⁻¹' Iio (1/2 : ℝ),inter_mem hu (hc.continuousAt (Iio_mem_nhds h)),
      inter_subset_left,.inl ?_⟩
    exact fun _ hx => (show _ < (1/2 : ℝ) from hx.1.2).le
  · refine ⟨U,hu,Subset.rfl,?_⟩
    have hm' : (1/2 : ℝ) ∈ U ∩ Ici (1/2 : ℝ) := ⟨mem_of_mem_nhds hu,self_mem_Ici⟩
    rcases hm with hm|hm
    · exact .inr fun _ hx => h ▸ hm.monotoneOn hm' hx hx.2
    · exact .inl fun _ hx => h ▸ hm.antitoneOn hm' hx hx.2
  · refine ⟨U ∩ g ⁻¹' Ioi (1/2 : ℝ),inter_mem hu (hc.continuousAt (Ioi_mem_nhds h)),
      inter_subset_left,.inr ?_⟩
    exact fun _ hx => (show (1/2 : ℝ) < _ from hx.1.2).le

lemma rightGerm (hp : 0 < p) (n : ℕ) :
    ∃ U ∈ 𝓝 (1/2 : ℝ), StrictMonoOn ((logistic p)^[n]) (U ∩ Ici (1/2 : ℝ)) ∨
      StrictAntiOn ((logistic p)^[n]) (U ∩ Ici (1/2 : ℝ)) := by
  induction n with
  | zero => exact ⟨univ,univ_mem,.inl strictMonoOn_id⟩
  | succ n ih =>
    obtain ⟨U,hu,hm⟩ := ih
    obtain ⟨V,hv,hsub,hs⟩ := oneSide ((logContinuous p).iterate n) hu hm
    rw [iterate_succ']
    refine ⟨V,hv,?_⟩
    rcases hs with h|h <;> rcases hm with m|m
    · exact .inl ((logLeft hp).comp (m.mono (inter_subset_inter_left _ hsub)) h)
    · exact .inr ((logLeft hp).comp_strictAntiOn (m.mono (inter_subset_inter_left _ hsub)) h)
    · exact .inr ((logRight hp).comp_strictMonoOn (m.mono (inter_subset_inter_left _ hsub)) h)
    · exact .inl ((logRight hp).comp (m.mono (inter_subset_inter_left _ hsub)) h)

/-- Every sufficiently small symmetric interval works for the shape condition. -/
lemma turnsNear (hp : 0 < p) (n : ℕ) :
    ∃ d : ℝ, 0 < d ∧ ∀ δ : ℝ, δ ≤ d →
      Turns ((logistic p)^[n+1]) (Icc ((1/2 : ℝ)-δ) ((1/2 : ℝ)+δ)) (1/2 : ℝ) := by
  obtain ⟨U,hu,h⟩ := rightGerm hp (n+1)
  obtain ⟨a,b,⟨ha,hb⟩,hs⟩ := mem_nhds_iff_exists_Ioo_subset.mp hu
  refine ⟨(b-(1/2 : ℝ))/2,by linarith,?_⟩
  intro δ hδ
  have hR : Icc ((1/2 : ℝ)-δ) ((1/2 : ℝ)+δ) ∩ Ioi (1/2 : ℝ) ⊆ U ∩ Ici (1/2 : ℝ) := by
    rintro x ⟨⟨_,hx⟩,hx'⟩
    change (1/2 : ℝ) < x at hx'
    exact ⟨hs ⟨ha.trans hx',by linarith⟩,hx'.le⟩
  have hL : MapsTo (fun x : ℝ => 1-x) (Icc ((1/2 : ℝ)-δ) ((1/2 : ℝ)+δ) ∩ Iio (1/2 : ℝ)) (U ∩ Ici (1/2 : ℝ)) := by
    rintro x ⟨⟨hx,_⟩,hx'⟩
    change x < (1/2 : ℝ) at hx'
    exact ⟨hs ⟨by linarith,by linarith⟩,show (1/2 : ℝ) ≤ 1-x by linarith⟩
  have symm (x : ℝ) : ((logistic p)^[n+1]) (1-x) = ((logistic p)^[n+1]) x := by
    rw [iterate_succ_apply,iterate_succ_apply]
    congr 1
    unfold logistic
    ring
  rcases h with hm|hm
  · refine .inr ⟨?_,hm.mono hR⟩
    intro x hx y hy hxy
    rw [← symm y,← symm x]
    exact hm (hL hy) (hL hx) (by linarith)
  · refine .inl ⟨?_,hm.mono hR⟩
    intro x hx y hy hxy
    rw [← symm y,← symm x]
    exact hm (hL hy) (hL hx) (by linarith)

end
end TurnTest

namespace TurnTest
open OMA.S_mo_347886
open Set Filter Topology Metric Real Function
open scoped Topology
noncomputable section

variable {p : ℝ}

lemma lip (hp : 0 < p) {x y : ℝ} (hx : x ∈ (Set.Icc (0 : ℝ) 1)) (hy : y ∈ (Set.Icc (0 : ℝ) 1)) :
    |logistic p x - logistic p y| ≤ p*|x-y| := by
  have h : |1-x-y| ≤ 1 := abs_le.mpr ⟨by linarith [hx.2,hy.2],by linarith [hx.1,hy.1]⟩
  rw [show logistic p x - logistic p y = p*(x-y)*(1-x-y) by unfold logistic; ring,
    abs_mul, abs_mul, abs_of_pos hp]
  exact mul_le_of_le_one_right (by positivity) h

/-- The quadratic first step beats all the subsequent Lipschitz factors. -/
lemma quad (hp : p ∈ Ioc (0:ℝ) 4) {x : ℝ} (hx : x ∈ (Set.Icc (0 : ℝ) 1)) (n : ℕ) :
    |(logistic p)^[n+1] x - (logistic p)^[n+1] (1/2 : ℝ)| ≤ p^(n+1)*(x-(1/2 : ℝ))^2 := by
  induction n with
  | zero =>
    rw [zero_add,iterate_one,pow_one,
      show logistic p x - logistic p (1/2 : ℝ) = -(p*(x-(1/2 : ℝ))^2) by unfold logistic; ring,abs_neg]
    exact (abs_of_nonneg (mul_nonneg hp.1.le (sq_nonneg _))).le
  | succ n ih =>
    rw [iterate_succ_apply' _ (n+1),iterate_succ_apply' _ (n+1), pow_succ' _ (n+1),mul_assoc]
    have hm := (logisticFacts p hp).1.1.iterate (n+1)
    exact (lip hp.1 (hm hx) (hm (show (1/2 : ℝ) ∈ (Set.Icc (0 : ℝ) 1) from ⟨by norm_num, by norm_num⟩))).trans
      (mul_le_mul_of_nonneg_left ih hp.1.le)

lemma small (hp : p ∈ Ioc (0:ℝ) 4) {m : ℕ} (hm : 0 < m) (hfix : (logistic p)^[m] (1/2 : ℝ) = (1/2 : ℝ))
    {l r : ℝ} (hl : l < (1/2 : ℝ)) (hr : (1/2 : ℝ) < r) :
    ∃ a b : ℝ, l < a ∧ a < (1/2 : ℝ) ∧ (1/2 : ℝ) < b ∧ b < r ∧
      MapsTo ((logistic p)^[m]) (Icc a b) (Icc a b) ∧
      Turns ((logistic p)^[m]) (Icc a b) (1/2 : ℝ) := by
  obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm.ne'
  obtain ⟨d,hd,hshape⟩ := turnsNear hp.1 n
  have hpos := hp.1
  have hmin : 0 < min (min ((1/2 : ℝ)-l) (r-(1/2 : ℝ))) (min d (min (1/2 : ℝ) (1 / p^(n+1)))) :=
    lt_min (lt_min (by linarith) (by linarith)) (lt_min hd (lt_min (by norm_num) (by positivity)))
  obtain ⟨δ,hδ,hδ'⟩ := exists_between hmin
  simp only [lt_min_iff] at hδ'
  obtain ⟨⟨h1,h2⟩,h3,h4,h5⟩ := hδ'
  refine ⟨(1/2 : ℝ)-δ,(1/2 : ℝ)+δ,by linarith,by linarith,by linarith,by linarith,?_,hshape δ h3.le⟩
  rintro x ⟨hxl,hxr⟩
  have H := quad hp (show x ∈ (Set.Icc (0 : ℝ) 1) from ⟨by linarith,by linarith⟩) n
  rw [hfix] at H
  have hpow : p^(n+1) * δ ≤ 1 := by
    rw [mul_comm]
    exact ((lt_div_iff₀ (by positivity)).mp h5).le
  have hsq : (x-(1/2 : ℝ))^2 ≤ δ*δ := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hxl) (sub_nonneg.mpr hxr)]
  have hh : |(logistic p)^[n+1] x-(1/2 : ℝ)| ≤ δ := calc
    _ ≤ _ := H
    _ ≤ p^(n+1)*(δ*δ) := mul_le_mul_of_nonneg_left hsq (by positivity)
    _ ≤ δ := by rw [← mul_assoc]; exact mul_le_of_le_one_left hδ.le hpow
  exact ⟨by linarith [(abs_le.mp hh).1],by linarith [(abs_le.mp hh).2]⟩

lemma canRepeat (hp : p ∈ Ioc (0:ℝ) 4) (k : ℕ) {d n : ℕ} (hd : 0 < d)
    (hfix : (logistic p)^[d*(n+2)] (1/2 : ℝ) = (1/2 : ℝ)) {l r : ℝ} (hl : l < (1/2 : ℝ)) (hr : (1/2 : ℝ) < r) :
    Depth k ((logistic p)^[d]) l r := by
  induction k generalizing d n l r with
  | zero => simp [Depth]
  | succ k ih =>
    have hm : 0 < d*(n+2) := by positivity
    obtain ⟨a,b,hla,hac,hcb,hbr,hg,ht⟩ := small hp hm hfix hl hr
    rw [Depth]
    refine ⟨n,a,(1/2 : ℝ),b,hla.le,hac,hcb,hbr.le,.inl hla,?_⟩
    rw [← iterate_mul]
    refine ⟨hg,ht,ih (n := 0) hm ?_ hac hcb⟩
    rw [iterate_mul]
    exact iterate_fixed hfix _

theorem allNear (ε : ℝ) (hε : 0 < ε) :
    ∃ p ∈ Ioo (max 0 (4-ε)) 4, ∀ k, Depth k (logistic p) 0 1 := by
  obtain ⟨p,⟨hp,hp'⟩,n,hn⟩ := returns ε hε
  refine ⟨p,⟨hp,hp'⟩,?_⟩
  intro k
  exact canRepeat (p := p) ⟨(max_lt_iff.mp hp).1,hp'.le⟩ k (d := 1) (n := n) (by decide)
    (by simpa only [one_mul] using hn) (by norm_num) (by norm_num)

end
end TurnTest

theorem OMA.solution : type_of% @OMA.S_mo_347886.main := by
  exact ⟨fun f hf => ⟨TurnTest.makeNet f hf, TurnTest.criterion f hf⟩,
    TurnTest.logisticFacts, TurnTest.four, TurnTest.allNear⟩

