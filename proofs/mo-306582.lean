import OMAStatements.S_mo_306582

namespace Packing
open OMA.S_mo_306582
open Filter Ordinal
open scoped Classical
noncomputable section

/-!
# A perimeter obstruction with arbitrary siblings

A drawing has uniformly bounded size for each fixed set, even allowing cavities.
In fact every occupied row or column has a boundary site, so it occurs already
in the two-layer enlargement of the children. A singleton tower is forced to be
a square. Inside a square parent, one of the two vertical sides must miss the
enlarged tower, or no other child fits. All the sites on that side therefore
have to be supplied by the other children, whose combined capacity is bounded.

Credit to @ihor-sokoliuk for the earlier idea of a huge tower with small siblings
under a condition on the internal gaps. Here only the outer boundary is used.
-/
-- uses note #644788

variable {p q : Pixel} {s r : ℕ} {U F : Shape}

lemma mem_box :
    q ∈ box p s ↔ (p.1 ≤ q.1 ∧ q.1 ≤ p.1 + s) ∧ (p.2 ≤ q.2 ∧ q.2 ≤ p.2 + s) := by
  simp only [box, Finset.mem_product, Finset.mem_Icc]

lemma mem_block :
    q ∈ block p r ↔ (p.1 - r ≤ q.1 ∧ q.1 ≤ p.1 + r) ∧
      (p.2 - r ≤ q.2 ∧ q.2 ≤ p.2 + r) := by
  unfold block
  rw [mem_box]
  simp only [Nat.cast_mul,Nat.cast_ofNat]
  omega

lemma card_block (p : Pixel) (r : ℕ) : (block p r).card = (2*r+1)*(2*r+1) := by
  unfold block box
  rw [Finset.card_product,Int.card_Icc,Int.card_Icc]
  simp only [Nat.cast_mul,Nat.cast_ofNat]
  congr 1 <;> omega

lemma card_pad (U : Shape) : (pad 2 U).card ≤ U.card * 25 := by
  apply Finset.card_biUnion_le.trans
  simp [card_block]

lemma self_pad (r : ℕ) : U ⊆ pad r U :=
  fun q h => Finset.mem_biUnion.mpr ⟨q,h,mem_block.mpr (by omega)⟩

lemma pad_block (p : Pixel) (r : ℕ) : pad 2 (block p r) = block p (r+2) := by
  ext q
  constructor
  · intro h
    obtain ⟨z,hz,hq⟩ := Finset.mem_biUnion.mp h
    rw [mem_block] at hz hq ⊢
    omega
  · intro h
    rw [mem_block] at h
    let z := (max (p.1-r) (min q.1 (p.1+r)), max (p.2-r) (min q.2 (p.2+r)))
    refine Finset.mem_biUnion.mpr ⟨z,?_,?_⟩ <;> rw [mem_block] <;> dsimp [z] <;> omega

lemma wall_col (h : wallFit U F) : F.image Prod.fst ⊆ (pad 2 U).image Prod.fst := by
  intro x hx
  obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hx
  obtain ⟨q,hq,he⟩ := (F.filter fun t => t.1 = p.1).exists_max_image Prod.snd
    ⟨p,Finset.mem_filter.mpr ⟨hp,rfl⟩⟩
  obtain ⟨h1,h2⟩ := Finset.mem_filter.mp hq
  refine Finset.mem_image.mpr ⟨q,h.2 q h1 ⟨(q.1,q.2+1),mem_block.mpr (by dsimp; omega),?_⟩,h2⟩
  intro hn
  have hh := he (q.1,q.2+1) (Finset.mem_filter.mpr ⟨hn,h2⟩)
  dsimp at hh
  omega

lemma wall_row (h : wallFit U F) : F.image Prod.snd ⊆ (pad 2 U).image Prod.snd := by
  intro y hy
  obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hy
  obtain ⟨q,hq,he⟩ := (F.filter fun t => t.2 = p.2).exists_max_image Prod.fst
    ⟨p,Finset.mem_filter.mpr ⟨hp,rfl⟩⟩
  obtain ⟨h1,h2⟩ := Finset.mem_filter.mp hq
  refine Finset.mem_image.mpr ⟨q,h.2 q h1 ⟨(q.1+1,q.2),mem_block.mpr (by dsimp; omega),?_⟩,h2⟩
  intro hn
  have hh := he (q.1+1,q.2) (Finset.mem_filter.mpr ⟨hn,h2⟩)
  dsimp at hh
  omega

lemma area_bound (h : wallFit U F) : F.card ≤ (U.card * 25) * (U.card * 25) := by
  have hi : F ⊆ (pad 2 U).image Prod.fst ×ˢ (pad 2 U).image Prod.snd :=
    fun _ hp => Finset.mem_product.mpr
      ⟨wall_col h (Finset.mem_image_of_mem _ hp),wall_row h (Finset.mem_image_of_mem _ hp)⟩
  apply (Finset.card_le_card hi).trans
  rw [Finset.card_product]
  exact Nat.mul_le_mul (Finset.card_image_le.trans (card_pad U))
    (Finset.card_image_le.trans (card_pad U))

lemma wall_block (h : wallFit (block p r) F) : F = block p (r+2) := by
  apply Finset.Subset.antisymm _ (by rw [← pad_block]; exact h.1)
  intro q hq
  obtain ⟨a,ha,he⟩ := Finset.mem_image.mp (wall_col h (Finset.mem_image_of_mem _ hq))
  obtain ⟨b,hb,hf⟩ := Finset.mem_image.mp (wall_row h (Finset.mem_image_of_mem _ hq))
  rw [pad_block,mem_block] at ha hb
  exact mem_block.mpr ⟨he ▸ ha.1,hf ▸ hb.2⟩
end
end Packing

namespace Packing
open OMA.S_mo_306582
open Filter Ordinal
open scoped Classical
noncomputable section

variable {p q : Pixel} {r s : ℕ} {U F : Shape}

lemma block_bounds (h : block q r ⊆ box p s) :
    (p.1 ≤ q.1 - r ∧ q.1 + r ≤ p.1 + s) ∧
    (p.2 ≤ q.2 - r ∧ q.2 + r ≤ p.2 + s) := by
  have a := mem_box.mp (h (show (q.1-r,q.2-r) ∈ block q r from mem_block.mpr (by dsimp; omega)))
  have b := mem_box.mp (h (show (q.1+r,q.2+r) ∈ block q r from mem_block.mpr (by dsimp; omega)))
  exact ⟨⟨a.1.1,b.1.2⟩,a.2.1,b.2.2⟩

lemma pad_union (F U : Shape) : pad 2 (F ∪ U) = pad 2 F ∪ pad 2 U := by
  ext p
  simp only [pad,Finset.mem_biUnion,Finset.mem_union]
  grind

lemma side_wall (h : wallFit U (box p s)) {x y : ℤ}
    (hx : x = p.1 ∨ x = p.1 + s) (hy : y ∈ Finset.Icc p.2 (p.2+s)) :
    (x,y) ∈ pad 2 U := by
  rw [Finset.mem_Icc] at hy
  apply h.2 _ (mem_box.mpr (by dsimp; omega))
  rcases hx with rfl|rfl
  · exact ⟨(p.1-1,y),mem_block.mpr (by dsimp; omega),by rw [mem_box]; dsimp; omega⟩
  · exact ⟨(p.1+s+1,y),mem_block.mpr (by dsimp; omega),by rw [mem_box]; dsimp; omega⟩

/-- One large square child forces the remaining children to supply a whole side.
Even the very rough capacity bound 25 sites per other occupied pixel suffices. -/
lemma side_bound (h : wallFit (block q r ∪ U) (box p s))
    (hne : U.Nonempty) (hd : Disjoint (block q r) U) : 2*r+5 ≤ U.card * 25 := by
  have h0 := h.1
  rw [pad_union,pad_block] at h0
  have hb := block_bounds (Finset.union_subset_iff.mp h0).1
  obtain ⟨v,hv⟩ := hne
  have hn : v ∉ block q r := fun e => Finset.disjoint_left.mp hd e hv
  rw [mem_block] at hn
  have hvb : block v 2 ⊆ box p s := fun _ hw =>
    (Finset.union_subset_iff.mp h0).2 (Finset.mem_biUnion.mpr ⟨v,hv,hw⟩)
  have hvs := block_bounds hvb
  have hs : 2*r+4 < s := by omega
  obtain ⟨x,hx,ho⟩ : ∃ x : ℤ, (x = p.1 ∨ x = p.1+s) ∧
      (x < q.1 - (r+2:ℕ) ∨ q.1 + (r+2:ℕ) < x) := by
    by_cases h' : p.1 < q.1 - (r+2:ℕ)
    · exact ⟨_,Or.inl rfl,Or.inl h'⟩
    · exact ⟨_,Or.inr rfl,Or.inr (by omega)⟩
  have hall : Finset.Icc p.2 (p.2+s) ⊆ (pad 2 U).image Prod.snd := by
    intro y hy
    have hw := side_wall h hx hy
    rw [pad_union,pad_block,Finset.mem_union,mem_block] at hw
    exact Finset.mem_image.mpr ⟨(x,y),hw.resolve_left (by dsimp; omega),rfl⟩
  have hc := (Finset.card_le_card hall).trans (Finset.card_image_le.trans (card_pad U))
  rw [Int.card_Icc] at hc
  omega
end
end Packing

namespace Packing
open OMA.S_mo_306582
open Filter Ordinal
open scoped Classical
noncomputable section

variable {A : HFSet} {b : Bool} {F : Shape}

lemma occupied (h : Drawing b A F) : F.Nonempty := by
  induction h with
  | atom p => exact ⟨p,mem_block.mpr (by omega)⟩
  | enclose A E f F hn _ _ _ hw _ ih =>
    obtain ⟨x,hx⟩ := hn
    obtain ⟨p,hp⟩ := ih x hx
    exact ⟨p,hw.1 (self_pad 2 (Finset.mem_biUnion.mpr ⟨x,hx,hp⟩))⟩

lemma children {A : HFSet} (ha : A.Nonempty) (h : Drawing b A F) :
    ∃ (E : Finset HFSet) (f : HFSet → Shape),
      (∀ x, x ∈ A ↔ x ∈ E) ∧ (∀ x ∈ E, Drawing b x (f x)) ∧
      (∀ x ∈ E, ∀ y ∈ E, x ≠ y → Disjoint (f x) (pad 1 (f y))) ∧
      wallFit (E.biUnion f) F := by
  cases h with
  | atom p => obtain ⟨x,hx⟩ := ha; exact (ZFSet.notMem_empty x hx).elim
  | enclose A E f F _ hE hh hd hw _ => exact ⟨E,f,hE,hh,hd,hw⟩

lemma tower_shape (n : ℕ) (h : Drawing b (tower n) F) :
    ∃ q : Pixel, F = block q (2*n+1) := by
  induction n generalizing F with
  | zero =>
    rw [tower] at h
    cases h with
    | atom p => exact ⟨p,rfl⟩
    | enclose A E f F hn hE _ _ _ _ =>
      obtain ⟨x,hx⟩ := hn
      exact (ZFSet.notMem_empty x ((hE x).mpr hx)).elim
  | succ n ih =>
    rw [tower] at h
    obtain ⟨E,f,he,hf,_,hw⟩ := children (show ({tower n} : HFSet).Nonempty from
      ⟨tower n,ZFSet.mem_singleton.mpr rfl⟩) h
    obtain ⟨q,hq⟩ := ih (hf _ ((he _).mp (ZFSet.mem_singleton.mpr rfl)))
    have he' : E = {tower n} := by
      ext x
      rw [← he,ZFSet.mem_singleton,Finset.mem_singleton]
    rw [he',Finset.singleton_biUnion,hq] at hw
    exact ⟨q,by rw [wall_block hw,show 2*n+1+2 = 2*(n+1)+1 by omega]⟩

def BoundedShape (A : HFSet) :=
  ∃ B : ℕ, ∀ b F, Drawing b A F → F.card ≤ B

lemma family_bound (E : Finset HFSet) (h : ∀ x ∈ E, BoundedShape x) :
    ∃ M : ℕ, ∀ (b : Bool) (f : HFSet → Shape),
      (∀ x ∈ E, Drawing b x (f x)) → (E.biUnion f).card ≤ M := by
  unfold BoundedShape at h
  choose! B hb using h
  refine ⟨∑ x ∈ E, B x,?_⟩
  intro b f hf
  exact Finset.card_biUnion_le.trans (Finset.sum_le_sum fun x hx => hb x hx b _ (hf x hx))

/-- A fixed set has a uniform size bound even if its representations vary. -/
lemma bounded_shape (A : HFSet) : BoundedShape A := by
  induction A using ZFSet.inductionOn with
  | _ A ih =>
    by_cases h : ∃ E : Finset HFSet, ∀ x, x ∈ A ↔ x ∈ E
    · obtain ⟨E,hE⟩ := h
      obtain ⟨M,hM⟩ := family_bound E fun x hx => ih x ((hE x).mpr hx)
      refine ⟨max 9 (M*25*(M*25)),?_⟩
      intro b F hf
      cases hf with
      | atom p => rw [card_block]; exact le_max_left _ _
      | enclose A S f F _ hS hg _ hw _ =>
        have hSE : S = E := by ext x; rw [← hS,← hE]
        subst S
        have hle := Nat.mul_le_mul_right 25 (hM b f hg)
        exact (area_bound hw).trans ((Nat.mul_le_mul hle hle).trans (le_max_right _ _))
    · refine ⟨0,?_⟩
      intro b F hf
      exfalso
      apply h
      cases hf with
      | atom p => exact ⟨∅,by simp⟩
      | enclose A E f F _ he _ _ _ _ => exact ⟨E,he⟩
end
end Packing

namespace Packing
open OMA.S_mo_306582
open Filter Ordinal
open scoped Classical
noncomputable section

variable {A : HFSet}

lemma tower_rank (k : ℕ) : (tower k).rank = (k : Ordinal.{0}) := by
  induction k with
  | zero => rw [tower,ZFSet.rank_empty,Nat.cast_zero]
  | succ k h => rw [tower,ZFSet.rank_singleton,h]; exact (Nat.cast_add_one k).symm

lemma fresh (ha : hereditarilyFinite A) : ∀ᶠ k : ℕ in atTop, tower k ∉ A := by
  obtain ⟨n,hn⟩ := Ordinal.lt_omega0.mp (ZFSet.mem_vonNeumann.mp ha)
  filter_upwards [eventually_ge_atTop n] with k hk
  intro h
  have hh := ZFSet.rank_lt_of_mem h
  rw [tower_rank,hn] at hh
  exact (not_lt.mpr (by exact_mod_cast hk : (n : Ordinal.{0}) ≤ k)) hh

lemma uniform_bound (A : HFSet) :
    ∃ M : ℕ, ∀ (E : Finset HFSet), (∀ x, x ∈ A ↔ x ∈ E) →
    ∀ (b : Bool) (f : HFSet → Shape),
      (∀ x ∈ E, Drawing b x (f x)) → (E.biUnion f).card ≤ M := by
  by_cases h : ∃ E : Finset HFSet, ∀ x, x ∈ A ↔ x ∈ E
  · obtain ⟨E,hE⟩ := h
    obtain ⟨M,hM⟩ := family_bound E (fun x _ => bounded_shape x)
    refine ⟨M,fun S hS => ?_⟩
    have : S = E := by ext x; rw [← hS,← hE]
    rwa [this]
  · exact ⟨0,fun E hE => (h ⟨E,hE⟩).elim⟩

lemma spoil (ha : hereditarilyFinite A) (hne : A.Nonempty) :
    ∀ᶠ k : ℕ in atTop, tower k ∉ A ∧
      ∀ b : Bool, ¬ Square b (insert (tower k) A) := by
  obtain ⟨M,hM⟩ := uniform_bound A
  filter_upwards [fresh ha,eventually_ge_atTop (M*25)] with k hk hkm
  refine ⟨hk,?_⟩
  rintro b ⟨p,s,h⟩
  obtain ⟨E,f,he,hf,hd,hw⟩ := children (ZFSet.insert_nonempty _ _) h
  have ht : tower k ∈ E := (he _).mp (ZFSet.mem_insert _ _)
  obtain ⟨q,hq⟩ := tower_shape k (hf _ ht)
  let S := E.erase (tower k)
  have hs : ∀ x, x ∈ A ↔ x ∈ S := by
    intro x
    rw [show S = E.erase (tower k) by rfl,Finset.mem_erase,← he,ZFSet.mem_insert_iff]
    constructor
    · intro hx
      exact ⟨fun e => hk (e ▸ hx),Or.inr hx⟩
    · exact fun h' => h'.2.resolve_left h'.1
  have hcap := hM S hs b f fun x hx => hf x (Finset.mem_of_mem_erase hx)
  have hu : (S.biUnion f).Nonempty := by
    obtain ⟨y,hy⟩ := hne
    have hy' := (hs y).mp hy
    obtain ⟨u,hu⟩ := occupied (hf y (Finset.mem_of_mem_erase hy'))
    exact ⟨u,Finset.mem_biUnion.mpr ⟨y,hy',hu⟩⟩
  have hd' : Disjoint (block q (2*k+1)) (S.biUnion f) := by
    rw [← hq]
    apply Finset.disjoint_left.mpr
    intro u h1 h2
    obtain ⟨y,hy,hyu⟩ := Finset.mem_biUnion.mp h2
    obtain ⟨hyt,hye⟩ := Finset.mem_erase.mp hy
    exact Finset.disjoint_left.mp (hd _ ht y hye (Ne.symm hyt)) h1 (self_pad 1 hyu)
  have hE : E.biUnion f = block q (2*k+1) ∪ S.biUnion f := by
    calc
      _ = (insert (tower k) S).biUnion f := by rw [Finset.insert_erase ht]
      _ = _ := by rw [Finset.biUnion_insert,hq]
  rw [hE] at hw
  have := side_bound hw hu hd'
  omega
end
end Packing

namespace Packing
open OMA.S_mo_306582
open Filter Ordinal
open scoped Classical
noncomputable section

lemma every_size (n : ℕ) (hn : 2 ≤ n) :
    ∃ A : HFSet, hereditarilyFinite A ∧ {x : HFSet | x ∈ A}.ncard = n ∧
      ∀ b : Bool, ¬ Square b A := by
  let f : Fin (n-1) → HFSet := fun i => tower i.val
  let A := ZFSet.range f
  have he : {x : HFSet | x ∈ A} = Set.range f := Set.ext fun _ => ZFSet.mem_range
  have hi : Function.Injective f := by
    intro i j h
    have hr := congrArg ZFSet.rank h
    dsimp only [f] at hr
    rw [tower_rank,tower_rank] at hr
    exact Fin.ext (by exact_mod_cast hr)
  have ha : A.rank ≤ (n : Ordinal.{0}) := by
    apply ZFSet.rank_le_iff.mpr
    intro x hx
    obtain ⟨i,rfl⟩ := ZFSet.mem_range.mp hx
    dsimp [f]
    rw [tower_rank]
    exact_mod_cast (by omega : i.val < n)
  have hf : hereditarilyFinite A :=
    ZFSet.mem_vonNeumann.mpr (lt_of_le_of_lt ha (Ordinal.natCast_lt_omega0 _))
  have hne : A.Nonempty := ⟨_, ZFSet.mem_range_self (f := f) ⟨0,by omega⟩⟩
  obtain ⟨k,hk,hnot⟩ := (spoil hf hne).exists
  refine ⟨insert (tower k) A,?_,?_,hnot⟩
  · rw [hereditarilyFinite,ZFSet.mem_vonNeumann,ZFSet.rank_insert,tower_rank,max_lt_iff]
    exact ⟨by exact Ordinal.natCast_lt_omega0.{0} (k+1),
      ZFSet.mem_vonNeumann.mp hf⟩
  · have hh : {x : HFSet | x ∈ insert (tower k) A} =
        insert (tower k) {x : HFSet | x ∈ A} := Set.ext fun _ => ZFSet.mem_insert_iff
    have hfin : {x : HFSet | x ∈ A}.Finite := he.symm ▸ Set.finite_range f
    rw [hh,Set.ncard_insert_of_notMem (show tower k ∉ {x : HFSet | x ∈ A} from hk) hfin,
      he,Set.ncard_range_of_injective hi,Nat.card_fin]
    omega
end
end Packing

theorem OMA.solution : type_of% @OMA.S_mo_306582.main := by
  exact ⟨Packing.every_size,fun _ => Packing.spoil⟩

