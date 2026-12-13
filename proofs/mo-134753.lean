import OMAStatements.S_mo_134753

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

/-!
The critical feature is the asymmetry at the bottom of a very narrow
rectangular notch pointing downwards. Looking to the left, a point needs
to clear only a quarter of the width in height. Looking to the right, it
needs to rise by a whole unit. Widths decrease very fast. A second staircase,
on the top of the polygon, limits the slope in the other direction.

X is the abscissa of a left lip, B its height. The last X is the right
edge of the gallery. The i-th notch has width w, reciprocal to M.
-/

def X (i : ℕ) : ℝ := 4*i+2
def B (i : ℕ) : ℝ := (i : ℝ)+1
def M (n i : ℕ) : ℝ := (100*X n)^(i+1)
def w (n i : ℕ) : ℝ := 1/M n i

def Block (i : ℕ) (x : ℝ) : Prop := X i - 2 ≤ x ∧ x < X i + 2

/-- At a join of blocks we use the height of the right block. Both
vertical sides at a notch belong to the gallery, down to its bottom. -/
structure Slice (n i : ℕ) (x y : ℝ) : Prop where
  high : y ≤ 10*M n i
  low : B i - w n i/4 ≤ y
  before : x < X i → B i ≤ y
  after : X i + w n i < x → B i + 1 ≤ y
  last : i = n → B i ≤ y

def gallery (n : ℕ) : Set Point :=
  {p | p.1 ≤ X n ∧ ∃ i ≤ n, Block i p.1 ∧ Slice n i p.1 p.2}

variable {i j n : ℕ} {x y : ℝ}

lemma Xge (i : ℕ) : 2 ≤ X i := by unfold X; linarith [Nat.cast_nonneg (α := ℝ) i]

lemma Xgap (h : i < j) : X i + 4 ≤ X j := by
  have : (i:ℝ)+1 ≤ (j:ℝ) := by exact_mod_cast h
  unfold X
  linarith

lemma Xmono (h : i ≤ j) : X i ≤ X j := by
  unfold X
  gcongr

lemma Bge (i : ℕ) : 1 ≤ B i := by unfold B; simp

lemma Bgap (h : i < j) : B i + 1 ≤ B j := by
  have : (i:ℝ)+1 ≤ (j:ℝ) := by exact_mod_cast h
  unfold B
  linarith

lemma Bsmall (h : i ≤ n) : B i + 1 ≤ X n := by
  have : (i:ℝ) ≤ n := by exact_mod_cast h
  unfold B X
  linarith [Nat.cast_nonneg (α := ℝ) i]

lemma Mbig (n i : ℕ) : 100 * X n ≤ M n i := by
  unfold M
  have h : 1 ≤ 100 * X n := by linarith [Xge n]
  simpa only [pow_one] using pow_le_pow_right₀ h (show 1 ≤ i+1 by omega)

lemma Mpos (n i : ℕ) : 0 < M n i := by linarith [Mbig n i,Xge n]

lemma Mmono (n : ℕ) (h : i ≤ j) : M n i ≤ M n j :=
  pow_le_pow_right₀ (by linarith [Xge n] : 1 ≤ 100 * X n) (Nat.add_le_add_right h 1)

lemma Mgap (n : ℕ) (h : i < j) : 100 * X n * M n i ≤ M n j := by
  have hh := Mmono n (show i+1 ≤ j from h)
  unfold M at *
  rwa [pow_succ'] at hh

lemma Msep (n : ℕ) (h : i < j) : X n + 10 * M n i * X n < M n j / 2 := by
  have aux : X n ≤ X n * M n i := le_mul_of_one_le_right
    (by linarith [Xge n]) (by linarith [Xge n,Mbig n i])
  linarith only [aux,Mgap n h,Xge n]

lemma Mstrict (n : ℕ) (h : i < j) : M n i < M n j := by
  linarith [Mgap n h, mul_le_mul_of_nonneg_right (Xge n) (Mpos n i).le,Mpos n i]

lemma wpos (n i : ℕ) : 0 < w n i := one_div_pos.mpr (Mpos n i)

lemma wsmall (n i : ℕ) : w n i < 1/2 := by
  unfold w
  exact one_div_lt_one_div_of_lt (by norm_num) (by linarith [Mbig n i,Xge n])

lemma Mw (n i : ℕ) : M n i * w n i = 1 := by
  rw [w,mul_one_div,div_self (Mpos n i).ne']

lemma Block.nonneg (h : Block i x) : 0 ≤ x := by linarith [h.1,Xge i]

lemma Block.ordered (hi : Block i x) (hj : Block j y) (h : x ≤ y) : i ≤ j := by
  by_contra! h'
  linarith [hi.1,hj.2,Xgap h']

lemma atBlock (hx : 0 ≤ x) (hx' : x ≤ X n) : ∃ i ≤ n, Block i x := by
  refine ⟨⌊x/4⌋₊,?_,?_⟩
  · apply Nat.le_of_lt_succ
    rw [Nat.floor_lt (by positivity),Nat.cast_succ]
    unfold X at hx'
    linarith
  · unfold Block X
    constructor
    · linarith [Nat.floor_le (by positivity : (0:ℝ) ≤ x/4)]
    · linarith [Nat.lt_floor_add_one (x/4)]

lemma readSlice {p : Point} (hp : p ∈ gallery n) (hi : Block i p.1) :
    Slice n i p.1 p.2 := by
  obtain ⟨_,j,_,hj,h⟩ := hp
  rwa [le_antisymm (hi.ordered hj le_rfl) (hj.ordered hi le_rfl)]

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

/-- The entries are the left cut, bottom and top of each column. -/
def stage (n k : ℕ) : ℝ × ℝ × ℝ :=
  let i := k/3
  if k%3 = 0 then (X i-2,B i,10*M n i)
  else if k%3 = 1 then (X i,B i-w n i/4,10*M n i)
  else (X i+w n i,B i+1,10*M n i)

def column (n k : ℕ) : Set Point :=
  Icc (stage n k).1 (stage n (k+1)).1 ×ˢ Icc (stage n k).2.1 (stage n k).2.2

lemma stageA (n i : ℕ) : stage n (3*i) = (X i-2,B i,10*M n i) := by
  simp [stage,show 3*i/3 = i by omega,show 3*i%3 = 0 by omega]

lemma stageB (n i : ℕ) : stage n (3*i+1) = (X i,B i-w n i/4,10*M n i) := by
  simp [stage,show (3*i+1)/3 = i by omega,show (3*i+1)%3 = 1 by omega]

lemma stageC (n i : ℕ) : stage n (3*i+2) = (X i+w n i,B i+1,10*M n i) := by
  simp [stage,show (3*i+2)/3 = i by omega,show (3*i+2)%3 = 2 by omega]

lemma stageD (n i : ℕ) : stage n (3*i+2+1) = (X i+2,B i+1,10*M n (i+1)) := by
  rw [show 3*i+2+1 = 3*(i+1) by omega,stageA]
  simp only [X,B,Nat.cast_add,Nat.cast_one, Prod.mk.injEq]
  constructor <;> first | ring | simp

lemma indices (k : ℕ) : ∃ i, k = 3*i ∨ k = 3*i+1 ∨ k = 3*i+2 :=
  ⟨k/3,by omega⟩

lemma ranges {n k : ℕ} (h : k < 3*n+1) :
    (stage n k).1 < (stage n (k+1)).1 ∧ (stage n k).2.1 < 2*X n ∧
    2*X n < (stage n k).2.2 := by
  obtain ⟨i,hi⟩ := indices k
  have hi' : i ≤ n := by omega
  have top : 2*X n < 10*M n i := by linarith [Xge n,Mbig n i]
  have bot : B i+1 < 2*X n := by linarith [Xge n,Bsmall hi']
  rcases hi with rfl|rfl|rfl
  · rw [stageA,stageB]
    exact ⟨sub_lt_self _ (by norm_num), by dsimp; linarith, top⟩
  · rw [stageB,stageC]
    exact ⟨lt_add_of_pos_right _ (wpos n i), by dsimp; linarith [wpos n i], top⟩
  · rw [stageC,stageD]
    exact ⟨by dsimp; linarith [wsmall n i],bot,top⟩

lemma seam (n k : ℕ) :
    ((stage n k).2.1 ≠ (stage n (k+1)).2.1 ∧ (stage n k).2.2 = (stage n (k+1)).2.2) ∨
    ((stage n k).2.1 = (stage n (k+1)).2.1 ∧ (stage n k).2.2 ≠ (stage n (k+1)).2.2) := by
  obtain ⟨i,rfl|rfl|rfl⟩ := indices k
  · rw [stageA,stageB]
    exact .inl ⟨by dsimp; linarith [wpos n i],rfl⟩
  · rw [stageB,stageC]
    exact .inl ⟨by dsimp; linarith [wpos n i],rfl⟩
  · rw [stageC,stageD]
    exact .inr ⟨rfl,by dsimp; linarith [Mstrict n (Nat.lt_succ_self i)]⟩

lemma colA (n i : ℕ) : column n (3*i) =
    Icc (X i-2) (X i) ×ˢ Icc (B i) (10*M n i) := by
  rw [column,stageA,stageB]

lemma colB (n i : ℕ) : column n (3*i+1) =
    Icc (X i) (X i+w n i) ×ˢ Icc (B i-w n i/4) (10*M n i) := by
  rw [column,stageB,stageC]

lemma colC (n i : ℕ) : column n (3*i+2) =
    Icc (X i+w n i) (X i+2) ×ˢ Icc (B i+1) (10*M n i) := by
  rw [column,stageC,stageD]

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i k : ℕ} {p : Point}

lemma columnIn (h : k < 3*n+1) : column n k ⊆ gallery n := by
  obtain ⟨i,rfl|rfl|rfl⟩ := indices k
  · have hi : i ≤ n := by omega
    rw [colA]
    rintro p ⟨⟨h₁,h₂⟩,h₃,h₄⟩
    exact ⟨h₂.trans (Xmono hi), i,hi,⟨h₁,by linarith⟩,
      ⟨h₄,by linarith [wpos n i],fun _ => h₃,fun _ => by linarith [wpos n i],fun _ => h₃⟩⟩
  · have hi : i < n := by omega
    rw [colB]
    rintro p ⟨⟨h₁,h₂⟩,h₃,h₄⟩
    exact ⟨by linarith [Xgap hi,wsmall n i],i,hi.le,⟨by linarith,by linarith [wsmall n i]⟩,
      ⟨h₄,h₃,fun hx => (h₁.not_gt hx).elim,fun hx => (h₂.not_gt hx).elim,
        fun e => (hi.ne e).elim⟩⟩
  · have hi : i < n := by omega
    rw [colC]
    rintro p ⟨⟨h₁,h₂⟩,h₃,h₄⟩
    refine ⟨by linarith [Xgap hi],?_⟩
    rcases h₂.eq_or_lt with he|he
    · have e1 : X (i+1) = X i + 4 := by unfold X; push_cast; ring
      have e2 : B (i+1) = B i + 1 := by unfold B; push_cast; ring
      have hy : B (i+1) ≤ p.2 := by rwa [e2]
      exact ⟨i+1,hi,⟨by linarith,by linarith⟩,⟨by linarith [Mmono n (Nat.le_succ i)],
        by linarith [wpos n (i+1)],fun _ => hy,fun _ => by linarith [wpos n (i+1)],fun _ => hy⟩⟩
    · exact ⟨i,hi.le,⟨by linarith [wpos n i],he⟩,
        ⟨h₄,by linarith [wpos n i],fun _ => by linarith,fun _ => h₃,fun _ => by linarith⟩⟩

lemma galleryIsUnion (n : ℕ) : gallery n = ⋃ k < 3*n+1, column n k := by
  apply Subset.antisymm
  · rintro p ⟨h,i,hi,⟨hl,hr⟩,hs⟩
    rw [mem_iUnion₂]
    rcases lt_or_ge p.1 (X i) with h1|h1
    · exact ⟨3*i,by omega,by rw [colA]; exact ⟨⟨hl,h1.le⟩,hs.before h1,hs.high⟩⟩
    rcases hi.eq_or_lt with he|he
    · subst i
      exact ⟨3*n,by omega,by rw [colA]; exact ⟨⟨hl,h⟩,hs.last rfl,hs.high⟩⟩
    by_cases h2 : p.1 ≤ X i + w n i
    · exact ⟨3*i+1,by omega,by rw [colB]; exact ⟨⟨h1,h2⟩,hs.low,hs.high⟩⟩
    · exact ⟨3*i+2,by omega,by rw [colC]; exact ⟨⟨(lt_of_not_ge h2).le,hr.le⟩,hs.after (lt_of_not_ge h2),hs.high⟩⟩
  · exact iUnion₂_subset fun _ hk => columnIn hk

theorem strip (n : ℕ) : Strip (6*n+4) (gallery n) :=
  ⟨3*n+1,by omega,by omega,fun k => (stage n k).1,fun k => (stage n k).2.1,
    fun k => (stage n k).2.2,2*X n,fun _ hk => ranges hk,fun k _ => seam n k,galleryIsUnion n⟩

lemma guardExists (n : ℕ) : ∃ G, Guards (gallery n) G := by
  classical
  let c : ℕ → Point := fun k => ((stage n k).1, 2*X n)
  have hc (k) (hk : k < 3*n+1) : c k ∈ column n k :=
    ⟨⟨le_rfl,(ranges hk).1.le⟩,(ranges hk).2.1.le,(ranges hk).2.2.le⟩
  refine ⟨(Finset.range (3*n+1)).image c,?_,?_⟩
  · intro p hp
    obtain ⟨k,hk,rfl⟩ := Finset.mem_image.mp hp
    exact columnIn (Finset.mem_range.mp hk) (hc k (Finset.mem_range.mp hk))
  · intro p hp
    rw [galleryIsUnion,mem_iUnion₂] at hp
    obtain ⟨k,hk,hp⟩ := hp
    have hcv : Convex ℝ (column n k) := (convex_Icc _ _).prod (convex_Icc _ _)
    exact ⟨c k,Finset.mem_image_of_mem _ (Finset.mem_range.mpr hk),
      (hcv.segment_subset hp (hc k hk)).trans (columnIn hk)⟩

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i j : ℕ} {x y : ℝ} {p q : Point}

lemma sight {P : Set Point} : Sees P p q ↔
    ∀ t ∈ Icc (0:ℝ) 1, (p.1+t*(q.1-p.1),p.2+t*(q.2-p.2)) ∈ P := by
  rw [Sees,segment_eq_image',image_subset_iff]
  rfl

lemma highSlice (n i : ℕ) (x : ℝ) (h : B i+1 ≤ y) (hy : y ≤ 10*M n i) :
    Slice n i x y :=
  ⟨hy,by linarith [wpos n i],fun _ => by linarith,fun _ => h,fun _ => by linarith⟩

def L (n : ℕ) : Point := (0,2*X n)
def R (n : ℕ) : Point := (X n,2*X n)

lemma highSees (hp : p ∈ gallery n) (hy : 2*X n ≤ p.2) :
    Sees (gallery n) p (R n) := by
  obtain ⟨h,i,_,hi,hp⟩ := hp
  rw [sight]
  rintro t ⟨ht,ht'⟩
  let x := p.1+t*(X n-p.1)
  let y := p.2+t*(2*X n-p.2)
  have h1 : p.1 ≤ x := le_add_of_nonneg_right (mul_nonneg ht (sub_nonneg.mpr h))
  have h2 : x ≤ X n := by
    dsimp [x]
    nlinarith
  have h3 : 2*X n ≤ y := by dsimp [y]; nlinarith
  have h4 : y ≤ p.2 := add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos ht (sub_nonpos.mpr hy))
  obtain ⟨j,hj,hj'⟩ := atBlock (hi.nonneg.trans h1) h2
  have m := Mmono n (hi.ordered hj' h1)
  exact ⟨h2,j,hj,hj',highSlice n j x (y := y)
    (by linarith [Bsmall hj,Xge n]) (by linarith [hp.high])⟩

lemma leftSees (hi : i ≤ n) (hB : Block i p.1) (hs : Slice n i p.1 p.2)
    (hx : p.1 ≤ X n) (hy : p.2 ≤ 2*X n)
    (h : B i ≤ p.2 ∨ X i + w n i/2 ≤ p.1) :
    Sees (gallery n) p (L n) := by
  rw [sight]
  rintro t ⟨ht,ht'⟩
  let x := p.1+t*(0-p.1)
  let y := p.2+t*(2*X n-p.2)
  have h1 : 0 ≤ x := by dsimp [x]; nlinarith [hB.nonneg]
  have h2 : x ≤ p.1 := by dsimp [x]; nlinarith [hB.nonneg]
  have h3 : p.2 ≤ y := le_add_of_nonneg_right (mul_nonneg ht (sub_nonneg.mpr hy))
  have h4 : y ≤ 2*X n := by dsimp [y]; nlinarith
  have clearLip : x < X i → B i ≤ y := by
    intro he
    by_cases hp : B i ≤ p.2
    · exact hp.trans h3
    have hright := h.resolve_left hp
    have hcoef : p.1 ≤ 2*X n-p.2 := by linarith [Bsmall hi]
    have hrise : p.1-x ≤ y-p.2 := by
      dsimp [x,y]
      linarith [mul_le_mul_of_nonneg_left hcoef ht]
    linarith [hs.low,wpos n i]
  obtain ⟨j,hj,hj'⟩ := atBlock h1 (h2.trans hx)
  have high : y ≤ 10*M n j := by linarith [Mbig n j,Xge n]
  refine ⟨h2.trans hx,j,hj,hj',?_⟩
  change Slice n j x y
  rcases (hj'.ordered hB h2).eq_or_lt with rfl|hlt
  · exact ⟨high,hs.low.trans h3,clearLip,
      fun h' => (hs.after (h'.trans_le h2)).trans h3,
      fun h' => (hs.last h').trans h3⟩
  · exact highSlice _ _ _ ((Bgap hlt).trans (clearLip (by linarith [Xgap hlt,hj'.2]))) high

/-- The small portions on the low left sides of the lips require a
different argument. -/
structure TipZone (n i : ℕ) (p : Point) : Prop where
  index : i < n
  left : X i ≤ p.1
  right : p.1 ≤ X i + w n i/2
  low : B i - w n i/4 ≤ p.2
  high : p.2 ≤ B i

lemma classify (hp : p ∈ gallery n) :
    Sees (gallery n) p (L n) ∨ Sees (gallery n) p (R n) ∨ ∃ i, TipZone n i p := by
  by_cases hy : 2*X n ≤ p.2
  · exact .inr (.inl (highSees hp hy))
  obtain ⟨hx,i,hi,hB,hs⟩ := hp
  by_cases h : B i ≤ p.2 ∨ X i + w n i/2 ≤ p.1
  · exact .inl (leftSees hi hB hs hx (le_of_not_ge hy) h)
  push Not at h
  exact .inr (.inr ⟨i,hi.lt_of_ne (fun e => h.1.not_ge (hs.last e)),
    le_of_not_gt (fun ha => h.1.not_ge (hs.before ha)),h.2.le,hs.low,h.1.le⟩)

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i j : ℕ} {p : Point} {x : ℝ}

lemma TipZone.inBlock (h : TipZone n i p) : Block i p.1 :=
  ⟨by linarith [h.left],by linarith [h.right,wsmall n i]⟩

lemma TipZone.up (h : TipZone n i p) : 0 < p.2 :=
  by linarith [h.low,Bge i,wsmall n i]

lemma TipZone.inColumn (h : TipZone n i p) : p ∈ column n (3*i+1) := by
  rw [colB]
  exact ⟨⟨h.left,by linarith [h.right,wpos n i]⟩,h.low,
    by linarith [h.high,Bsmall h.index.le,Mbig n i,Xge n]⟩

def beam (n i : ℕ) (p : Point) (x : ℝ) := p.2 + 4*M n i*(x-p.1)

/-- Even at the far right the beam is lower than half the next scale. -/
lemma beamUpper (h : TipZone n i p) (lt : i < j) (hx : x ≤ X n) :
    beam n i p x < M n j / 2 := by
  have hp : p.2 ≤ X n := by linarith [h.high,Bsmall h.index.le]
  have le : x-p.1 ≤ X n := by linarith [h.inBlock.nonneg]
  have m := mul_le_mul_of_nonneg_left le (Mpos n i).le
  unfold beam
  linarith [Msep n lt,mul_nonneg (Mpos n i).le (show 0 ≤ X n by linarith [Xge n])]

lemma beamLower (h : TipZone n i p) (hx : 1/2 ≤ x-p.1) :
    2*M n i ≤ beam n i p x := by
  unfold beam
  linarith [h.up,mul_le_mul_of_nonneg_left hx (Mpos n i).le]

lemma beamFits (h : TipZone n i p) (hl : p.1 ≤ x) (hr : x ≤ X n) :
    (x,beam n i p x) ∈ gallery n := by
  obtain ⟨j,hj,hj'⟩ := atBlock (h.inBlock.nonneg.trans hl) hr
  refine ⟨hr,j,hj,hj',?_⟩
  change Slice n j x (beam n i p x)
  rcases (h.inBlock.ordered hj' hl).eq_or_lt with e|lt
  · subst j
    have h₁ : p.2 ≤ beam n i p x :=
      le_add_of_nonneg_right (mul_nonneg (by linarith [Mpos n i]) (sub_nonneg.mpr hl))
    have h₂ : x-p.1 ≤ 2 := by linarith [hj'.2,h.left]
    refine ⟨?_,h.low.trans h₁,fun he => (h.left.trans hl).not_gt he |>.elim,
      ?_,fun he => (h.index.ne he).elim⟩
    · unfold beam
      linarith [mul_le_mul_of_nonneg_left h₂ (Mpos n i).le,h.high,Bsmall h.index.le,
        Mbig n i,Xge n]
    · intro he
      have d : w n i / 2 ≤ x-p.1 := by linarith [h.right]
      unfold beam
      linarith [h.low,wsmall n i,Mw n i,mul_le_mul_of_nonneg_left d (Mpos n i).le]
  · have d : 1/2 ≤ x-p.1 := by linarith [Xgap lt,hj'.1,h.right,wsmall n i]
    exact highSlice _ _ _
      (by linarith [beamLower h d,Mbig n i,Bsmall hj,Xge n])
      (by linarith [beamUpper h lt hr,Mpos n j])

lemma seesBeam (h : TipZone n i p) (hl : p.1 ≤ x) (hr : x ≤ X n) :
    Sees (gallery n) p (x,beam n i p x) := by
  rw [sight]
  rintro t ⟨ht,ht'⟩
  dsimp only
  rw [show p.2+t*(beam n i p x-p.2) = beam n i p (p.1+t*(x-p.1)) by unfold beam; ring]
  exact beamFits h (by nlinarith) (by nlinarith)

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i j : ℕ} {p q : Point}

def Meet (n : ℕ) (p q : Point) : Prop :=
  ∃ g ∈ gallery n, Sees (gallery n) p g ∧ Sees (gallery n) q g

lemma meetOf {g : Point} (hp : Sees (gallery n) p g) (hq : Sees (gallery n) q g) :
    Meet n p q := ⟨g,hp (right_mem_segment ℝ _ _),hp,hq⟩

/-- The later beam starts below the earlier one and overtakes it
before advancing one unit past the later left lip. -/
lemma crossing (hp : TipZone n i p) (hq : TipZone n j q) (h : i < j) : Meet n p q := by
  have h₁ : 1/2 ≤ q.1-p.1 := by linarith [Xgap h,hq.left,hp.right,wsmall n i]
  have h₂ : 1/2 ≤ X j+1-q.1 := by linarith [hq.right,wsmall n j]
  have h₃ : X j+1 ≤ X n := by linarith [Xgap hq.index]
  let f := fun x => beam n i p x - beam n j q x
  have hc : Continuous f := by unfold f beam; fun_prop
  have ha : 0 ≤ f q.1 := by
    have e : beam n j q q.1 = q.2 := by simp [beam]
    dsimp only [f]
    linarith [beamLower hp h₁,hq.high,Bsmall hq.index.le,Mbig n i,Xge n]
  have hb : f (X j+1) ≤ 0 := by
    dsimp only [f]
    linarith [beamLower hq h₂,beamUpper hp h h₃,Mpos n j]
  obtain ⟨x,⟨hx,hx'⟩,he⟩ := intermediate_value_Icc'
    (show q.1 ≤ X j+1 by linarith) hc.continuousOn (show (0:ℝ) ∈ Icc _ _ from ⟨hb,ha⟩)
  have left := seesBeam hp (x := x) (by linarith) (hx'.trans h₃)
  have right := seesBeam hq hx (hx'.trans h₃)
  rw [show beam n i p x = beam n j q x from sub_eq_zero.mp he] at left
  exact meetOf left right

lemma tipPair (hp : TipZone n i p) (hq : TipZone n j q) : Meet n p q := by
  rcases lt_trichotomy i j with h|rfl|h
  · exact crossing hp hq h
  · have hcv : Convex ℝ (column n (3*i+1)) := (convex_Icc _ _).prod (convex_Icc _ _)
    have hc := columnIn (n := n) (k := 3*i+1) (by have := hp.index; omega)
    exact meetOf ((hcv.segment_subset hp.inColumn hq.inColumn).trans hc)
      ((hcv.segment_subset hq.inColumn hq.inColumn).trans hc)
  · obtain ⟨g,hg,hq',hp'⟩ := crossing hq hp h
    exact ⟨g,hg,hp',hq'⟩

def ClassOf (n : ℕ) (p : Point) (k : Fin 3) : Prop :=
  if k = 0 then Sees (gallery n) p (L n)
  else if k = 1 then Sees (gallery n) p (R n)
  else ∃ i, TipZone n i p

lemma classExists (hp : p ∈ gallery n) : ∃ k, ClassOf n p k := by
  rcases classify hp with h|h|h
  · exact ⟨0,by simpa [ClassOf] using h⟩
  · exact ⟨1,by simpa [ClassOf] using h⟩
  · exact ⟨2,by simpa [ClassOf] using h⟩

lemma classPair {k : Fin 3} (hp : ClassOf n p k) (hq : ClassOf n q k) : Meet n p q := by
  unfold ClassOf at hp hq
  split at hp <;> rename_i h
  · rw [if_pos h] at hq
    exact meetOf hp hq
  · rw [if_neg h] at hq
    split at hp <;> rename_i e
    · rw [if_pos e] at hq
      exact meetOf hp hq
    · rw [if_neg e] at hq
      obtain ⟨i,hi⟩ := hp
      obtain ⟨j,hj⟩ := hq
      exact tipPair hi hj

theorem witnesses (W : Finset Point) (h : Independent (gallery n) W) : W.card ≤ 3 := by
  have ex : ∀ p : W, ∃ k, ClassOf n p.val k := fun p => classExists (h.1 p.property)
  choose c hc using ex
  have hi : Injective c := by
    intro p q he
    apply Subtype.ext
    by_contra hne
    have m := hc p
    rw [he] at m
    exact h.2 p p.property q q.property hne (classPair m (hc q))
  simpa using Fintype.card_le_of_injective c hi

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i j : ℕ} {g : Point}

def tip (n i : ℕ) : Point := (X i,B i - w n i / 4)

lemma own (n i : ℕ) (hi : i < n) : TipZone n i (tip n i) := by
  unfold tip
  exact ⟨hi,le_rfl,by dsimp; linarith [wpos n i],le_rfl,by dsimp; linarith [wpos n i]⟩

lemma tipIn (hi : i < n) : tip n i ∈ gallery n :=
  columnIn (k := 3*i+1) (by omega) (own n i hi).inColumn

/-- The left vertical side blocks *all* guards strictly to the left,
even if arbitrarily close to that side. -/
lemma noLeft (h : Sees (gallery n) (tip n i) g) : X i ≤ g.1 := by
  by_contra! hg
  let a := B i - w n i/4
  let u := fun t : ℝ => X i+t*(g.1-X i)
  let v := fun t : ℝ => a+t*(g.2-a)
  have hu : Continuous u := by unfold u; fun_prop
  have hv : Continuous v := by unfold v; fun_prop
  have h₁ : ∀ᶠ t in 𝓝[>] (0:ℝ), X i-2 < u t :=
    ((hu.continuousAt (x := 0)).tendsto.eventually_const_lt
      (show X i-2 < u 0 by simp [u])).filter_mono nhdsWithin_le_nhds
  have h₂ : ∀ᶠ t in 𝓝[>] (0:ℝ), v t < B i :=
    ((hv.continuousAt (x := 0)).tendsto.eventually_lt_const
      (show v 0 < B i by dsimp [v,a]; linarith [wpos n i])).filter_mono nhdsWithin_le_nhds
  have ht : ∀ᶠ t in 𝓝[>] (0:ℝ), t ∈ Ioc (0:ℝ) 1 := Ioc_mem_nhdsGT zero_lt_one
  obtain ⟨t,⟨ht₀,ht₁⟩,ht₂,ht₃⟩ := (ht.and (h₁.and h₂)).exists
  have he : u t < X i := by dsimp [u]; nlinarith
  have hp : (u t,v t) ∈ gallery n := sight.mp h t ⟨ht₀.le,ht₁⟩
  have hb : Block i (u t) := ⟨ht₂.le,by linarith⟩
  exact ht₃.not_ge ((readSlice hp hb).before he)

/-- For a guard one or more units to the right, inspect the sightline
at horizontal offsets twice the notch width and one. -/
lemma band (hi : i < n) (h : Sees (gallery n) (tip n i) g) (hg : X i+1 ≤ g.1) :
    M n i/2 ≤ g.2 ∧ g.2 ≤ X n + 10*M n i*X n := by
  let a := B i - w n i/4
  let d := g.1-X i
  let s := (g.2-a)/d
  have hd : 1 ≤ d := by dsimp [d]; linarith
  have hd' : 0 < d := by linarith
  have seen (z : ℝ) (hz : 0 ≤ z) (hz' : z ≤ 1) :
      Slice n i (X i+z) (a+z*s) := by
    have h₁ : (X i + z/d*d, a + z/d*(g.2-a)) ∈ gallery n :=
      sight.mp h (z/d) ⟨div_nonneg hz hd'.le,(div_le_one hd').mpr (hz'.trans hd)⟩
    rw [div_mul_cancel₀ _ hd'.ne',div_mul_eq_mul_div,mul_div_assoc] at h₁
    exact readSlice h₁ (show Block i (X i+z) from ⟨by linarith,by linarith⟩)
  have ha : 0 < a := (own n i hi).up
  have ha' : a ≤ X n := ((own n i hi).high).trans (by linarith [Bsmall hi.le])
  have eq : s*d = g.2-a := div_mul_cancel₀ _ hd'.ne'
  have bound : d ≤ X n := by
    have hx : g.1 ≤ X n := (h (right_mem_segment ℝ _ _)).1
    dsimp [d]
    linarith [Xge i]
  constructor
  · have hs := (seen (2*w n i) (by linarith [wpos n i]) (by linarith [wsmall n i])).after
      (by linarith [wpos n i])
    have h₀ : 1 ≤ 2*w n i*s := by dsimp [a] at hs; linarith [wpos n i]
    have h₁ : M n i ≤ 2*s := calc
      _ = M n i * 1 := (mul_one _).symm
      _ ≤ M n i * (2*w n i*s) := mul_le_mul_of_nonneg_left h₀ (Mpos n i).le
      _ = 2*s := by rw [show M n i*(2*w n i*s) = 2*(M n i*w n i)*s by ring,Mw]; ring
    have sp : 0 ≤ s := by linarith [Mpos n i]
    linarith [mul_le_mul_of_nonneg_left hd sp]
  · have hs : s ≤ 10*M n i := by linarith [(seen 1 zero_le_one le_rfl).high]
    have h₁ := mul_le_mul hs bound hd'.le (by linarith [Mpos n i])
    linarith

end
end SteppedGallery

namespace SteppedGallery
open OMA.S_mo_134753
open Set Function Filter Topology
noncomputable section

variable {n i j : ℕ} {g : Point}

/-- A guard seeing two distinct tips must see the earlier one from
far away and the later one from nearby. -/
lemma separate (h : i < j) (hj : j < n)
    (hi' : Sees (gallery n) (tip n i) g) (hj' : Sees (gallery n) (tip n j) g) :
    decide (X i+1 ≤ g.1) ≠ decide (X j+1 ≤ g.1) := by
  have old : X i+1 ≤ g.1 := by linarith [Xgap h,noLeft hj']
  have recent : ¬ X j+1 ≤ g.1 := fun e =>
    (Msep n h).not_ge ((band hj hj' e).1.trans (band (h.trans hj) hi' old).2)
  simp [old,recent]

theorem guarding (G : Finset Point) (h : Guards (gallery n) G) : n ≤ 2*G.card := by
  classical
  have ex : ∀ i : Fin n, ∃ g : G, Sees (gallery n) (tip n i.val) g.val := by
    intro i
    obtain ⟨g,hg,hs⟩ := h.2 _ (tipIn i.isLt)
    exact ⟨⟨g,hg⟩,hs⟩
  choose f hf using ex
  let e : Fin n → G × Bool := fun i => (f i,decide (X i.val+1 ≤ (f i).val.1))
  have inj : Injective e := by
    intro i j he
    have h₁ : f i = f j := congrArg Prod.fst he
    have h₂ : decide (X i.val+1 ≤ (f i).val.1) = decide (X j.val+1 ≤ (f j).val.1) :=
      congrArg Prod.snd he
    have si := hf i
    rw [h₁] at h₂ si
    rcases lt_trichotomy i.val j.val with hl|hl|hl
    · exact (separate hl j.isLt si (hf j) h₂).elim
    · exact Fin.ext hl
    · exact (separate hl i.isLt (hf j) si h₂.symm).elim
  simpa only [Fintype.card_prod,Fintype.card_coe,Fintype.card_bool,Fintype.card_fin,
    Nat.mul_comm G.card 2] using Fintype.card_le_of_injective e inj

end
end SteppedGallery

theorem OMA.solution : type_of% @OMA.S_mo_134753.main := by
  intro n _
  exact ⟨SteppedGallery.gallery n, SteppedGallery.strip n, SteppedGallery.guardExists n,
    SteppedGallery.guarding, SteppedGallery.witnesses⟩

