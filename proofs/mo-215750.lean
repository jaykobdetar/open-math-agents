import OMAStatements.S_mo_215750

/-!
# A planar host with nonconvergent labelled subgraph edge density

Source: https://mathoverflow.net/questions/215750
Statement by @romechenko. Proof by @jaykobdetar.

The host is a disjoint union of finite paths with occasional pendant
leaves or pendant triangles, plus isolated vertices. The paths are
indexed by stages. At each stage we choose one very long path.
Theorems Arbor.high and Arbor.low establish arbitrarily late values
above 1.002 and below 1.001, respectively.
These bounds apply simultaneously if all connected labelled subgraphs
are counted and any subset of the disconnected ones is retained. See
Arbor.connected_oscillation and Arbor.oscillation_in.

Here is a guide to the proof.

* A chain is a sequence of connected rooted graphs of orders at most
  three, linked by edges between consecutive roots. Mark the first and
  last root so that the decomposition is unique (recover). The exact
  weight enumerator is a product (chain_weight and value_eq).
* Marking a label and removing its component gives uniform_bound. This
  bounds the normalized exponential moment for all graphs in terms of
  those for connected graphs. The tangent line to exp gives poly_bound
  if all densities are on a specified side of a level.
* The combinatorial structure of the host gives a lower bound by its own
  rows (contains_row) and an upper bound by longer periodic majorants
  (Located.read). The explicit plane drawing is verified in host_planar.
* The contribution of a periodic pattern decays geometrically when
  its score is negative. This controls every extension of the current
  finite construction that respects its two masks (full_bound).
* Alternately thin one of two masks. Keep the active mask critical at
  a suitable point while making the other subcritical. The two types
  react differently to an exponential change of edge weight. This leads
  to parameters for which both weighted scores are negative and the
  active unweighted score is positive (tune).
* Now choose a row long enough to violate the polynomial bound. This
  forces an excursion in the desired direction in every allowed extension
  (advance). All subsequent choices of masks respect earlier bounds.
-/

namespace Arbor
open Finset Filter Topology
open OMA.S_mo_215750
noncomputable section
open scoped Classical

section

/- Finite labelled graphs. The labels are natural numbers, and a
connected graph will be analysed across successive one-edge cuts. -/

abbrev Labels := Finset ℕ
abbrev Edges := Finset (Sym2 ℕ)

def box (U : Labels) : Edges :=
  (U ×ˢ U).image (fun z => s(z.1,z.2))

def Valid (U : Labels) (E : Edges) : Prop :=
  ∀ ⦃x y : ℕ⦄, s(x,y) ∈ E → x ∈ U ∧ y ∈ U ∧ x ≠ y

def Stable (P : ℕ → Prop) (E : Edges) : Prop :=
  ∀ ⦃x y : ℕ⦄, s(x,y) ∈ E → (P x ↔ P y)

def Joined (U : Labels) (E : Edges) : Prop :=
  ∀ P : ℕ → Prop, Stable P E → ∀ ⦃x y : ℕ⦄, x ∈ U → y ∈ U → (P x ↔ P y)

def Inside (E : Edges) (U : Labels) : Edges := E ∩ box U

variable {U V T : Labels} {E F : Edges} {x y : ℕ}

lemma swap_edge : s(y,x) ∈ E ↔ s(x,y) ∈ E := by
  rw [Sym2.eq_swap]

@[simp] lemma box_iff : s(x,y) ∈ box U ↔ x ∈ U ∧ y ∈ U := by
  constructor
  · intro h
    obtain ⟨⟨a,b⟩, hab, e⟩ := mem_image.mp h
    obtain ⟨ha,hb⟩ : a ∈ U ∧ b ∈ U := mem_product.mp hab
    rcases Sym2.eq_iff.mp e with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
    · exact ⟨ha,hb⟩
    · exact ⟨hb,ha⟩
  · rintro ⟨hx,hy⟩
    exact mem_image.mpr ⟨(x,y),mem_product.mpr ⟨hx,hy⟩,rfl⟩

@[simp] lemma inside_iff :
    s(x,y) ∈ Inside E U ↔ s(x,y) ∈ E ∧ x ∈ U ∧ y ∈ U := by
  simp [Inside]

lemma Valid.box_sub (h : Valid U E) : E ⊆ box U := by
  intro e
  induction e using Sym2.inductionOn with
  | _ a b => exact fun ha => box_iff.mpr ⟨(h ha).1,(h ha).2.1⟩

lemma Valid.inside (h : Valid U E) (V : Labels) : Valid V (Inside E V) := by
  intro x y hxy
  obtain ⟨h1,h2,h3⟩ := inside_iff.mp hxy
  exact ⟨h2,h3,(h h1).2.2⟩

lemma Valid.mono (h : Valid U E) (s : U ⊆ V) : Valid V E := by
  intro a b e
  exact ⟨s (h e).1,s (h e).2.1,(h e).2.2⟩

lemma Valid.union (h : Valid U E) (k : Valid U F) : Valid U (E ∪ F) := by
  intro a b e
  exact (mem_union.mp e).elim (fun g => h g) (fun g => k g)

lemma Valid.disjoint (h : Valid U E) (k : Valid V F) (d : Disjoint U V) :
    Disjoint E F := by
  apply disjoint_left.mpr
  intro e
  induction e using Sym2.inductionOn with
  | _ a b => exact fun u v => disjoint_left.mp d (h u).1 (k v).1

lemma with_subset (h : Valid U E) (s : U ⊆ V) : Inside E V = E :=
  inter_eq_left.mpr (h.mono s).box_sub

lemma inside_inside (E : Edges) (s : U ⊆ V) : Inside (Inside E V) U = Inside E U := by
  ext e
  induction e using Sym2.inductionOn with
  | _ a b =>
    simp only [inside_iff]
    exact ⟨fun h => ⟨h.1.1,h.2⟩, fun h => ⟨⟨h.1,s h.2.1,s h.2.2⟩,h.2⟩⟩

lemma markNeighbor (h : Joined U E) (hx : x ∈ U) (hy : y ∈ U) (d : x ≠ y) :
    ∃ z, s(x,z) ∈ E := by
  by_contra! bad
  apply d
  symm
  refine (h (· = x) ?_ hx hy).mp rfl
  intro a b hab
  constructor
  · rintro rfl
    exact (bad _ hab).elim
  · rintro rfl
    exact (bad _ (swap_edge.mp hab)).elim
end

section

def bridge (E F : Edges) (a b : ℕ) : Edges := insert s(a,b) (E ∪ F)

variable {U V W X Y : Labels} {E F G H K : Edges} {a b c z : ℕ}

lemma bridge_comm (E F : Edges) (a b : ℕ) : bridge E F a b = bridge F E b a := by
  unfold bridge
  rw [union_comm, Sym2.eq_swap]

lemma bridge_card (h : Valid U E) (k : Valid V F) (d : Disjoint U V)
    (ha : a ∈ U) (hb : b ∈ V) :
    (bridge E F a b).card = E.card + F.card + 1 := by
  have ne : s(a,b) ∉ E ∪ F := by
    intro m
    exact (mem_union.mp m).elim
      (fun e => disjoint_left.mp d (h e).2.1 hb)
      (fun e => disjoint_left.mp d ha (k e).1)
  rw [bridge, card_insert_of_notMem ne, card_union_of_disjoint (h.disjoint k d)]

lemma bridge_valid (h : Valid U E) (k : Valid V F) (d : Disjoint U V)
    (ha : a ∈ U) (hb : b ∈ V) :
    Valid (U ∪ V) (bridge E F a b) := by
  have hab : a ≠ b := fun e => disjoint_left.mp d (e ▸ ha) hb
  intro x y m
  rcases mem_insert.mp m with m | m
  · rcases Sym2.eq_iff.mp m with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
    · exact ⟨mem_union_left _ ha, mem_union_right _ hb, hab⟩
    · exact ⟨mem_union_right _ hb, mem_union_left _ ha, hab.symm⟩
  · exact (h.mono subset_union_left).union (k.mono subset_union_right) m

lemma bridge_joined (h : Joined U E) (k : Joined V F)
    (ha : a ∈ U) (hb : b ∈ V) : Joined (U ∪ V) (bridge E F a b) := by
  intro P stab x y hx hy
  have s : Stable P E := fun _ _ e => stab (mem_insert_of_mem (mem_union_left _ e))
  have t : Stable P F := fun _ _ e => stab (mem_insert_of_mem (mem_union_right _ e))
  have f : ∀ i ∈ U ∪ V, P a ↔ P i := by
    intro i hi
    rcases mem_union.mp hi with hi | hi
    · exact h P s ha hi
    · exact (stab (mem_insert_self _ _)).trans (k P t hb hi)
  exact (f _ hx).symm.trans (f _ hy)

lemma left_inside (h : Valid U E) (k : Valid V F)
    (d : Disjoint U V) (a : ℕ) (hb : b ∈ V) :
    Inside (bridge E F a b) U = E := by
  ext e
  induction e using Sym2.inductionOn with
  | _ x y =>
    rw [inside_iff, bridge, mem_insert, mem_union]
    constructor
    · rintro ⟨m,hx,hy⟩
      rcases m with eq|m|m
      · rcases Sym2.eq_iff.mp eq with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
        · exact (disjoint_left.mp d hy hb).elim
        · exact (disjoint_left.mp d hx hb).elim
      · exact m
      · exact (disjoint_left.mp d hx (k m).1).elim
    · exact fun m => ⟨Or.inr (Or.inl m),(h m).1,(h m).2.1⟩

lemma bridge_cross (h : Valid U E) (k : Valid V F)
    (d : Disjoint U V) (ha : a ∈ U) {x y : ℕ}
    (hx : x ∈ U) (hy : y ∈ V) (m : s(x,y) ∈ bridge E F a b) :
    x = a ∧ y = b := by
  rcases mem_insert.mp m with m | m
  · exact (Sym2.eq_iff.mp m).resolve_right (fun eq => disjoint_left.mp d ha (eq.2 ▸ hy))
  · exact (mem_union.mp m).elim (fun g => (disjoint_left.mp d (h g).2.1 hy).elim)
      (fun g => (disjoint_left.mp d hx (k g).1).elim)

lemma bridge_const (h : Valid U E) (k : Valid V F) (d : Disjoint U V)
    (ha : a ∈ U) (hb : b ∈ V)
    (all : Joined (U ∪ V) (bridge E F a b)) : Joined U E := by
  intro P s x y hx hy
  let Q := fun i => if i ∈ U then P i else P a
  have qu : ∀ i ∈ U, Q i ↔ P i := fun i hi => by simp [Q, hi]
  have qv : ∀ i ∈ V, Q i ↔ P a := fun i hi => by
    simp [Q, show i ∉ U from fun e => disjoint_left.mp d e hi]
  have sq : Stable Q (bridge E F a b) := by
    intro i j m
    rcases mem_insert.mp m with m | m
    · rcases Sym2.eq_iff.mp m with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
      · exact (qu _ ha).trans (qv _ hb).symm
      · exact (qv _ hb).trans (qu _ ha).symm
    rcases mem_union.mp m with m|m
    · exact (qu _ (h m).1).trans ((s m).trans (qu _ (h m).2.1).symm)
    · exact (qv _ (k m).1).trans (qv _ (k m).2.1).symm
  exact (qu _ hx).symm.trans ((all Q sq (mem_union_left _ hx)
    (mem_union_left _ hy)).trans (qu _ hy))

/-- An edge set connected to z and avoiding a lies on the far side of the bridge. -/
lemma far (h : Valid U E) (k : Valid V F)
    (d : Disjoint U V) (g : Valid W G) (hg : Joined W G) (avoid : a ∉ W)
    (inc : G ⊆ bridge E F a b) (hz : z ∈ W) (hz' : z ∈ V) : W ⊆ V := by
  have st : Stable (· ∈ V) G := by
    intro i j m
    rcases mem_insert.mp (inc m) with e|e
    · rcases Sym2.eq_iff.mp e with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
      · exact (avoid (g m).1).elim
      · exact (avoid (g m).2.1).elim
    rcases mem_union.mp e with e|e
    · exact ⟨fun hi => (disjoint_left.mp d (h e).1 hi).elim,
        fun hj => (disjoint_left.mp d (h e).2.1 hj).elim⟩
    · exact ⟨fun _ => (k e).2.1,fun _ => (k e).1⟩
  exact fun i hi => (hg _ st hz hi).mp hz'
end

section

/- Connected graphs within a site. We need their labelled counts only
on sets of one, two and three vertices. -/

def pieces (U : Labels) : Finset Edges :=
  (box U).powerset.filter (fun E => Valid U E ∧ Joined U E)

variable {U : Labels} {E : Edges} {a b c : ℕ}

@[simp] lemma pieces_iff : E ∈ pieces U ↔ Valid U E ∧ Joined U E := by
  simp only [pieces, mem_filter, mem_powerset]
  exact ⟨fun h => h.2,fun h => ⟨h.1.box_sub,h⟩⟩

lemma v_single (a : ℕ) : Valid {a} ∅ := fun _ _ h => (notMem_empty _ h).elim

lemma j_single (a : ℕ) : Joined {a} ∅ := by
  intro P h i j hi hj
  rw [mem_singleton.mp hi,mem_singleton.mp hj]

lemma piece1 (a : ℕ) : pieces {a} = {∅} := by
  ext E
  rw [pieces_iff, mem_singleton]
  constructor
  · intro h
    apply eq_empty_iff_forall_notMem.mpr
    intro e
    induction e using Sym2.inductionOn with
    | _ x y =>
      intro m
      obtain ⟨h1,h2,h3⟩ := h.1 m
      exact h3 ((mem_singleton.mp h1).trans (mem_singleton.mp h2).symm)
  · rintro rfl
    exact ⟨v_single _, j_single _⟩

lemma one_edge (ha : a ∈ U) (hb : b ∈ U) (d : a ≠ b) : Valid U {s(a,b)} := by
  intro i j e
  rcases Sym2.eq_iff.mp (mem_singleton.mp e) with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
  · exact ⟨ha,hb,d⟩
  · exact ⟨hb,ha,d.symm⟩

lemma Valid.ins (v : Valid U E) (ha : a ∈ U) (hb : b ∈ U) (d : a ≠ b) :
    Valid U (insert s(a,b) E) := by
  simpa using (one_edge ha hb d).union v

lemma piece2 (d : a ≠ b) : pieces {a,b} = {{s(a,b)}} := by
  ext E
  rw [pieces_iff, mem_singleton]
  constructor
  · rintro ⟨v,h⟩
    have l : E ⊆ {s(a,b)} := by
      intro e
      induction e using Sym2.inductionOn with
      | _ i j =>
        intro he
        obtain ⟨hi,hj,ne⟩ := v he
        simp only [mem_insert,mem_singleton] at hi hj
        rw [mem_singleton,Sym2.eq_iff]
        rcases hi with rfl|rfl <;> rcases hj with rfl|rfl <;> simp_all
    obtain ⟨z,hz⟩ := markNeighbor h (by simp) (by simp) d
    exact Subset.antisymm l (singleton_subset_iff.mpr (mem_singleton.mp (l hz) ▸ hz))
  · rintro rfl
    refine ⟨one_edge (by simp) (by simp) d,?_⟩
    intro P h i j hi hj
    have g : P a ↔ P b := h (mem_singleton_self _)
    simp only [mem_insert,mem_singleton] at hi hj
    rcases hi with rfl|rfl <;> rcases hj with rfl|rfl <;> simp_all

lemma valid3 (v : Valid {a,b,c} E) :
    E ⊆ {s(a,b),s(a,c),s(b,c)} := by
  intro e
  induction e using Sym2.inductionOn with
  | _ i j =>
    intro h
    obtain ⟨hi,hj,ne⟩ := v h
    simp only [mem_insert,mem_singleton] at hi hj
    simp only [mem_insert,mem_singleton,Sym2.eq_iff]
    rcases hi with rfl|rfl|rfl <;> rcases hj with rfl|rfl|rfl <;> simp_all

lemma joined3 (e : s(a,b) ∈ E) (f : s(a,c) ∈ E) : Joined {a,b,c} E := by
  intro P h i j hi hj
  have G : ∀ x ∈ ({a,b,c} : Labels), P x ↔ P a := by
    intro x hx
    simp only [mem_insert,mem_singleton] at hx
    rcases hx with rfl|rfl|rfl
    · rfl
    · exact (h e).symm
    · exact (h f).symm
  exact (G _ hi).trans (G _ hj).symm

lemma choice3 (v : Valid {a,b,c} E) (h : Joined {a,b,c} E) (d : a ≠ b) :
    s(a,b) ∈ E ∨ s(a,c) ∈ E := by
  obtain ⟨z,hz⟩ := markNeighbor h (by simp) (by simp) d
  obtain ⟨_,hz',ne⟩ := v hz
  simp only [mem_insert,mem_singleton] at hz'
  rcases hz' with rfl|rfl|rfl
  · exact (ne rfl).elim
  · exact Or.inl hz
  · exact Or.inr hz

lemma piece3 (d : a ≠ b) (e : a ≠ c) (f : b ≠ c) :
    pieces {a,b,c} =
      {{s(a,b),s(a,c)}, {s(a,b),s(b,c)}, {s(a,c),s(b,c)}, {s(a,b),s(a,c),s(b,c)}} := by
  ext E
  rw [pieces_iff]
  have ba : ({b,a,c} : Labels) = {a,b,c} := by ext; simp [or_left_comm]
  have ca : ({c,a,b} : Labels) = {a,b,c} := by ext; simp; tauto
  simp only [mem_insert,mem_singleton]
  constructor
  · rintro ⟨v,h⟩
    have A := choice3 v h d
    have B := choice3 (ba.symm ▸ v) (ba.symm ▸ h) d.symm
    have C := choice3 (ca.symm ▸ v) (ca.symm ▸ h) e.symm
    rw [swap_edge (x := a)] at B
    rw [swap_edge (x := a),swap_edge (x := b)] at C
    have vs := valid3 v
    by_cases g : s(a,b) ∈ E
    · by_cases i : s(a,c) ∈ E
      · by_cases j : s(b,c) ∈ E
        · right;right;right
          exact Subset.antisymm vs (by simp [insert_subset_iff,g,i,j])
        · left
          exact Subset.antisymm (fun x hx => by simpa [show x ≠ s(b,c) from fun eq => j (eq ▸ hx)] using vs hx) (by simp [insert_subset_iff,g,i])
      · have j := C.resolve_left i
        right;left
        exact Subset.antisymm (fun x hx => by simpa [show x ≠ s(a,c) from fun eq => i (eq ▸ hx)] using vs hx) (by simp [insert_subset_iff,g,j])
    · have i := A.resolve_left g
      have j := B.resolve_left g
      right;right;left
      exact Subset.antisymm (fun x hx => by simpa [show x ≠ s(a,b) from fun eq => g (eq ▸ hx)] using vs hx) (by simp [insert_subset_iff,i,j])
  · intro he
    have ac : Valid {a,b,c} {s(a,c)} := one_edge (by simp) (by simp) e
    have bc : Valid {a,b,c} {s(b,c)} := one_edge (by simp) (by simp) f
    rcases he with eq|eq|eq|eq <;> subst E
    · exact ⟨ac.ins (by simp) (by simp) d,joined3 (by simp) (by simp)⟩
    · refine ⟨bc.ins (by simp) (by simp) d,?_⟩
      rw [← ba]
      exact joined3 (swap_edge.mpr (by simp)) (by simp)
    · refine ⟨bc.ins (by simp) (by simp) e,?_⟩
      rw [← ca]
      exact joined3 (swap_edge.mpr (by simp)) (swap_edge.mpr (by simp))
    · exact ⟨(bc.ins (by simp) (by simp) e).ins (by simp) (by simp) d,
        joined3 (by simp) (by simp)⟩
end

section

abbrev Cell := ℕ × Edges
abbrev Chain := ℕ × ℕ × Edges

def cells (U : Labels) (d : ℕ) : Finset Cell :=
  if U.card ≤ d ∧ U.card ≤ 3 then U ×ˢ pieces U else ∅

lemma cells_iff {U : Labels} {d : ℕ} {A : Cell} :
    A ∈ cells U d ↔ A.1 ∈ U ∧ Valid U A.2 ∧ Joined U A.2 ∧ U.card ≤ d ∧ U.card ≤ 3 := by
  unfold cells
  split <;> simp [*]

def cc (d k : ℕ) (q : ℝ) : ℝ :=
  if k ≤ d then
    if k = 1 then q else if k = 2 then q^2 else
    if k = 3 then (3 + q) * q^3 / 2 else 0
  else 0

lemma cc_nonneg {q : ℝ} (h : 0 < q) (d k : ℕ) : 0 ≤ cc d k q := by
  unfold cc
  split_ifs <;> first | exact le_rfl | positivity

lemma cc_zero {k : ℕ} (h : k = 0 ∨ 3 < k) (d : ℕ) (q : ℝ) :
    cc d k q = 0 := by
  have h1 : k ≠ 1 := by omega
  have h2 : k ≠ 2 := by omega
  have h3 : k ≠ 3 := by omega
  simp [cc,h1,h2,h3]

lemma weight3 {a b c : ℕ} (d : a ≠ b) (e : a ≠ c) (f : b ≠ c) (q : ℝ) :
    (∑ E ∈ pieces {a,b,c}, q^(E.card+1)) = 3*q^3 + q^4 := by
  have h1 : s(a,b) ≠ s(a,c) := by simp [e,f]
  have h2 : s(a,b) ≠ s(b,c) := by simp [d,e,f]
  have h3 : s(a,c) ≠ s(b,c) := by simp [d,e]
  have ne1 : ({s(a,b),s(a,c)} : Edges) ≠ {s(a,b),s(b,c)} :=
    fun eq => by simpa [h1.symm,h3] using show s(a,c) ∈ ({s(a,b),s(b,c)} : Edges) from eq ▸ (by simp : s(a,c) ∈ ({s(a,b),s(a,c)} : Edges))
  have ne2 : ({s(a,b),s(a,c)} : Edges) ≠ {s(a,c),s(b,c)} :=
    fun eq => by simpa [h1,h2] using show s(a,b) ∈ ({s(a,c),s(b,c)} : Edges) from eq ▸ (by simp : s(a,b) ∈ ({s(a,b),s(a,c)} : Edges))
  have ne3 : ({s(a,b),s(b,c)} : Edges) ≠ {s(a,c),s(b,c)} :=
    fun eq => by simpa [h1,h2] using show s(a,b) ∈ ({s(a,c),s(b,c)} : Edges) from eq ▸ (by simp : s(a,b) ∈ ({s(a,b),s(b,c)} : Edges))
  have n4 : ({s(a,b),s(a,c)} : Edges) ≠ {s(a,b),s(a,c),s(b,c)} := by
    intro eq
    have hh := congrArg Finset.card eq
    simp [h1,h2,h3] at hh
  have n5 : ({s(a,b),s(b,c)} : Edges) ≠ {s(a,b),s(a,c),s(b,c)} := by
    intro eq
    have hh := congrArg Finset.card eq
    simp [h1,h2,h3] at hh
  have n6 : ({s(a,c),s(b,c)} : Edges) ≠ {s(a,b),s(a,c),s(b,c)} := by
    intro eq
    have hh := congrArg Finset.card eq
    simp [h1,h2,h3] at hh
  rw [piece3 d e f]
  rw [sum_insert (by simp [ne1,ne2,n4]),sum_insert (by simp [ne3,n5]),sum_insert (by simp [n6]),sum_singleton]
  simp [h1,h2,h3]
  ring

lemma cells_weight (U : Labels) (d : ℕ) (q : ℝ) :
    (∑ A ∈ cells U d, q^(A.2.card+1)) = (U.card.factorial : ℝ) * cc d U.card q := by
  unfold cells
  split
  next h =>
    simp only [sum_product, sum_const,nsmul_eq_mul]
    have m := h.2
    rw [cc, if_pos h.1]
    interval_cases k : U.card
    · simp
    · obtain ⟨a,hu⟩ := card_eq_one.mp k
      rw [hu,piece1]
      norm_num
    · obtain ⟨a,b,hb,hu⟩ := card_eq_two.mp k
      rw [hu,piece2 hb]
      norm_num [Nat.factorial]
    · obtain ⟨a,b,c,hb,hc,hbc,hu⟩ := card_eq_three.mp k
      rw [hu, weight3 hb hc hbc]
      norm_num [Nat.factorial]
      ring
  next h =>
    rw [sum_empty]
    by_cases hd : U.card ≤ d
    · rw [cc_zero (Or.inr (by omega)),mul_zero]
    · simp [cc,hd]
end

section

/- Reading a decorated path from one specified end to the other. -/

abbrev JoinData := Σ _ : Labels, Cell × Chain

def lone (A : Cell) : Chain := (A.1,A.1,A.2)

def joinC (p : JoinData) : Chain :=
  let A := p.2.1
  let B := p.2.2
  (A.1,B.2.1,bridge A.2 B.2.2 A.1 B.1)

def joinData (d : ℕ) (T : Labels → Finset Chain) (U : Labels) : Finset JoinData :=
  U.powerset.sigma (fun V => (cells V d) ×ˢ (T (U \ V)))

def chains : List ℕ → Labels → Finset Chain
  | [], _ => ∅
  | d :: L, U => if L = [] then (cells U d).image lone
    else (joinData d (chains L) U).image joinC

variable {U V W : Labels} {E F : Edges} {L : List ℕ} {a b z d : ℕ}

lemma chains_one {C : Chain} :
    C ∈ chains [d] U ↔ (C.1,C.2.2) ∈ cells U d ∧ C.1 = C.2.1 := by
  rw [chains,if_pos rfl]
  constructor
  · intro m
    obtain ⟨A,h,rfl⟩ := mem_image.mp m
    exact ⟨h,rfl⟩
  · rcases C with ⟨x,y,E⟩
    rintro ⟨h,q⟩
    change x = y at q
    subst y
    exact mem_image.mpr ⟨_,h,rfl⟩

lemma in_join {A : Cell} {B : Chain} :
    (⟨V,A,B⟩ : JoinData) ∈ joinData d (chains L) U ↔
      V ⊆ U ∧ A ∈ cells V d ∧ B ∈ chains L (U \ V) := by
  simp [joinData]

lemma chain_cons (ne : L ≠ []) (h : V ⊆ U)
    (ca : (a,E) ∈ cells V d) (cb : (b,z,F) ∈ chains L (U \ V)) :
    (a,z,bridge E F a b) ∈ chains (d::L) U := by
  rw [chains,if_neg ne]
  exact mem_image.mpr ⟨_,in_join.mpr ⟨h,ca,cb⟩,rfl⟩

lemma chain_info {C : Chain} (h : C ∈ chains L U) :
    C.1 ∈ U ∧ C.2.1 ∈ U ∧ Valid U C.2.2 ∧ Joined U C.2.2 := by
  induction L generalizing U C with
  | nil => simp [chains] at h
  | cons d L ih =>
    by_cases ne : L = []
    · subst L
      obtain ⟨e,eq⟩ := chains_one.mp h
      obtain ⟨h1,h2,h3,_⟩ := cells_iff.mp e
      exact ⟨h1,eq ▸ (show C.1 ∈ U from h1),h2,h3⟩
    · rw [chains,if_neg ne] at h
      obtain ⟨⟨V,A,B⟩,hd,rfl⟩ := mem_image.mp h
      obtain ⟨sub,ca,cb⟩ := in_join.mp hd
      obtain ⟨ha,ve,je,_⟩ := cells_iff.mp ca
      obtain ⟨hb,hz,vf,jf⟩ := ih cb
      have v := bridge_valid ve vf disjoint_sdiff ha hb
      have j := bridge_joined je jf ha hb
      rw [union_sdiff_of_subset sub] at v j
      exact ⟨sub ha, (mem_sdiff.mp hz).1, v,j⟩

/-- With first and last roots recorded, no two decompositions give
the same chain. This prevents an exponential loss in the lower bound. -/
lemma recover {A A' : Cell} {B B' : Chain}
    (h : (⟨V,A,B⟩ : JoinData) ∈ joinData d (chains L) U)
    (k : (⟨W,A',B'⟩ : JoinData) ∈ joinData d (chains L) U)
    (eq : joinC ⟨V,A,B⟩ = joinC ⟨W,A',B'⟩) :
    (⟨V,A,B⟩ : JoinData) = ⟨W,A',B'⟩ := by
  rcases A with ⟨a,E⟩
  rcases A' with ⟨a',E'⟩
  rcases B with ⟨b,z,F⟩
  rcases B' with ⟨b',z',F'⟩
  simp only [joinC, Prod.mk.injEq] at eq
  obtain ⟨rfl,rfl,e⟩ := eq
  obtain ⟨sv,h1,h2⟩ := in_join.mp h
  obtain ⟨sw,k1,k2⟩ := in_join.mp k
  obtain ⟨ha,ve,_,_⟩ := cells_iff.mp h1
  obtain ⟨ha',ve',_,_⟩ := cells_iff.mp k1
  obtain ⟨hb,hz,vf,jf⟩ := chain_info h2
  obtain ⟨hb',hz',vf',jf'⟩ := chain_info k2
  have in1 : F ⊆ bridge E' F' a b' := by
    rw [← e]
    exact Subset.trans subset_union_right (subset_insert _ _)
  have in2 : F' ⊆ bridge E F a b := by
    rw [e]
    exact Subset.trans subset_union_right (subset_insert _ _)
  have c1 : U \ V ⊆ U \ W :=
    far ve' vf' disjoint_sdiff vf jf (fun hh => (mem_sdiff.mp hh).2 ha) in1 hz hz'
  have c2 : U \ W ⊆ U \ V :=
    far ve vf disjoint_sdiff vf' jf' (fun hh => (mem_sdiff.mp hh).2 ha') in2 hz' hz
  have vw := congrArg (fun S => U \ S) (Subset.antisymm c1 c2)
  rw [Finset.sdiff_sdiff_eq_self sv,Finset.sdiff_sdiff_eq_self sw] at vw
  subst W
  have bb := (bridge_cross ve' vf' disjoint_sdiff ha' ha hb
    (show s(a,b) ∈ bridge E' F' a b' by rw [← e]; exact mem_insert_self _ _)).2
  change b = b' at bb
  subst b'
  have ee := congrArg (fun g => Inside g V) e
  rw [left_inside ve vf disjoint_sdiff _ hb,left_inside ve' vf' disjoint_sdiff _ hb] at ee
  change E = E' at ee
  subst E'
  have ff := congrArg (fun g => Inside g (U \ V)) e
  rw [bridge_comm E F,bridge_comm E F',
    left_inside vf ve disjoint_sdiff.symm _ ha,
    left_inside vf' ve disjoint_sdiff.symm _ ha] at ff
  change F = F' at ff
  subst F'
  rfl

lemma join_inj (U : Labels) (L : List ℕ) (d : ℕ) :
    Set.InjOn joinC ↑(joinData d (chains L) U) := by
  rintro ⟨V,A,B⟩ h ⟨W,A',B'⟩ k eq
  exact recover h k eq
end

section

/- Factorials in the labelled convolution cancel. -/

def fac (n : ℕ) : ℝ := n.factorial

lemma fac_pos (n : ℕ) : 0 < fac n := by
  unfold fac
  exact_mod_cast Nat.factorial_pos n

lemma labelled_sum (U : Labels) (g : ℕ → ℝ) :
    (∑ V ∈ U.powerset, fac V.card * fac (U \ V).card * g V.card) =
    fac U.card * ∑ k ∈ range (U.card+1), g k := by
  rw [sum_powerset, mul_sum]
  refine sum_congr rfl ?_
  intro k hk
  have kn := Nat.le_of_lt_succ (mem_range.mp hk)
  have c : (Nat.choose U.card k : ℝ) * fac k * fac (U.card-k) = fac U.card := by
    unfold fac
    exact_mod_cast Nat.choose_mul_factorial_mul_factorial kn
  calc
    _ = ∑ _V ∈ powersetCard k U, fac k * fac (U.card-k) * g k := by
      refine sum_congr rfl ?_
      intro V hv
      obtain ⟨hs,he⟩ := mem_powersetCard.mp hv
      rw [card_sdiff_of_subset hs,he]
    _ = _ := by
      rw [sum_const,card_powersetCard,nsmul_eq_mul,← mul_assoc,← mul_assoc,c]

def val (q : ℝ) : List ℕ → ℕ → ℝ
  | [], _ => 0
  | d::L, n => if L = [] then cc d n q else
      ∑ k ∈ range (n+1), cc d k q * val q L (n-k)

lemma val_nonneg {q : ℝ} (h : 0 < q) (L : List ℕ) (n : ℕ) :
    0 ≤ val q L n := by
  induction L generalizing n with
  | nil => simp [val]
  | cons d L ih =>
    rw [val]
    split
    · exact cc_nonneg h _ _
    · exact sum_nonneg (fun _ _ => mul_nonneg (cc_nonneg h _ _) (ih _))

lemma val_off (q : ℝ) (L : List ℕ) (n : ℕ)
    (e : n < L.length ∨ 3*L.length < n) : val q L n = 0 := by
  induction L generalizing n with
  | nil => simp [val]
  | cons d L ih =>
    simp only [List.length_cons] at e
    rw [val]
    split
    next h =>
      subst L
      simp only [List.length_nil] at e
      exact cc_zero (by omega) _ _
    next =>
      apply sum_eq_zero
      intro k hk
      have := mem_range.mp hk
      by_cases u : k = 0 ∨ 3 < k
      · rw [cc_zero u,zero_mul]
      · rw [ih _ (by omega),mul_zero]

lemma chain_weight (q : ℝ) (L : List ℕ) (U : Labels) :
    (∑ C ∈ chains L U, q^(C.2.2.card+1)) = fac U.card * val q L U.card := by
  induction L generalizing U with
  | nil => simp [val,chains]
  | cons d L ih =>
    by_cases ne : L = []
    · subst L
      rw [chains,if_pos rfl, val,if_pos rfl]
      have inj : Function.Injective lone := by
        rintro ⟨a,E⟩ ⟨b,F⟩ eq
        simp [lone] at eq
        exact Prod.ext eq.1 eq.2
      rw [sum_image inj.injOn]
      exact cells_weight _ _ _
    rw [chains, if_neg ne, val, if_neg ne, sum_image (join_inj _ _ _),
      joinData, sum_sigma, ← labelled_sum U (fun k => cc d k q * val q L (U.card-k))]
    refine sum_congr rfl ?_
    intro V hV
    have S := mem_powerset.mp hV
    rw [sum_product]
    calc
      _ = ∑ A ∈ cells V d, ∑ B ∈ chains L (U \ V),
          q^(A.2.card+1) * q^(B.2.2.card+1) := by
        refine sum_congr rfl ?_
        intro A ha
        refine sum_congr rfl ?_
        intro B hb
        obtain ⟨ha1,va,_⟩ := cells_iff.mp ha
        obtain ⟨hb1,_,vb,_⟩ := chain_info hb
        change q^((bridge A.2 B.2.2 A.1 B.1).card+1) = _
        rw [bridge_card va vb disjoint_sdiff ha1 hb1, ← pow_add]
        congr 1
        omega
      _ = _ := by
        simp only [← mul_sum,← sum_mul]
        rw [cells_weight,ih,card_sdiff_of_subset S]
        unfold fac
        ring
end

section

def site (r q : ℝ) (d : ℕ) : ℝ := ∑ k ∈ range 4, cc d k q * r^k

def value (L : List ℕ) (r q : ℝ) : ℝ := (L.map (site r q)).prod

lemma site1 (r q : ℝ) : site r q 1 = r*q := by
  norm_num [site,sum_range_succ,cc]
  ring

lemma site2 (r q : ℝ) : site r q 2 = r*q * (1+r*q) := by
  norm_num [site,sum_range_succ,cc]
  ring

lemma site3 (r q : ℝ) :
    site r q 3 = r*q * (1+r*q+(3+q)*(r*q)^2/2) := by
  norm_num [site,sum_range_succ,cc]
  ring

lemma site_sum (r q : ℝ) (d N : ℕ) (hn : 3 ≤ N) :
    (∑ k ∈ range (N+1), cc d k q * r^k) = site r q d := by
  symm
  refine sum_subset (range_mono (by omega : 4 ≤ N+1)) ?_
  intro k _ hk
  rw [cc_zero (Or.inr (by simp only [mem_range] at hk;omega)),zero_mul]

lemma value_eq (L : List ℕ) (r q : ℝ) (N : ℕ) (hl : L ≠ []) (hn : 3*L.length ≤ N) :
    (∑ k ∈ range (N+1), val q L k * r^k) = value L r q := by
  induction L generalizing N with
  | nil => contradiction
  | cons d L ih =>
    simp only [List.length_cons] at hn
    by_cases ne : L = []
    · subst L
      simp only [List.length_nil] at hn
      simpa [value,val] using site_sum r q d N (by omega)
    have hcomm : ∀ i j : ℕ, i ∈ range (N+1) ∧ j ∈ range (i+1) ↔
        i ∈ Ico j (N+1) ∧ j ∈ range (N+1) := by
      intro i j
      simp only [mem_range,mem_Ico]
      omega
    have v : value (d::L) r q = site r q d * value L r q := by simp [value]
    simp only [val,if_neg ne,sum_mul]
    rw [sum_comm' hcomm,v,← site_sum r q d N (by omega),sum_mul]
    refine sum_congr rfl ?_
    intro k hk
    by_cases h : 3 < k
    · simp [cc_zero (Or.inr h)]
    rw [sum_Ico_eq_sum_range,show N+1-k=N-k+1 by omega,
      ← ih (N-k) ne (by omega), mul_sum]
    apply sum_congr rfl
    intro j _
    rw [Nat.add_sub_cancel_left, pow_add]
    ring

lemma value_upper {r q : ℝ} (hr : 0 < r) (hq : 0 < q) (L : List ℕ) (N : ℕ) :
    (∑ k ∈ range (N+1), val q L k * r^k) ≤ value L r q := by
  by_cases h : L = []
  · simp [h,val,value]
  rw [← value_eq L r q (max N (3*L.length)) h (le_max_right _ _)]
  refine sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) ?_
  exact fun k _ _ => mul_nonneg (val_nonneg hq _ _) (pow_nonneg hr.le _)

lemma weighted_val_upper {r q : ℝ} (hr : 0 < r) (hq : 0 < q)
    (L : List ℕ) (N : ℕ) :
    (∑ k ∈ range (N+1), (k:ℝ) * (val q L k * r^k)) ≤
      3*L.length*value L r q := by
  apply le_trans _ (mul_le_mul_of_nonneg_left (value_upper hr hq L N)
    (by positivity : 0 ≤ 3*(L.length : ℝ)))
  rw [mul_sum]
  apply sum_le_sum
  intro k _
  by_cases h : 3*L.length < k
  · simp [val_off q L k (Or.inr h)]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast le_of_not_gt h)
    (mul_nonneg (val_nonneg hq _ _) (pow_nonneg hr.le _))
end

section

/- Change from arbitrary finite sets of natural-number labels to the
exact non-induced labelled subgraphs in the question. -/

variable {α : Type} {U V : Labels} {E F : Edges} {G : SimpleGraph α} {n : ℕ}

def Fits (G : SimpleGraph α) (U : Labels) (E : Edges) : Prop :=
  Valid U E ∧ ∃ f : ℕ → α, Set.InjOn f U ∧
    ∀ ⦃x y : ℕ⦄, s(x,y) ∈ E → G.Adj (f x) (f y)

def graphs (G : SimpleGraph α) (U : Labels) : Finset Edges :=
  (box U).powerset.filter (Fits G U)

def conns (G : SimpleGraph α) (U : Labels) : Finset Edges :=
  (graphs G U).filter (Joined U)

@[simp] lemma graphs_iff : E ∈ graphs G U ↔ Fits G U E := by
  simp only [graphs,mem_filter,mem_powerset]
  exact ⟨fun h => h.2, fun h => ⟨h.1.box_sub,h⟩⟩

@[simp] lemma conns_iff : E ∈ conns G U ↔ Fits G U E ∧ Joined U E := by
  simp [conns]

lemma Fits.restrict (h : Fits G U E) (sub : V ⊆ U) : Fits G V (Inside E V) := by
  obtain ⟨v,f,inj,edge⟩ := h
  exact ⟨v.inside _,f,inj.mono sub,fun i j m => edge (inside_iff.mp m).1⟩

def named (H : SimpleGraph (Fin n)) : Edges :=
  H.edgeFinset.image (Sym2.map Fin.val)

lemma named_mem (H : SimpleGraph (Fin n)) (i j : Fin n) :
    s(i.val,j.val) ∈ named H ↔ H.Adj i j := by
  rw [named, ← Sym2.map_mk, mem_image, ← H.mem_edgeSet, ← SimpleGraph.mem_edgeFinset]
  exact ⟨fun ⟨_,hz,eq⟩ => Sym2.map.injective Fin.val_injective eq ▸ hz, fun h => ⟨_,h,rfl⟩⟩

lemma named_valid (H : SimpleGraph (Fin n)) : Valid (range n) (named H) := by
  intro x y e
  obtain ⟨z,hz,ez⟩ := mem_image.mp e
  induction z using Sym2.inductionOn with
  | _ i j =>
    have ne : i.val ≠ j.val :=
      fun eq => ((H.mem_edgeSet.mp (SimpleGraph.mem_edgeFinset.mp hz)).ne (Fin.ext eq))
    rw [Sym2.map_mk] at ez
    rcases Sym2.eq_iff.mp ez with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · exact ⟨mem_range.mpr i.isLt, mem_range.mpr j.isLt,ne⟩
    · exact ⟨mem_range.mpr j.isLt, mem_range.mpr i.isLt,ne.symm⟩

lemma named_inj : Function.Injective (@named n) := by
  intro H J e
  apply SimpleGraph.ext
  funext i j
  exact propext (by rw [← named_mem,← named_mem J,e])

lemma labelled_iff {H : SimpleGraph (Fin n)} :
    H ∈ labeledSubgraphs G n ↔ EmbedsAsSubgraph H G := by
  simp [labeledSubgraphs]

lemma named_graphs [Nonempty α] (G : SimpleGraph α) (n : ℕ) :
    (labeledSubgraphs G n).image named = graphs G (range n) := by
  ext E
  rw [mem_image,graphs_iff]
  constructor
  · rintro ⟨H,h,rfl⟩
    obtain ⟨f,hf⟩ := labelled_iff.mp h
    let g (i : ℕ) : α := if h : i < n then f ⟨i,h⟩ else Classical.arbitrary _
    have hg (i : Fin n) : g i.val = f i := by simp [g]
    refine ⟨named_valid H,g,?_,?_⟩
    · intro x hx y hy eq
      have X := mem_range.mp hx
      have Y := mem_range.mp hy
      simp only [g,dif_pos X,dif_pos Y] at eq
      exact congrArg Fin.val (f.injective eq)
    · intro x y e
      obtain ⟨hx,hy,_⟩ := named_valid H e
      let i : Fin n := ⟨x,mem_range.mp hx⟩
      let j : Fin n := ⟨y,mem_range.mp hy⟩
      change G.Adj (g i.val) (g j.val)
      rw [hg,hg]
      exact hf _ _ ((named_mem H i j).mp e)
  · rintro ⟨v,g,hg,edge⟩
    let H : SimpleGraph (Fin n) :=
      { Adj := fun i j => s(i.val,j.val) ∈ E
        symm := ⟨fun _ _ e => swap_edge.mpr e⟩
        loopless := ⟨fun _ e => (v e).2.2 rfl⟩ }
    have eq : named H = E := by
      ext z
      induction z using Sym2.inductionOn with
      | _ x y =>
        constructor
        · intro e
          obtain ⟨hx,hy,_⟩ := named_valid H e
          exact (named_mem H ⟨x,mem_range.mp hx⟩ ⟨y,mem_range.mp hy⟩).mp e
        · intro e
          obtain ⟨hx,hy,_⟩ := v e
          exact (named_mem H ⟨x,mem_range.mp hx⟩ ⟨y,mem_range.mp hy⟩).mpr e
    refine ⟨H,labelled_iff.mpr ?_,eq⟩
    exact ⟨⟨fun i => g i.val,fun i j e => Fin.ext (hg (mem_range.mpr i.isLt)
      (mem_range.mpr j.isLt) e)⟩,fun i j h => edge h⟩

lemma named_card (H : SimpleGraph (Fin n)) : (named H).card = H.edgeSet.ncard := by
  rw [named, card_image_of_injective _ (Sym2.map.injective Fin.val_injective),
    ← Set.ncard_coe_finset H.edgeFinset,SimpleGraph.coe_edgeFinset]

lemma density_eq [Nonempty α] (G : SimpleGraph α) (n : ℕ) :
    density G n = (∑ E ∈ graphs G (range n), (E.card:ℝ)) /
      ((n:ℝ) * ((graphs G (range n)).card:ℝ)) := by
  rw [density,← named_graphs,card_image_of_injective _ named_inj,sum_image named_inj.injOn]
  simp only [named_card]
end

section

/- A counting inequality allowing multiple encodings of the same object. -/

lemma cover_sum {α β : Type} {s : Finset α} {t : Finset β}
    (f : α → ℝ) (g : β → ℝ) (decode : β → α) (nn : ∀ b ∈ t, 0 ≤ g b)
    (sur : ∀ a ∈ s, ∃ b ∈ t, decode b = a ∧ f a ≤ g b) :
    (∑ a ∈ s, f a) ≤ ∑ b ∈ t, g b := by
  calc
    _ ≤ ∑ a ∈ s, ∑ b ∈ t, if decode b = a then g b else 0 := by
      refine sum_le_sum ?_
      intro a ha
      obtain ⟨b,hb,e,l⟩ := sur a ha
      apply le_trans _ (single_le_sum
        (f := fun b => if decode b = a then g b else 0) (s := t) ?_ hb)
      · simpa [e] using l
      · intro i hi
        split
        · exact nn i hi
        · exact le_rfl
    _ ≤ _ := by
      rw [sum_comm]
      apply sum_le_sum
      intro b hb
      by_cases h : decode b ∈ s
      · simp [h]
      · simp [h,nn b hb]

variable {α : Type} {G : SimpleGraph α} {U V : Labels} {E : Edges} {x : ℕ}

lemma split_component (v : Valid U E) (hx : x ∈ U) :
    ∃ S ⊆ U, x ∈ S ∧ Joined S (Inside E S) ∧
      Inside E S ∪ Inside E (U \ S) = E := by
  let T := U.powerset.filter (fun S => x ∈ S ∧ Stable (· ∈ S) E)
  have hu : U ∈ T := by
    refine mem_filter.mpr ⟨mem_powerset.mpr Subset.rfl,hx,?_⟩
    intro a b m
    exact ⟨fun _ => (v m).2.1,fun _ => (v m).1⟩
  obtain ⟨S,hs,mn⟩ := exists_min_image T Finset.card ⟨U,hu⟩
  obtain ⟨su,xs,st⟩ := mem_filter.mp hs
  have sub := mem_powerset.mp su
  refine ⟨S,sub,xs,?_,?_⟩
  · intro P p i j hi hj
    let R := S.filter (fun a => P a ↔ P x)
    have r : R ⊆ S := filter_subset _ _
    have tr : R ∈ T := by
      refine mem_filter.mpr ⟨mem_powerset.mpr (r.trans sub),mem_filter.mpr ⟨xs,Iff.rfl⟩,?_⟩
      intro a b e
      simp only [R,mem_filter]
      rw [show a ∈ S ↔ b ∈ S from st e]
      by_cases m : b ∈ S
      · rw [p (inside_iff.mpr ⟨e,(st e).mpr m,m⟩)]
      · simp [m]
    have eq : R = S := eq_of_subset_of_card_le r (mn R tr)
    have h1 := (mem_filter.mp (show i ∈ R by rw [eq];exact hi)).2
    have h2 := (mem_filter.mp (show j ∈ R by rw [eq];exact hj)).2
    exact h1.trans h2.symm
  · ext z
    induction z using Sym2.inductionOn with
    | _ i j =>
      rw [mem_union, inside_iff,inside_iff]
      constructor
      · exact fun h => h.elim (·.1) (·.1)
      intro e
      by_cases hi : i ∈ S
      · exact Or.inl ⟨e, hi,(st e).mp hi⟩
      · exact Or.inr ⟨e,mem_sdiff.mpr ⟨(v e).1,hi⟩,
          mem_sdiff.mpr ⟨(v e).2.1,fun h => hi ((st e).mpr h)⟩⟩

abbrev Marked := Σ _ : Labels, ℕ × Edges × Edges

def decomps (G : SimpleGraph α) (U : Labels) : Finset Marked :=
  U.powerset.sigma (fun S => S ×ˢ ((conns G S) ×ˢ (graphs G (U \ S))))

lemma mark_sum (G : SimpleGraph α) (U : Labels) {q : ℝ} (hq : 0 < q) :
    U.card * (∑ E ∈ graphs G U, q^E.card) ≤
    ∑ S ∈ U.powerset, S.card *
      (∑ E ∈ conns G S, q^E.card) * (∑ F ∈ graphs G (U \ S), q^F.card) := by
  have g := cover_sum (s := U ×ˢ graphs G U) (t := decomps G U)
    (fun p => q^p.2.card) (fun p => q^p.2.2.1.card * q^p.2.2.2.card)
    (fun p => (p.2.1,p.2.2.1 ∪ p.2.2.2)) (by intros;positivity)
  have u : (∑ p ∈ U ×ˢ graphs G U, q^p.2.card) ≤
      ∑ p ∈ decomps G U, q^p.2.2.1.card * q^p.2.2.2.card := by
    apply g
    rintro ⟨x,E⟩ he
    obtain ⟨hx,hs⟩ := mem_product.mp he
    have fit := graphs_iff.mp hs
    obtain ⟨S,su,xs,c,e⟩ := split_component fit.1 hx
    have h1 := fit.restrict su
    have h2 := fit.restrict (show U \ S ⊆ U from sdiff_subset)
    refine ⟨⟨S,x,Inside E S,Inside E (U \ S)⟩,
      mem_sigma.mpr ⟨mem_powerset.mpr su,mem_product.mpr ⟨xs,mem_product.mpr
        ⟨conns_iff.mpr ⟨h1,c⟩,graphs_iff.mpr h2⟩⟩⟩,?_,?_⟩
    · exact Prod.ext rfl e
    · have c := card_union_of_disjoint (h1.1.disjoint h2.1 disjoint_sdiff)
      rw [e] at c
      change q^E.card ≤ q^(Inside E S).card * q^(Inside E (U \ S)).card
      rw [c,pow_add]
  simp only [decomps,sum_sigma,sum_product,sum_const,nsmul_eq_mul, ← mul_sum,← sum_mul] at u
  simpa only [mul_assoc] using u
end

section

/- Majorize the weighted count for the full class from a bound on connected
graphs. Marking a label avoids using an exponential formula. The constant
must be uniform over all extensions of a given finite initial part. -/

variable {α : Type} {q r : ℝ} {U : Labels} {G : SimpleGraph α}

def mass (r q : ℝ) (T : Finset Edges) (n : ℕ) : ℝ :=
  (∑ E ∈ T, q^E.card) * r^n

lemma mass_nn (hr : 0 < r) (hq : 0 < q) (T : Finset Edges) (n : ℕ) :
    0 ≤ mass r q T n := by
  unfold mass
  positivity

def crude (r q : ℝ) (n : ℕ) : ℝ :=
  (2:ℝ)^(n*n) * (1+q)^(n*n) * r^n

lemma crude_nn (hr : 0 < r) (hq : 0 < q) (n : ℕ) : 0 ≤ crude r q n := by
  unfold crude
  positivity

lemma crude_bound (hr : 0 < r) (hq : 0 < q) {T : Finset Edges}
    (s : T ⊆ (box U).powerset) :
    mass r q T U.card ≤ fac U.card * crude r q U.card := by
  have h : (box U).card ≤ U.card*U.card := by
    rw [← card_product]
    exact card_image_le
  have hT : (T.card:ℝ) ≤ (2:ℝ)^(U.card*U.card) := by
    have H := card_le_card s
    rw [card_powerset] at H
    exact_mod_cast H.trans (Nat.pow_le_pow_right (by decide) h)
  have h1 : 1 ≤ fac U.card := by
    unfold fac
    exact_mod_cast Nat.factorial_pos U.card
  apply le_trans _ (le_mul_of_one_le_left (crude_nn hr hq _) h1)
  apply mul_le_mul_of_nonneg_right _ (pow_nonneg hr.le U.card)
  apply le_trans _ (mul_le_mul_of_nonneg_right hT
    (by positivity : 0 ≤ (1+q)^(U.card*U.card)))
  rw [← nsmul_eq_mul]
  apply sum_le_card_nsmul
  intro E he
  exact (pow_le_pow_left₀ hq.le (show q ≤ 1+q by linarith) _).trans
    (pow_le_pow_right₀ (by linarith) ((card_le_card (mem_powerset.mp (s he))).trans h))

lemma marked (G : SimpleGraph α) (U : Labels) (hr : 0 < r) (hq : 0 < q) :
    U.card * mass r q (graphs G U) U.card ≤
    ∑ S ∈ U.powerset, S.card *
      mass r q (conns G S) S.card * mass r q (graphs G (U \ S)) (U \ S).card := by
  unfold mass
  rw [← mul_assoc]
  apply le_trans (mul_le_mul_of_nonneg_right (mark_sum G U hq) (pow_nonneg hr.le U.card))
  rw [sum_mul]
  apply le_of_eq
  refine sum_congr rfl ?_
  intro S hS
  rw [show U.card = S.card + (U \ S).card by
    rw [card_sdiff_of_subset (mem_powerset.mp hS),Nat.add_sub_of_le
      (card_le_card (mem_powerset.mp hS))],pow_add]
  ring

def ComponentBound (G : SimpleGraph α) (r q : ℝ) (b : ℕ → ℝ) : Prop :=
  ∀ S : Labels, mass r q (conns G S) S.card ≤ fac S.card * b S.card

lemma uniform_bound (hr : 0 < r) (hq : 0 < q) {b : ℕ → ℝ} (hb : ∀ k, 0 ≤ b k)
    {B : ℝ} (hl : ∀ n : ℕ, (∑ k ∈ range (n+1), (k:ℝ) * b k) ≤ B) :
    ∃ C : ℝ, 0 < C ∧ ∀ {β : Type} (H : SimpleGraph β), ComponentBound H r q b →
       ∀ S : Labels, mass r q (graphs H S) S.card ≤ fac S.card * C := by
  obtain ⟨N,hN⟩ := exists_nat_gt B
  let C := 1 + ∑ k ∈ range (N+1), crude r q k
  have cp : 0 < C := add_pos_of_pos_of_nonneg zero_lt_one (sum_nonneg
    (fun _ _ => crude_nn hr hq _))
  refine ⟨C,cp,?_⟩
  intro β H hc S
  induction S using Finset.strongInductionOn with
  | _ S ih =>
    have fp := fac_pos S.card
    by_cases h : S.card ≤ N
    · refine (crude_bound hr hq (filter_subset _ _)).trans (mul_le_mul_of_nonneg_left ?_ fp.le)
      exact le_add_of_nonneg_of_le zero_le_one (single_le_sum
        (f := crude r q) (fun _ _ => crude_nn hr hq _) (mem_range.mpr (by omega)))
    have hp : (B:ℝ) < S.card := hN.trans (by exact_mod_cast lt_of_not_ge h)
    have hn : (0:ℝ) < S.card := by exact_mod_cast (show 0 < S.card by omega)
    apply le_of_mul_le_mul_left _ hn
    apply (marked H S hr hq).trans
    calc
      _ ≤ ∑ T ∈ S.powerset, fac T.card * fac (S \ T).card *
          ((T.card:ℝ) * b T.card * C) := by
        apply sum_le_sum
        intro T ht
        by_cases he : T.card = 0
        · simp [he]
        have st : S \ T ⊂ S := ssubset_iff_of_subset sdiff_subset |>.mpr (by
          obtain ⟨x,hx⟩ := card_pos.mp (Nat.pos_of_ne_zero he)
          exact ⟨x, mem_powerset.mp ht hx, fun e => (mem_sdiff.mp e).2 hx⟩)
        have hf := fac_pos T.card
        have hbt := hb T.card
        apply (mul_le_mul (mul_le_mul_of_nonneg_left (hc T) (Nat.cast_nonneg _))
          (ih (S \ T) st) (mass_nn hr hq _ _) (by positivity)).trans
        exact le_of_eq (by ring)
      _ = fac S.card * ((∑ k ∈ range (S.card+1), (k:ℝ)*b k) * C) := by
        rw [sum_mul]
        exact labelled_sum S (fun k => (k:ℝ) * b k * C)
      _ ≤ fac S.card * ((S.card:ℝ) * C) := by
        exact mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right ((hl _).trans hp.le) cp.le) fp.le
      _ = _ := by ring

end

section

/- Change the edge weight from one to exp t. If the mean is on the
specified side of d, the tangent bound on exp gives the inequality in
the direction needed. It works for both signs of t. -/

variable {α : Type} {x t d C : ℝ} {G : SimpleGraph α} {U : Labels} {n : ℕ}

def tilt (x d t : ℝ) : ℝ := x * Real.exp (-d*t)

lemma tilt_pos (hx : 0 < x) (d t : ℝ) : 0 < tilt x d t := by
  unfold tilt
  positivity

lemma tangent (D : Finset Edges) (n : ℕ) (hx : 0 < x)
    (hs : 0 ≤ t * ((∑ E ∈ D, (E.card : ℝ)) - d * (n:ℝ) * D.card)) :
    (D.card:ℝ) * x^n ≤ mass (tilt x d t) (Real.exp t) D n := by
  have hh : (D.card:ℝ) ≤ ∑ E ∈ D, Real.exp (t*((E.card:ℝ)-d*n)) := by
    calc
      _ ≤ ∑ E ∈ D, (t*((E.card:ℝ)-d*n)+1) := by
        rw [sum_add_distrib, ← mul_sum, sum_sub_distrib, sum_const, sum_const,
          nsmul_eq_mul, nsmul_eq_mul, mul_one]
        linarith
      _ ≤ _ := sum_le_sum (fun _ _ => Real.add_one_le_exp _)
  refine (mul_le_mul_of_nonneg_right hh (pow_nonneg hx.le _)).trans (le_of_eq ?_)
  rw [mass,sum_mul,sum_mul]
  refine sum_congr rfl ?_
  intro E _
  rw [tilt, mul_pow, ← Real.exp_nat_mul, ← Real.exp_nat_mul,
    mul_left_comm, ← Real.exp_add, mul_comm _ (x^n)]
  congr 2
  ring

/- This also deals with counting only connected graphs. In fact an
arbitrary subset of the disconnected graphs can be kept at each size. -/

def Admissible (G : SimpleGraph α) (n : ℕ) (D : Finset Edges) : Prop :=
  conns G (range n) ⊆ D ∧ D ⊆ graphs G (range n)

def mean (n : ℕ) (D : Finset Edges) : ℝ :=
  (∑ E ∈ D, (E.card : ℝ)) / ((n:ℝ) * D.card)

lemma all_admissible (G : SimpleGraph α) (n : ℕ) :
    Admissible G n (graphs G (range n)) := ⟨filter_subset _ _,Subset.rfl⟩

lemma just_admissible (G : SimpleGraph α) (n : ℕ) :
    Admissible G n (conns G (range n)) := ⟨Subset.rfl,filter_subset _ _⟩

lemma transfer {D : Finset Edges} (ok : Admissible G n D) (hx : 0 < x) (hn : 0 < n)
    (hs : 0 ≤ t * (mean n D - d)) :
    (D.card:ℝ) * x^n ≤
      mass (tilt x d t) (Real.exp t) (graphs G (range n)) n := by
  refine le_trans (b := mass (tilt x d t) (Real.exp t) D n) ?_ ?_
  case refine_2 =>
    have hp := tilt_pos hx d t
    exact mul_le_mul_of_nonneg_right (sum_le_sum_of_subset_of_nonneg ok.2
      (fun E _ _ => by positivity)) (pow_nonneg hp.le _)
  apply tangent _ n hx
  unfold mean at hs
  by_cases he : D = ∅
  · simp [he]
  have h : 0 < D.card := card_pos.mpr (nonempty_iff_ne_empty.mpr he)
  have hp : (0:ℝ) < n * (D.card : ℝ) := by positivity
  have hm := mul_nonneg hs hp.le
  rw [mul_assoc, sub_mul, div_mul_cancel₀ _ hp.ne', ← mul_assoc d] at hm
  exact hm

def Contains (G : SimpleGraph α) (L : List ℕ) : Prop :=
  ∀ U : Labels, ∀ P ∈ chains L U, Fits G U P.2.2

lemma lower_count {L : List ℕ} (h : Contains G L) (U : Labels)
    {D : Finset Edges} (incl : conns G U ⊆ D) :
    fac U.card * val 1 L U.card ≤ (U.card:ℝ)^2 * D.card := by
  rw [← chain_weight]
  have s : chains L U ⊆ U ×ˢ (U ×ˢ D) := by
    intro P hp
    obtain ⟨a,b,_,j⟩ := chain_info hp
    exact mem_product.mpr ⟨a,mem_product.mpr ⟨b,incl (conns_iff.mpr ⟨h U P hp,j⟩)⟩⟩
  have k := card_le_card s
  rw [card_product, card_product, ← mul_assoc, ← sq] at k
  simp only [one_pow,sum_const,nsmul_eq_mul,mul_one]
  exact_mod_cast k

lemma poly_bound {L : List ℕ}
    (hx : 0 < x) (cp : 0 < C) (hl : L ≠ []) (hc : Contains G L)
    (h : ∀ U : Labels, mass (tilt x d t) (Real.exp t) (graphs G U) U.card ≤ fac U.card * C)
    (hs : ∀ n : ℕ, L.length ≤ n → ∃ D, Admissible G n D ∧ 0 ≤ t * (mean n D - d)) :
    value L x 1 ≤ (3*(L.length:ℝ)+1)^3 * C := by
  rw [← value_eq L x 1 (3*L.length) hl le_rfl]
  have lp : 0 < L.length := List.length_pos_iff.mpr hl
  apply le_trans (sum_le_card_nsmul _ _ (((3:ℝ)*L.length+1)^2 * C) ?_)
  · rw [nsmul_eq_mul,card_range]
    push_cast
    exact le_of_eq (by ring)
  intro n hn
  have hn' := mem_range.mp hn
  by_cases e : n < L.length
  · rw [val_off _ _ _ (Or.inl e),zero_mul]
    positivity
  obtain ⟨D,ok,u⟩ := hs n (by omega)
  have h1 := lower_count hc (range n) ok.1
  have h2 := h (range n)
  rw [card_range] at h1 h2
  have h3 := (transfer ok hx (show 0 < n by omega) u).trans h2
  apply le_of_mul_le_mul_left _ (fac_pos n)
  calc
    _ = fac n * val 1 L n * x^n := by ring
    _ ≤ ((n:ℝ)^2 * D.card) * x^n :=
      mul_le_mul_of_nonneg_right h1 (pow_nonneg hx.le _)
    _ ≤ (3*(L.length:ℝ)+1)^2 * (fac n * C) := by
      rw [mul_assoc]
      exact mul_le_mul (pow_le_pow_left₀ (by positivity)
        (by exact_mod_cast hn'.le) _) h3 (by positivity) (by positivity)
    _ = _ := by ring

end

section

/- The host has finite rows. Each column of a row is a clique on at most
three vertices. Only the roots link successive columns. Unused vertices
of this fixed countably infinite carrier are isolated. -/

structure Row where
  len : ℕ
  cap : ℕ → ℕ

abbrev Rows := ℕ → Row

structure Node where
  row : ℕ
  col : ℕ
  pos : Fin 3

def root (i j : ℕ) : Node := ⟨i,j,0⟩

instance : Infinite Node :=
  Infinite.of_injective (fun i => root i 0) (fun _ _ e => congrArg Node.row e)

def live (T : Rows) (x : Node) : Prop :=
  x.col < (T x.row).len ∧ x.pos.val < (T x.row).cap x.col

def near (a b : Node) : Prop :=
  (a.col = b.col ∧ a.pos ≠ b.pos) ∨
  (a.pos = 0 ∧ b.pos = 0 ∧ (a.col+1 = b.col ∨ b.col+1 = a.col))

def host (T : Rows) : SimpleGraph Node where
  Adj a b := live T a ∧ live T b ∧ a.row = b.row ∧ near a b
  symm := by
    constructor
    rintro a b ⟨ha,hb,h,e⟩
    refine ⟨hb,ha,h.symm,?_⟩
    rcases e with ⟨u,v⟩|⟨u,v,w⟩
    · exact Or.inl ⟨u.symm,Ne.symm v⟩
    · exact Or.inr ⟨v,u,w.symm⟩
  loopless := by
    constructor
    rintro a ⟨_,_,_,h⟩
    simp [near] at h

def seg (w : ℕ → ℕ) (j : ℕ) (m : ℕ) := (List.range m).map (fun k => w (j+k))

@[simp] lemma seg_zero (w : ℕ → ℕ) (j : ℕ) : seg w j 0 = [] := rfl

@[simp] lemma seg_len (w : ℕ → ℕ) (j m : ℕ) : (seg w j m).length = m := by simp [seg]

lemma seg_cons (w : ℕ → ℕ) (j m : ℕ) :
    seg w j (m+1) = w j :: seg w (j+1) m := by
  simp [seg,List.range_succ_eq_map,Function.comp_def, Nat.add_assoc, Nat.add_comm 1]

lemma seg_append (w : ℕ → ℕ) (j m n : ℕ) :
    seg w j (m+n) = seg w j m ++ seg w (j+m) n := by
  simp [seg,List.range_add,Function.comp_def,Nat.add_assoc]

lemma seg_ne {m : ℕ} (w : ℕ → ℕ) (j : ℕ) (hm : 0 < m) : seg w j m ≠ [] := by
  intro h
  have := congrArg List.length h
  simp at this
  omega

lemma seg_congr {w z : ℕ → ℕ} {i j : ℕ} (h : ∀ k, w (i+k) = z (j+k)) (m : ℕ) :
    seg w i m = seg z j m := by
  unfold seg
  rw [show (fun k => w (i+k)) = (fun k => z (j+k)) from funext h]

variable {U : Labels} {a d : ℕ} {T : Rows} {i j : ℕ} {E : Edges}

lemma seat (ha : a ∈ U) (hd : U.card ≤ d) (ht : U.card ≤ 3) :
    ∃ f : ℕ → Fin 3, Set.InjOn f U ∧ f a = 0 ∧ ∀ x ∈ U, (f x).val < d := by
  let z : Fin U.card := ⟨0,card_pos.mpr ⟨a,ha⟩⟩
  let g := (equivFin U).trans (Equiv.swap (equivFin U ⟨a,ha⟩) z)
  let f (x : ℕ) : Fin 3 := if h : x ∈ U then Fin.castLE ht (g ⟨x,h⟩) else 0
  have eq (x : ℕ) (h : x ∈ U) : (f x).val = (g ⟨x,h⟩).val := by simp [f,h]
  refine ⟨f,?_,?_,?_⟩
  · intro x hx y hy e
    have t := congrArg Fin.val e
    rw [eq x hx,eq y hy] at t
    exact congrArg Subtype.val (g.injective (Fin.ext t))
  · apply Fin.ext
    rw [eq a ha]
    simp [g,z]
  · intro x hx
    rw [eq x hx]
    exact (g ⟨x,hx⟩).isLt.trans_le hd

def Maps (T : Rows) (U : Labels) (E : Edges) (f : ℕ → Node) : Prop :=
  Set.InjOn f U ∧ ∀ ⦃x y : ℕ⦄, s(x,y) ∈ E → (host T).Adj (f x) (f y)

lemma seat_cell (h : (a,E) ∈ cells U ((T i).cap j)) (hj : j < (T i).len) :
    ∃ f : ℕ → Node, Maps T U E f ∧ f a = root i j ∧
      ∀ x ∈ U, live T (f x) ∧ (f x).col = j := by
  obtain ⟨ha,v,_,hd,ht⟩ := cells_iff.mp h
  obtain ⟨g,hg,eq,lim⟩ := seat ha hd ht
  let f (x : ℕ) : Node := ⟨i,j,g x⟩
  have l : ∀ x ∈ U, live T (f x) := fun x hx => ⟨hj,lim x hx⟩
  refine ⟨f,⟨fun _ hx _ hy e => hg hx hy (congrArg Node.pos e),?_⟩,
    show f a = root i j by simp [f,root,eq],fun x hx => ⟨l x hx,rfl⟩⟩
  intro x y m
  obtain ⟨hx,hy,ne⟩ := v m
  exact ⟨l x hx,l y hy,rfl,Or.inl ⟨rfl,fun e => ne (hg hx hy e)⟩⟩

end

section

variable {U V : Labels} {a b : ℕ} {T : Rows} {i j m : ℕ} {E F : Edges}

lemma seat_link (ha : a ∈ V) (hb : b ∈ U \ V)
    (ve : Valid V E) (vf : Valid (U \ V) F) {f g : ℕ → Node}
    (hf : Maps T V E f) (hg : Maps T (U \ V) F g)
    (fa : f a = root i j) (gb : g b = root i (j+1))
    (lf : ∀ x ∈ V, live T (f x) ∧ (f x).col = j)
    (lg : ∀ x ∈ U \ V, live T (g x) ∧ j+1 ≤ (g x).col) :
    ∃ p : ℕ → Node, Maps T U (bridge E F a b) p ∧ p a = root i j ∧
      ∀ x ∈ U, live T (p x) ∧ j ≤ (p x).col := by
  let p (x : ℕ) := if x ∈ V then f x else g x
  have pv (x) (hx : x ∈ V) : p x = f x := if_pos hx
  have pw (x) (hx : x ∈ U \ V) : p x = g x := if_neg (mem_sdiff.mp hx).2
  have pc (x) (hx : x ∈ U) : x ∈ V ↔ (p x).col = j := by
    by_cases h : x ∈ V
    · simp [pv x h,(lf x h).2,h]
    have hw := mem_sdiff.mpr ⟨hx,h⟩
    rw [pw x hw]
    exact ⟨fun u => (h u).elim,fun t => (Nat.ne_of_gt (lg x hw).2 t).elim⟩
  have lk : (host T).Adj (p a) (p b) := by
    rw [pv a ha,pw b hb]
    refine ⟨(lf a ha).1,(lg b hb).1,?_,?_⟩
    · rw [fa,gb]; rfl
    · rw [fa,gb]; exact Or.inr ⟨rfl,rfl,Or.inl rfl⟩
  refine ⟨p,⟨?_,?_⟩,(pv a ha).trans fa,?_⟩
  · intro x hx y hy eq
    have k : x ∈ V ↔ y ∈ V := by rw [pc x hx,pc y hy,eq]
    by_cases h : x ∈ V
    · rw [pv x h,pv y (k.mp h)] at eq
      exact hf.1 h (k.mp h) eq
    have xw := mem_sdiff.mpr ⟨hx,h⟩
    have yw := mem_sdiff.mpr ⟨hy,mt k.mpr h⟩
    rw [pw x xw,pw y yw] at eq
    exact hg.1 xw yw eq
  · intro x y e
    rcases mem_insert.mp e with h|h
    · rcases Sym2.eq_iff.mp h with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
      · exact lk
      · exact lk.symm
    rcases mem_union.mp h with h|h
    · rw [pv x (ve h).1,pv y (ve h).2.1]
      exact hf.2 h
    · rw [pw x (vf h).1,pw y (vf h).2.1]
      exact hg.2 h
  · intro x hx
    by_cases h : x ∈ V
    · rw [pv x h]
      exact ⟨(lf x h).1,(lf x h).2.ge⟩
    have hw := mem_sdiff.mpr ⟨hx,h⟩
    rw [pw x hw]
    exact ⟨(lg x hw).1,Nat.le_of_lt (lg x hw).2⟩

lemma seat_chain {C : Chain} (hm : j+m ≤ (T i).len)
    (h : C ∈ chains (seg (T i).cap j m) U) :
    ∃ p : ℕ → Node, Maps T U C.2.2 p ∧ p C.1 = root i j ∧
      ∀ x ∈ U, live T (p x) ∧ j ≤ (p x).col := by
  induction m generalizing j U C with
  | zero => simp [chains] at h
  | succ m ih =>
    rw [seg_cons] at h
    by_cases e : m = 0
    · subst m
      rw [seg_zero] at h
      obtain ⟨f,hf,eq,l⟩ := seat_cell (chains_one.mp h).1 hm
      exact ⟨f,hf,eq,fun x hx => ⟨(l x hx).1,(l x hx).2.ge⟩⟩
    rw [chains, if_neg (seg_ne _ _ (Nat.pos_of_ne_zero e))] at h
    obtain ⟨⟨V,A,B⟩,hm',rfl⟩ := mem_image.mp h
    obtain ⟨_,ca,cb⟩ := in_join.mp hm'
    obtain ⟨ha,ve,_⟩ := cells_iff.mp ca
    obtain ⟨hb,_,vf,_⟩ := chain_info cb
    obtain ⟨f,hf,fa,lf⟩ := seat_cell (a := A.1) (E := A.2) ca (by omega)
    obtain ⟨g,hg,gb,lg⟩ := ih (j := j+1) (by omega) cb
    exact seat_link ha hb ve vf hf hg fa gb lf lg

lemma contains_row (T : Rows) (i : ℕ) :
    Contains (host T) (seg (T i).cap 0 (T i).len) := by
  intro U C h
  obtain ⟨p,hp,_⟩ := seat_chain (T := T) (i := i) (j := 0)
    (m := (T i).len) (by omega) h
  exact ⟨(chain_info h).2.2.1,p,hp⟩

end

section

/- The reverse inclusion for connected subgraphs. A cut between
columns can be crossed in just one way. -/

variable {U V : Labels} {E : Edges} {a b i j : ℕ} {T : Rows} {f : ℕ → Node}

lemma cross_exists (v : Valid U E) (h : Joined U E) (s : V ⊆ U)
    (hn : V.Nonempty) (hw : (U \ V).Nonempty) :
    ∃ a ∈ V, ∃ b ∈ U \ V, s(a,b) ∈ E := by
  by_contra! bad
  obtain ⟨a,ha⟩ := hn
  obtain ⟨b,hb⟩ := hw
  apply (mem_sdiff.mp hb).2
  refine (h (· ∈ V) ?_ (s ha) (mem_sdiff.mp hb).1).mp ha
  intro x y e
  constructor
  · intro hx
    by_contra hy
    exact bad x hx y (mem_sdiff.mpr ⟨(v e).2.1,hy⟩) e
  · intro hy
    by_contra hx
    exact bad y hy x (mem_sdiff.mpr ⟨(v e).1,hx⟩) (swap_edge.mp e)

lemma cross_split (v : Valid U E) (h : Joined U E) (s : V ⊆ U)
    (ha : a ∈ V) (hb : b ∈ U \ V) (e : s(a,b) ∈ E)
    (unique : ∀ x ∈ V, ∀ y ∈ U \ V, s(x,y) ∈ E → x = a ∧ y = b) :
    Joined V (Inside E V) ∧ Joined (U \ V) (Inside E (U \ V)) ∧
    E = bridge (Inside E V) (Inside E (U \ V)) a b := by
  have eq : E = bridge (Inside E V) (Inside E (U \ V)) a b := by
    ext t
    induction t using Sym2.inductionOn with
    | _ x y =>
      rw [bridge,mem_insert,mem_union,inside_iff,inside_iff]
      constructor
      · intro m
        by_cases hx : x ∈ V
        · by_cases hy : y ∈ V
          · exact Or.inr (Or.inl ⟨m,hx,hy⟩)
          exact Or.inl (Sym2.eq_iff.mpr (.inl (unique x hx y
            (mem_sdiff.mpr ⟨(v m).2.1,hy⟩) m)))
        have hw := mem_sdiff.mpr ⟨(v m).1,hx⟩
        by_cases hy : y ∈ V
        · have t := unique y hy x hw (swap_edge.mp m)
          exact Or.inl (Sym2.eq_iff.mpr (.inr ⟨t.2,t.1⟩))
        exact Or.inr (Or.inr ⟨m,hw,mem_sdiff.mpr ⟨(v m).2.1,hy⟩⟩)
      · rintro (eq|g|g)
        · rw [eq]; exact e
        · exact g.1
        · exact g.1
  refine ⟨bridge_const (v.inside _) (v.inside _) disjoint_sdiff ha hb ?_,
    bridge_const (v.inside _) (v.inside _) disjoint_sdiff.symm hb ha ?_,eq⟩
  · rw [union_sdiff_of_subset s,← eq]
    exact h
  · rw [union_comm,union_sdiff_of_subset s,bridge_comm,← eq]
    exact h

structure Located (T : Rows) (U : Labels) (E : Edges) (f : ℕ → Node) (i : ℕ) : Prop where
  valid : Valid U E
  maps : Maps T U E f
  site : ∀ x ∈ U, (f x).row = i ∧ live T (f x)

lemma locate (h : Fits (host T) U E) (k : Joined U E) (hc : 1 < U.card) :
    ∃ i f, Located T U E f i := by
  obtain ⟨v,f,hf,edge⟩ := h
  obtain ⟨a,ha⟩ := card_pos.mp (show 0 < U.card by omega)
  refine ⟨(f a).row,f,v,⟨hf,edge⟩,?_⟩
  intro x hx
  have st : Stable (fun z => (f z).row = (f a).row) E :=
    fun _ _ e => by dsimp only; rw [(edge e).2.2.1]
  refine ⟨(k _ st ha hx).mp rfl,?_⟩
  have d : ∃ y ∈ U, x ≠ y := by
    by_contra! bad
    exact hc.not_ge (card_le_one.mpr (fun l hl r hr => (bad l hl).symm.trans (bad r hr)))
  obtain ⟨y,hy,hxy⟩ := d
  obtain ⟨z,e⟩ := markNeighbor k hx hy hxy
  exact (edge e).1

lemma Located.part (l : Located T U E f i) (s : V ⊆ U) : Located T V (Inside E V) f i :=
  ⟨l.valid.inside _,⟨l.maps.1.mono s,fun _ _ h => l.maps.2 (inside_iff.mp h).1⟩,
    fun x hx => l.site x (s hx)⟩

lemma node_eq {x y : Node} (h : x.row = y.row) (k : x.col = y.col) (l : x.pos = y.pos) :
    x = y := by cases x; cases y; simp_all

lemma Located.bound (l : Located T U E f i) : U.card ≤ 3*(T i).len := by
  rw [← card_range 3,← card_range (T i).len,← card_product]
  refine card_le_card_of_injOn (fun x => ((f x).pos.val,(f x).col)) ?_ ?_
  · intro x hx
    obtain ⟨r,h,_⟩ := l.site x hx
    rw [r] at h
    exact mem_product.mpr ⟨mem_range.mpr (f x).pos.isLt,mem_range.mpr h⟩
  · intro x hx y hy e
    exact l.maps.1 hx hy (node_eq ((l.site x hx).1.trans (l.site y hy).1.symm)
      (congrArg Prod.snd e) (Fin.ext (congrArg Prod.fst e)))

lemma Located.cell (l : Located T U E f i) (h : Joined U E) (ha : a ∈ U)
    (c : ∀ x ∈ U, (f x).col = j) {d : ℕ} (hd : (T i).cap j ≤ d) :
    (a,E) ∈ cells U d := by
  have inj : Set.InjOn (fun x => (f x).pos.val) U := by
    intro x hx y hy e
    exact l.maps.1 hx hy (node_eq ((l.site x hx).1.trans (l.site y hy).1.symm)
      ((c x hx).trans (c y hy).symm) (Fin.ext e))
  refine cells_iff.mpr ⟨ha,l.valid,h,?_,?_⟩
  · rw [← card_range d]
    refine card_le_card_of_injOn _ ?_ inj
    intro x hx
    obtain ⟨r,_,k⟩ := l.site x hx
    rw [r,c x hx] at k
    exact mem_range.mpr (k.trans_le hd)
  · rw [← card_range 3]
    exact card_le_card_of_injOn _ (fun x _ => mem_range.mpr (f x).pos.isLt) inj

end

section

variable {U : Labels} {E : Edges} {i j x y : ℕ} {T : Rows} {f : ℕ → Node}

lemma Located.cross (l : Located T U E f i) (hx : (f x).col = j)
    (hy : j < (f y).col) (e : s(x,y) ∈ E) :
    f x = root i j ∧ f y = root i (j+1) := by
  obtain ⟨u,v,_⟩ := l.valid e
  rcases (l.maps.2 e).2.2.2 with ⟨h,_⟩|⟨p,q,r⟩
  · omega
  exact ⟨node_eq (l.site x u).1 hx p,node_eq (l.site y v).1
    (show (f y).col = j+1 by omega) q⟩

lemma Located.extract (l : Located T U E f i) (h : Joined U E)
    {w : ℕ → ℕ} (hw : ∀ k, (T i).cap k ≤ w k)
    (atj : ∃ x ∈ U, (f x).col = j) (lo : ∀ x ∈ U, j ≤ (f x).col) :
    ∃ m ≤ U.card, 0 < m ∧ ∃ a z, (a,z,E) ∈ chains (seg w j m) U ∧
      ∀ x ∈ U, f x = root i j → x = a := by
  induction U using Finset.strongInductionOn generalizing E j with
  | _ U ih =>
    obtain ⟨x,hx,hj⟩ := atj
    let V := U.filter (fun x => (f x).col = j)
    have s : V ⊆ U := filter_subset _ _
    have c : ∀ t ∈ V, (f t).col = j := fun t ht => (mem_filter.mp ht).2
    have hv : V.Nonempty := ⟨x,mem_filter.mpr ⟨hx,hj⟩⟩
    by_cases hw' : (U \ V).Nonempty
    · have hc (y) (hy : y ∈ U \ V) : j < (f y).col := by
        obtain ⟨u,v⟩ := mem_sdiff.mp hy
        exact lt_of_le_of_ne (lo y u) (fun e => v (mem_filter.mpr ⟨u,e.symm⟩))
      obtain ⟨a,ha,b,hb,e⟩ := cross_exists l.valid h s hv hw'
      have link := l.cross (c a ha) (hc b hb) e
      have one : ∀ y ∈ V, ∀ z ∈ U \ V, s(y,z) ∈ E → y = a ∧ z = b := by
        intro y hy z hz yz
        have t := l.cross (c y hy) (hc z hz) yz
        exact ⟨l.maps.1 (s hy) (s ha) (t.1.trans link.1.symm),
          l.maps.1 (mem_sdiff.mp hz).1 (mem_sdiff.mp hb).1 (t.2.trans link.2.symm)⟩
      obtain ⟨cv,cw,eq⟩ := cross_split l.valid h s ha hb e one
      have ss : U \ V ⊂ U := ssubset_iff_of_subset sdiff_subset |>.mpr
        ⟨a,s ha,fun z => (mem_sdiff.mp z).2 ha⟩
      obtain ⟨m,hm,mp,b',z,t,head⟩ := ih _ ss (j := j+1)
        (l.part sdiff_subset) cw ⟨b,hb,congrArg Node.col link.2⟩ hc
      have be := head b hb link.2
      subst b'
      have lt := card_lt_card ss
      refine ⟨m+1,by omega,by omega,a,z,?_,fun y hy e' =>
        l.maps.1 hy (s ha) (e'.trans link.1.symm)⟩
      rw [seg_cons,eq]
      exact chain_cons (seg_ne _ _ mp) s ((l.part s).cell cv ha c (hw _)) t
    · have all : ∀ y ∈ U, (f y).col = j := by
        intro y hy
        apply c y
        by_contra hn
        exact hw' ⟨y,mem_sdiff.mpr ⟨hy,hn⟩⟩
      have choose : ∃ a ∈ U, ∀ y ∈ U, f y = root i j → y = a := by
        by_cases existsA : ∃ a ∈ U, f a = root i j
        · obtain ⟨a,ha,pa⟩ := existsA
          exact ⟨a,ha,fun y hy p => l.maps.1 hy ha (p.trans pa.symm)⟩
        exact ⟨x,hx,fun y hy p => (existsA ⟨y,hy,p⟩).elim⟩
      obtain ⟨a,ha,p⟩ := choose
      refine ⟨1,card_pos.mpr ⟨x,hx⟩,zero_lt_one,a,a,?_,p⟩
      rw [seg_cons,seg_zero]
      exact chains_one.mpr ⟨l.cell h ha all (hw _),rfl⟩

lemma Located.read (l : Located T U E f i) (h : Joined U E) (hu : U.Nonempty)
    {w : ℕ → ℕ} (hw : ∀ k, (T i).cap k ≤ w k) :
    ∃ j m, m ≤ U.card ∧ ∃ a z, (a,z,E) ∈ chains (seg w j m) U := by
  obtain ⟨x,hx,mn⟩ := exists_min_image U (fun y => (f y).col) hu
  obtain ⟨m,hm,_,a,z,e,_⟩ := l.extract h hw ⟨x,hx,rfl⟩ mn
  exact ⟨_,m,hm,a,z,e⟩

end

section

/- A straight-line plane drawing. Inside each half-open 2 by 2 square
we can read off the vertex or open edge from the two offsets. -/

abbrev Plane := ℝ × ℝ

def point (i j : ℕ) (x y : ℝ) : Plane := (2*j+x,2*i+y)

def tip (i j : ℕ) : Node := ⟨i,j,1⟩
def ear (i j : ℕ) : Node := ⟨i,j,2⟩

def place (a : Node) : Plane :=
  point a.row a.col (if a.pos = 2 then 1 else 0) (if a.pos = 0 then 0 else 1)

def line (a b : Node) (t : ℝ) : Plane :=
  ((1-t)*(place a).1 + t*(place b).1, (1-t)*(place a).2 + t*(place b).2)

def code (i j : ℕ) (x y : ℝ) : Sym2 Node :=
  if y = 0 then
    if x = 0 then s(root i j,root i j) else s(root i j,root i (j+1))
  else if y = 1 then
    if x = 0 then s(tip i j,tip i j)
    else if x = 1 then s(ear i j,ear i j)
    else s(tip i j,ear i j)
  else if x = 0 then s(root i j,tip i j)
  else s(root i j,ear i j)

def Reads (p : Plane) (s : Sym2 Node) : Prop :=
  ∃ i j x y, (0:ℝ) ≤ x ∧ x < 2 ∧ (0:ℝ) ≤ y ∧ y < 2 ∧
    p = point i j x y ∧ s = code i j x y

lemma cell_unique {m n : ℕ} {x y : ℝ} (a : 0 ≤ x) (b : x < 2)
    (c : 0 ≤ y) (d : y < 2) (e : 2*(m:ℝ)+x = 2*n+y) : m = n := by
  rcases lt_trichotomy m n with h|h|h
  · have : (m:ℝ)+1 ≤ n := by exact_mod_cast h
    linarith
  · exact h
  · have : (n:ℝ)+1 ≤ m := by exact_mod_cast h
    linarith

lemma Reads.det {p : Plane} {s t : Sym2 Node} (h : Reads p s) (k : Reads p t) : s = t := by
  obtain ⟨i,j,x,y,a,b,c,d,rfl,rfl⟩ := h
  obtain ⟨l,m,u,v,g,h,o,z,e,rfl⟩ := k
  obtain ⟨hx,hy⟩ := Prod.mk.inj e
  obtain rfl := cell_unique a b g h (m := j) (n := m) hx
  obtain rfl := cell_unique c d o z (m := i) (n := l) hy
  rw [add_left_cancel hx,add_left_cancel hy]

lemma read_place (a : Node) : Reads (place a) s(a,a) := by
  rcases a with ⟨i,j,p⟩
  fin_cases p
  · exact ⟨i,j,0,0,le_rfl,by norm_num,le_rfl,by norm_num,rfl,by simp [code,root]⟩
  · exact ⟨i,j,0,1,le_rfl,by norm_num,by norm_num,by norm_num,rfl,by simp [code,tip]⟩
  · exact ⟨i,j,1,1,by norm_num,by norm_num,by norm_num,by norm_num,rfl,by simp [code,ear]⟩

lemma place_inj : Function.Injective place := by
  intro a b e
  have l := read_place a
  rw [e] at l
  exact (Sym2.eq_iff.mp (l.det (read_place b))).elim And.left And.left

lemma line_flip (a b : Node) (t : ℝ) : line b a t = line a b (1-t) := by
  unfold line
  apply Prod.ext <;> dsimp <;> ring

lemma read_up (i j : ℕ) {t : ℝ} (h : t ∈ Set.Ioo (0:ℝ) 1) :
    Reads (line (root i j) (tip i j) t) s(root i j,tip i j) := by
  obtain ⟨a,b⟩ := h
  refine ⟨i,j,0,t,le_rfl,by norm_num,a.le,by linarith,?_,?_⟩
  · norm_num [line,place,point,Fin.ext_iff,root,tip]
    constructor <;> ring
  · simp [code,a.ne',b.ne]

lemma read_slant (i j : ℕ) {t : ℝ} (h : t ∈ Set.Ioo (0:ℝ) 1) :
    Reads (line (root i j) (ear i j) t) s(root i j,ear i j) := by
  obtain ⟨a,b⟩ := h
  refine ⟨i,j,t,t,a.le,by linarith,a.le,by linarith,?_,?_⟩
  · norm_num [line,place,point,Fin.ext_iff,root,ear]
    constructor <;> ring
  · simp [code,a.ne',b.ne]

lemma read_top (i j : ℕ) {t : ℝ} (h : t ∈ Set.Ioo (0:ℝ) 1) :
    Reads (line (tip i j) (ear i j) t) s(tip i j,ear i j) := by
  obtain ⟨a,b⟩ := h
  refine ⟨i,j,t,1,a.le,by linarith,by norm_num,by norm_num,?_,?_⟩
  · norm_num [line,place,point,Fin.ext_iff,tip,ear]
    constructor <;> ring
  · simp [code,a.ne',b.ne]

lemma read_link (i j : ℕ) {t : ℝ} (h : t ∈ Set.Ioo (0:ℝ) 1) :
    Reads (line (root i j) (root i (j+1)) t) s(root i j,root i (j+1)) := by
  obtain ⟨a,b⟩ := h
  refine ⟨i,j,2*t,0,by positivity,by linarith,le_rfl,by norm_num,?_,?_⟩
  · norm_num [line,place,point,Fin.ext_iff,root]
    constructor <;> ring
  · simp [code,a.ne']

end

section

lemma read_back {a b : Node} {t : ℝ}
    (u : Reads (line a b (1-t)) s(a,b)) : Reads (line b a t) s(b,a) := by
  rw [line_flip, Sym2.eq_swap]
  exact u

lemma read_edge {a b : Node} {T : Rows} (e : (host T).Adj a b) {t : ℝ}
    (h : t ∈ Set.Ioo (0:ℝ) 1) : Reads (line a b t) s(a,b) := by
  have k : 1-t ∈ Set.Ioo (0:ℝ) 1 := ⟨sub_pos.mpr h.2,sub_lt_self _ h.1⟩
  rcases a with ⟨i,j,p⟩
  rcases b with ⟨l,m,q⟩
  obtain ⟨_,_,r,ne⟩ := e
  change i = l at r
  subst l
  change j = m ∧ p ≠ q ∨ p = 0 ∧ q = 0 ∧ (j+1 = m ∨ m+1 = j) at ne
  rcases ne with ⟨rfl,pq⟩|⟨rfl,rfl,rfl|rfl⟩
  · have cases : (p = 0 ∧ q = 1) ∨ (p = 0 ∧ q = 2) ∨ (p = 1 ∧ q = 2) ∨
        (p = 1 ∧ q = 0) ∨ (p = 2 ∧ q = 0) ∨ (p = 2 ∧ q = 1) := by omega
    rcases cases with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · exact read_up i j h
    · exact read_slant i j h
    · exact read_top i j h
    · exact read_back (read_up i j k)
    · exact read_back (read_slant i j k)
    · exact read_back (read_top i j k)
  · exact read_link i j h
  · exact read_back (read_link i m k)

lemma line_inj {a b : Node} (d : a ≠ b) : Function.Injective (line a b) := by
  intro x y e
  unfold line at e
  obtain ⟨u,v⟩ := Prod.mk.inj e
  by_contra ne
  apply d
  apply place_inj
  apply Prod.ext
  · apply sub_eq_zero.mp
    apply (mul_eq_zero.mp (show (x-y)*((place a).1-(place b).1) = 0 by
      linarith)).resolve_left (sub_ne_zero.mpr ne)
  · apply sub_eq_zero.mp
    apply (mul_eq_zero.mp (show (x-y)*((place a).2-(place b).2) = 0 by
      linarith)).resolve_left (sub_ne_zero.mpr ne)

lemma host_planar (T : Rows) : HasPlanarDrawing (host T) := by
  refine ⟨⟨place,place_inj⟩,line,?_,?_⟩
  · intro a b e
    refine ⟨Continuous.continuousOn ?_,(line_inj e.ne).injOn,?_,?_,fun t _ =>
      line_flip _ _ _,?_⟩
    · unfold line
      fun_prop
    · simp [line]
    · simp [line]
    · intro t ht v eq
      have h := read_edge e ht
      change line a b t = place v at eq
      rw [eq] at h
      have z := Sym2.eq_iff.mp (h.det (read_place v))
      exact e.ne (z.elim (fun q => q.1.trans q.2.symm) (fun q => q.1.trans q.2.symm))
  · intro a b c d e g u v
    apply Set.disjoint_left.mpr
    rintro p ⟨t,ht,rfl⟩ ⟨w,hw,eq⟩
    have k := read_edge g hw
    rw [eq] at k
    rcases Sym2.eq_iff.mp ((read_edge e ht).det k) with h|h
    · exact u.elim (fun n => n h.1) (fun n => n h.2)
    · exact v.elim (fun n => n h.1) (fun n => n h.2)

end

section

/- A periodic mask indicates which columns can carry a decoration.
The false type has a pendant edge, and true has a pendant triangle. -/

structure Mask where
  mark : ℕ → Prop
  per : ℕ
  pos : 0 < per
  rep : ∀ j, mark (j+per) ↔ mark j

abbrev Pair := Bool → Mask

def Mask.cap (A : Mask) (b : Bool) (j : ℕ) : ℕ :=
  if A.mark j then (if b then 3 else 2) else 1

def Mask.sub (A B : Mask) : Prop := ∀ j, A.mark j → B.mark j

lemma Mask.mono {A B : Mask} (h : A.sub B) (b : Bool) (j : ℕ) : A.cap b j ≤ B.cap b j := by
  unfold Mask.cap
  have := h j
  split_ifs <;> first | omega | contradiction | tauto

lemma Mask.repeats (A : Mask) (j n : ℕ) : A.mark (j + A.per*n) ↔ A.mark j := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.mul_succ, ← Nat.add_assoc,A.rep,ih]

lemma Mask.phase (A : Mask) (b : Bool) (j m : ℕ) :
    seg (A.cap b) j m = seg (A.cap b) (j%A.per) m := by
  apply seg_congr
  intro k
  have h : j+k = j%A.per+k+A.per*(j/A.per) := by
    rw [Nat.add_right_comm,Nat.mod_add_div]
  unfold Mask.cap
  rw [h,A.repeats]

def Mask.count (A : Mask) (j m : ℕ) : ℝ :=
  ∑ k ∈ range m, if A.mark (j+k) then (1:ℝ) else 0

def Mask.rate (A : Mask) : ℝ := A.count 0 A.per / A.per

lemma Mask.rate_mem (A : Mask) : A.rate ∈ Set.Icc (0:ℝ) 1 := by
  have hp := A.pos
  unfold rate count
  constructor
  · exact div_nonneg (sum_nonneg (fun _ _ => by split <;> norm_num)) (Nat.cast_nonneg _)
  · rw [div_le_iff₀ (by positivity : 0 < (A.per:ℝ)),one_mul]
    apply le_trans (sum_le_card_nsmul _ _ (1:ℝ) (by intros;split <;> norm_num))
    simp

lemma Mask.count_turn (A : Mask) (j : ℕ) : A.count j A.per = A.count 0 A.per := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have h := sum_range_succ' (fun k => if A.mark (j+k) then (1:ℝ) else 0) A.per
    rw [sum_range_succ] at h
    simp only [A.rep, Nat.add_zero, ← Nat.add_assoc, Nat.add_right_comm j _ 1] at h
    exact (add_right_cancel h.symm).trans ih

lemma Mask.count_block (A : Mask) (n : ℕ) :
    A.count 0 (A.per*n) = (n:ℝ) * A.count 0 A.per := by
  induction n with
  | zero => simp [count]
  | succ n ih =>
    have t : A.count 0 (A.per*(n+1)) =
        A.count 0 (A.per*n) + A.count (A.per*n) A.per := by
      simp only [count,Nat.mul_succ,sum_range_add,zero_add]
    rw [t,A.count_turn,ih,Nat.cast_succ,add_mul,one_mul]

def boost (b : Bool) (u q : ℝ) : ℝ :=
  if b then 1+u+(3+q)*u^2/2 else 1+u

lemma boost_gt {u q : ℝ} (hu : 0 < u) (hq : 0 < q) (b : Bool) : 1 < boost b u q := by
  cases b <;> simp [boost,hu]
  linarith [show (0:ℝ) < (3+q)*u^2/2 by positivity]

lemma boost_pos {u q : ℝ} (hu : 0 < u) (hq : 0 < q) (b : Bool) : 0 < boost b u q :=
  zero_lt_one.trans (boost_gt hu hq b)

def cost (b : Bool) (θ u q : ℝ) : ℝ := Real.log u + θ * Real.log (boost b u q)

def Mask.score (A : Mask) (b : Bool) (r q : ℝ) : ℝ := cost b A.rate (r*q) q

lemma Mask.site_eq (A : Mask) (b : Bool) (r q : ℝ) (j : ℕ) :
    site r q (A.cap b j) = (r*q) * if A.mark j then boost b (r*q) q else 1 := by
  by_cases h : A.mark j <;> cases b <;> simp [cap,h,site1,site2,site3,boost]

lemma Mask.value_pos (A : Mask) (b : Bool) {r q : ℝ} (hr : 0 < r) (hq : 0 < q)
    (j m : ℕ) : 0 < value (seg (A.cap b) j m) r q := by
  induction m generalizing j with
  | zero => simp [value]
  | succ m ih =>
    rw [seg_cons]
    change 0 < site r q (A.cap b j) * value (seg (A.cap b) (j+1) m) r q
    rw [A.site_eq]
    apply mul_pos _ (ih _)
    have h := boost_pos (mul_pos hr hq) hq b
    split <;> positivity

end

section

variable {r q : ℝ}

lemma Mask.count_cons (A : Mask) (j m : ℕ) :
    A.count j (m+1) = (if A.mark j then (1:ℝ) else 0) + A.count (j+1) m := by
  unfold count
  rw [sum_range_succ',add_comm]
  simp only [add_zero, ← Nat.add_assoc, Nat.add_right_comm j _ 1]

lemma Mask.log_value (A : Mask) (b : Bool) (hr : 0 < r) (hq : 0 < q)
    (j m : ℕ) :
    Real.log (value (seg (A.cap b) j m) r q) =
      m * Real.log (r*q) + A.count j m * Real.log (boost b (r*q) q) := by
  induction m generalizing j with
  | zero => simp [value,count]
  | succ m ih =>
    rw [seg_cons]
    change Real.log (site r q (A.cap b j) * value (seg (A.cap b) (j+1) m) r q) = _
    rw [A.site_eq]
    have h := boost_pos (mul_pos hr hq) hq b
    have p := A.value_pos b hr hq (j+1) m
    rw [Real.log_mul (by split <;> positivity) p.ne', ih,A.count_cons,Nat.cast_succ]
    split
    · rw [Real.log_mul (mul_pos hr hq).ne' h.ne']
      ring
    · rw [mul_one]
      ring

lemma Mask.log_turn (A : Mask) (b : Bool) (hr : 0 < r) (hq : 0 < q) (j : ℕ) :
    Real.log (value (seg (A.cap b) j A.per) r q) = A.per * A.score b r q := by
  rw [A.log_value b hr hq,A.count_turn,score,cost,rate]
  have hp : (A.per:ℝ) ≠ 0 := Nat.cast_ne_zero.mpr A.pos.ne'
  field_simp

lemma Mask.step (A : Mask) (b : Bool) (r q : ℝ) (j m : ℕ) :
    value (seg (A.cap b) j (A.per+m)) r q =
    value (seg (A.cap b) j A.per) r q * value (seg (A.cap b) j m) r q := by
  have same : seg (A.cap b) (j+A.per) m = seg (A.cap b) j m := by
    apply seg_congr
    intro k
    simp only [cap,Nat.add_right_comm j A.per k,A.rep]
  rw [seg_append,same]
  simp [value]

lemma Mask.multiple (A : Mask) (b : Bool) (r q : ℝ) (j k : ℕ) :
    value (seg (A.cap b) j (A.per*k)) r q = value (seg (A.cap b) j A.per) r q ^ k := by
  induction k with
  | zero => simp [value]
  | succ k ih =>
    rw [Nat.mul_succ,Nat.add_comm,A.step,ih,pow_succ']

/- Uniform boundedness of the first moment of a periodic product follows
by translating a finite sum through one period. -/

lemma shift_bound {f : ℕ → ℝ} {p : ℕ} {c : ℝ} (hf : ∀ n, 0 ≤ f n)
    (hc : 0 ≤ c) (hc' : c < 1) (step : ∀ n, f (p+n) = c * f n) :
    ∃ K : ℝ, ∀ n, (∑ m ∈ range n, 3*(m:ℝ)*f m) ≤ K := by
  let S (n : ℕ) := ∑ m ∈ range n, f m
  let W (n : ℕ) := ∑ m ∈ range n, 3*(m:ℝ)*f m
  have den : 0 < 1-c := sub_pos.mpr hc'
  have bound (n : ℕ) : S n ≤ S p / (1-c) := by
    have h : S n ≤ S (p+n) :=
      sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) (fun _ _ _ => hf _)
    have eq : S (p+n) = S p + c*S n := by
      unfold S
      rw [sum_range_add,mul_sum]
      simp only [step]
    rw [le_div_iff₀ den]
    linarith
  refine ⟨(W p + 3*(p:ℝ)*c*(S p / (1-c))) / (1-c),?_⟩
  intro n
  have h : W n ≤ W (p+n) :=
    sum_le_sum_of_subset_of_nonneg (range_mono (by omega))
      (fun i _ _ => mul_nonneg (by positivity) (hf i))
  have eq : W (p+n) = W p + (3*(p:ℝ)*c*S n + c*W n) := by
    unfold W S
    rw [sum_range_add,mul_sum,mul_sum,← sum_add_distrib]
    apply congrArg (_+·)
    apply sum_congr rfl
    intro i _
    rw [step,Nat.cast_add]
    ring
  have k := mul_le_mul_of_nonneg_left (bound n) (by positivity : 0 ≤ 3*(p:ℝ)*c)
  change W n ≤ _
  rw [le_div_iff₀ den]
  linarith

lemma Mask.bounded (A : Mask) (b : Bool) (hr : 0 < r) (hq : 0 < q)
    (hs : A.score b r q < 0) (j : ℕ) :
    ∃ K : ℝ, ∀ n, (∑ m ∈ range n, 3*(m:ℝ)*value (seg (A.cap b) j m) r q) ≤ K := by
  have hp := A.value_pos b hr hq j A.per
  have lt : value (seg (A.cap b) j A.per) r q < 1 := by
    apply (Real.log_lt_log_iff hp zero_lt_one).mp
    rw [A.log_turn b hr hq,Real.log_one]
    exact mul_neg_of_pos_of_neg (by exact_mod_cast A.pos) hs
  exact shift_bound (f := fun m => value (seg (A.cap b) j m) r q)
    (fun m => (A.value_pos b hr hq j m).le) hp.le lt (A.step b r q j)

end

section

/- Large components can only occur in rows long enough to be subject to
the specified two periodic bounds. We sum over their finitely many phases. -/

abbrev Phase := Σ _ : Bool, ℕ

def phases (P : Pair) : Finset Phase := univ.sigma (fun b => range (P b).per)

def pattern (P : Pair) (p : Phase) (m : ℕ) := seg ((P p.1).cap p.1) p.2 m

def Below (P : Pair) (H : ℕ) (T : Rows) : Prop :=
  ∀ i, H < (T i).len → ∃ b, ∀ k, (T i).cap k ≤ (P b).cap b k

def small (H : ℕ) (r q : ℝ) (k : ℕ) : ℝ :=
  if k ≤ 3*H+1 then crude r q k else 0

def large (P : Pair) (r q : ℝ) (k : ℕ) : ℝ :=
  (∑ p ∈ phases P, ∑ m ∈ range (k+1), val q (pattern P p m) k * r^k) / q

variable {P : Pair} {H : ℕ} {T : Rows} {r q : ℝ}

lemma small_nn (H : ℕ) (hr : 0 < r) (hq : 0 < q) (k : ℕ) : 0 ≤ small H r q k := by
  unfold small
  split
  · exact crude_nn hr hq _
  · exact le_rfl

lemma large_nn (P : Pair) (hr : 0 < r) (hq : 0 < q) (k : ℕ) : 0 ≤ large P r q k := by
  exact div_nonneg (sum_nonneg (fun _ _ => sum_nonneg (fun _ _ =>
    mul_nonneg (val_nonneg hq _ _) (pow_nonneg hr.le _)))) hq.le

lemma encode (t : Below P H T) {U : Labels} (hn : 3*H+1 < U.card)
    {E : Edges} (e : E ∈ conns (host T) U) :
    ∃ p ∈ phases P, ∃ m ∈ range (U.card+1), ∃ a z, (a,z,E) ∈ chains (pattern P p m) U := by
  obtain ⟨h,k⟩ := conns_iff.mp e
  obtain ⟨i,f,l⟩ := locate h k (by omega)
  have bnd := l.bound
  obtain ⟨b,hb⟩ := t i (by omega)
  obtain ⟨j,m,hm,a,z,c⟩ := l.read k (card_pos.mp (by omega)) hb
  rw [(P b).phase] at c
  exact ⟨⟨b,j%(P b).per⟩,mem_sigma.mpr ⟨mem_univ _,mem_range.mpr
    (Nat.mod_lt _ (P b).pos)⟩,m,mem_range.mpr (by omega),a,z,c⟩

lemma large_bound (t : Below P H T) (hr : 0 < r) (hq : 0 < q) {U : Labels}
    (hn : 3*H+1 < U.card) :
    mass r q (conns (host T) U) U.card ≤ fac U.card * large P r q U.card := by
  let S : Finset (Σ _ : Phase, Σ _ : ℕ, Chain) :=
    (phases P).sigma (fun p => (range (U.card+1)).sigma
      (fun m => chains (pattern P p m) U))
  have h : (∑ E ∈ conns (host T) U, q^(E.card+1)) ≤
      ∑ v ∈ S, q^(v.2.2.2.2.card+1) := by
    refine cover_sum _ _ (fun v => v.2.2.2.2) (fun _ _ => by positivity) ?_
    intro E e
    obtain ⟨p,hp,m,hm,a,z,c⟩ := encode t hn e
    exact ⟨⟨p,m,a,z,E⟩,mem_sigma.mpr ⟨hp,mem_sigma.mpr ⟨hm,c⟩⟩,rfl,le_rfl⟩
  simp only [S,sum_sigma,chain_weight] at h
  simp only [pow_succ, ← sum_mul,← mul_sum] at h
  rw [mass,large,← mul_div_assoc,le_div_iff₀ hq,mul_right_comm _ _ q]
  simp only [← sum_mul, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right h (pow_nonneg hr.le _)

lemma comp_bound (t : Below P H T) (hr : 0 < r) (hq : 0 < q) :
    ComponentBound (host T) r q (fun k => small H r q k + large P r q k) := by
  intro U
  have fp := fac_pos U.card
  by_cases hn : U.card ≤ 3*H+1
  · refine le_trans (crude_bound (U := U) hr hq
      ((filter_subset _ _).trans (filter_subset _ _))) (mul_le_mul_of_nonneg_left ?_ fp.le)
    simp only [small,if_pos hn]
    exact le_add_of_nonneg_right (large_nn P hr hq _)
  exact le_trans (large_bound t hr hq (lt_of_not_ge hn))
    (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (small_nn H hr hq _)) fp.le)

end

section

variable {P : Pair} {r q : ℝ}

lemma bound_small (H : ℕ) (hr : 0 < r) (hq : 0 < q) :
    ∃ K : ℝ, ∀ n : ℕ, (∑ k ∈ range (n+1), (k:ℝ)*small H r q k) ≤ K := by
  refine ⟨∑ k ∈ range (3*H+2), (k:ℝ)*small H r q k,?_⟩
  intro n
  rcases le_total (n+1) (3*H+2) with e|e
  · exact sum_le_sum_of_subset_of_nonneg (range_mono e)
      (fun _ _ _ => mul_nonneg (Nat.cast_nonneg _) (small_nn H hr hq _))
  apply le_of_eq
  symm
  refine sum_subset (range_mono e) ?_
  intro k _ hk
  simp only [mem_range] at hk
  simp [small,show ¬ k ≤ 3*H+1 by omega]

lemma bound_one (P : Pair) (hr : 0 < r) (hq : 0 < q)
    (hs : ∀ b, (P b).score b r q < 0) (p : Phase) :
    ∃ K : ℝ, ∀ n : ℕ, (∑ k ∈ range (n+1), (k:ℝ) *
      ∑ m ∈ range (k+1), val q (pattern P p m) k * r^k) ≤ K := by
  obtain ⟨K,hK⟩ := (P p.1).bounded p.1 hr hq (hs _) p.2
  refine ⟨K,?_⟩
  intro n
  calc
    _ ≤ ∑ k ∈ range (n+1), (k:ℝ) *
        ∑ m ∈ range (n+1), val q (pattern P p m) k * r^k := by
      apply sum_le_sum
      intro k hk
      refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
      have := mem_range.mp hk
      exact sum_le_sum_of_subset_of_nonneg (range_mono (by omega))
        (fun _ _ _ => mul_nonneg (val_nonneg hq _ _) (pow_nonneg hr.le _))
    _ ≤ K := by
      simp only [mul_sum]
      rw [sum_comm]
      apply le_trans _ (hK (n+1))
      apply sum_le_sum
      intro m _
      simpa only [pattern,seg_len] using weighted_val_upper hr hq (pattern P p m) n

lemma bound_large (hr : 0 < r) (hq : 0 < q) (hs : ∀ b, (P b).score b r q < 0) :
    ∃ K : ℝ, ∀ n : ℕ, (∑ k ∈ range (n+1), (k:ℝ)*large P r q k) ≤ K := by
  choose K hK using bound_one P hr hq hs
  refine ⟨(∑ p ∈ phases P, K p)/q,?_⟩
  intro n
  have move (s : Finset ℕ) (f : ℕ → ℝ) : (∑ i ∈ s, f i / q) = (∑ i ∈ s, f i)/q := by
    simp only [div_eq_mul_inv,sum_mul]
  simp only [large, ← mul_div_assoc,move]
  apply div_le_div_of_nonneg_right _ hq.le
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_le_sum
  intro p _
  simpa only [mul_sum] using hK p n

lemma full_bound (H : ℕ) (hr : 0 < r) (hq : 0 < q)
    (hs : ∀ b, (P b).score b r q < 0) :
    ∃ C : ℝ, 0 < C ∧ ∀ T, Below P H T →
      ∀ U : Labels, mass r q (graphs (host T) U) U.card ≤ fac U.card * C := by
  obtain ⟨K,hK⟩ := bound_small H hr hq
  obtain ⟨J,hJ⟩ := bound_large hr hq hs
  have h : ∀ n : ℕ, (∑ k ∈ range (n+1), (k:ℝ) *
      (small H r q k + large P r q k)) ≤ K+J := by
    intro n
    simp only [mul_add,sum_add_distrib]
    exact add_le_add (hK n) (hJ n)
  obtain ⟨C,cp,hC⟩ := uniform_bound hr hq (b := fun k => small H r q k + large P r q k)
    (fun k => add_nonneg (small_nn H hr hq k) (large_nn P hr hq k)) h
  exact ⟨C,cp,fun T t => hC _ (comp_bound t hr hq)⟩

end

section

/- Thinning by keeping the marks in k of every n copies of a period.
This realizes any rational fraction without a loss at either endpoint. -/

def Mask.thin (A : Mask) (k n : ℕ) (hn : 0 < n) : Mask where
  mark j := A.mark j ∧ j % (A.per*n) < A.per*k
  per := A.per*n
  pos := Nat.mul_pos A.pos hn
  rep := by
    intro j
    rw [A.repeats,Nat.add_mod_right]

lemma Mask.thin_sub (A : Mask) (k n : ℕ) (hn : 0 < n) : (A.thin k n hn).sub A :=
  fun _ h => h.1

lemma Mask.thin_rate (A : Mask) (k n : ℕ) (hn : 0 < n) (hk : k ≤ n) :
    (A.thin k n hn).rate = (k:ℝ) / n * A.rate := by
  have hc : (A.thin k n hn).count 0 (A.per*n) = A.count 0 (A.per*k) := by
    simp only [count,thin,zero_add]
    have h : A.per*k ≤ A.per*n := Nat.mul_le_mul_left _ hk
    symm
    calc
      _ = ∑ i ∈ range (A.per*k), if A.mark i ∧ i % (A.per*n) < A.per*k then
          (1:ℝ) else 0 := by
        apply sum_congr rfl
        intro i hi
        have u := mem_range.mp hi
        rw [Nat.mod_eq_of_lt (u.trans_le h)]
        simp [u]
      _ = _ := by
        refine sum_subset (range_mono h) ?_
        intro i hi o
        rw [Nat.mod_eq_of_lt (mem_range.mp hi)]
        simp [show ¬i < A.per*k from mt mem_range.mpr o]
  change (A.thin k n hn).count 0 (A.per*n) / ((A.per*n : ℕ) : ℝ) = _
  rw [hc,A.count_block,rate,Nat.cast_mul]
  have := A.pos
  field_simp

lemma fraction {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) (hb : b ≤ 1) :
    ∃ k n : ℕ, 0 < n ∧ k ≤ n ∧ a < (k:ℝ)/n ∧ (k:ℝ)/n < b := by
  obtain ⟨l,hl⟩ := exists_nat_one_div_lt (sub_pos.mpr hab)
  let n := l+1
  have hn : (0:ℝ) < n := by unfold n;positivity
  have g : (1:ℝ) < (b-a)*n := by
    rw [show (n:ℝ) = (l:ℝ)+1 by simp [n]]
    exact (div_lt_iff₀ (by positivity)).mp hl
  let k := ⌊a*n⌋₊+1
  have eq : (k:ℝ) = (⌊a*n⌋₊:ℝ)+1 := by simp [k]
  have h : (k:ℝ) < b*n := by
    rw [eq]
    linarith [Nat.floor_le (mul_nonneg ha hn.le)]
  have h' : (k:ℝ) ≤ n := h.le.trans (mul_le_of_le_one_left hn.le hb)
  refine ⟨k,n,Nat.succ_pos _,by exact_mod_cast h', (lt_div_iff₀ hn).mpr ?_,
    (div_lt_iff₀ hn).mpr h⟩
  rw [eq]
  exact Nat.lt_floor_add_one _

def R : ℝ := 3/4

lemma rp : 0 < R := by norm_num [R]

def Good (A : Mask) (b : Bool) := 0 < cost b A.rate R 1

def allOn : Mask where
  mark _ := True
  per := 1
  pos := Nat.one_pos
  rep _ := Iff.rfl

lemma starts (b : Bool) : Good allOn b := by
  have h : allOn.rate = 1 := by simp [Mask.rate,Mask.count,allOn]
  rw [Good,h,cost,one_mul,← Real.log_mul rp.ne' (boost_pos rp zero_lt_one b).ne']
  apply Real.log_pos
  cases b <;> norm_num [R,boost]

end

section

variable {A : Mask} {b : Bool} {x y θ : ℝ}

lemma good_rate (h : Good A b) : 1/10 < A.rate := by
  have e : Real.log R ≤ -(1/4) := by
    have t := Real.log_le_sub_one_of_pos rp
    norm_num [R] at *
    linarith
  have f : Real.log (boost b R 1) ≤ 2 := by
    have z : boost b R 1 ≤ 3 := by cases b <;> norm_num [boost,R]
    linarith [Real.log_le_sub_one_of_pos (boost_pos rp zero_lt_one b)]
  unfold Good cost at h
  linarith [mul_le_mul_of_nonneg_left f A.rate_mem.1]

lemma cost_cont {α : Type} [TopologicalSpace α] {u q : α → ℝ} {a : α}
    (b : Bool) (θ : ℝ) (hu : ContinuousAt u a) (hq : ContinuousAt q a)
    (up : 0 < u a) (qp : 0 < q a) :
    ContinuousAt (fun t => cost b θ (u t) (q t)) a := by
  have c : ContinuousAt (fun t => boost b (u t) (q t)) a := by
    cases b <;> simp only [boost, Bool.false_eq_true, if_false, if_true] <;> fun_prop
  exact (hu.log up.ne').add (continuousAt_const.mul (c.log (boost_pos up qp b).ne'))

lemma boost_inc (b : Bool) (hx : 0 < x) (hxy : x < y) :
    boost b x 1 < boost b y 1 := by
  cases b <;> norm_num [boost] <;> nlinarith

lemma cost_inc (b : Bool) (ht : 0 ≤ θ) (hx : 0 < x) (hxy : x < y) :
    cost b θ x 1 < cost b θ y 1 := by
  exact add_lt_add_of_lt_of_le (Real.log_lt_log hx hxy)
    (mul_le_mul_of_nonneg_left (Real.log_le_log (boost_pos hx zero_lt_one _)
      (boost_inc b hx hxy).le) ht)

lemma half_cost (A : Mask) (b : Bool) : cost b A.rate (1/2) 1 ≤ 0 := by
  have h : (0:ℝ) < 1/2 := by norm_num
  have l := Real.log_pos (boost_gt h zero_lt_one b)
  unfold cost
  apply le_trans (add_le_add (le_refl _) (mul_le_of_le_one_left l.le A.rate_mem.2))
  rw [← Real.log_mul h.ne' (boost_pos h zero_lt_one _).ne']
  apply Real.log_nonpos
  · exact mul_nonneg h.le (boost_pos h zero_lt_one b).le
  · cases b <;> norm_num [boost]

lemma critical (h : Good A b) :
    ∃ x : ℝ, 1/2 ≤ x ∧ x < R ∧ cost b A.rate x 1 = 0 := by
  have hc : ContinuousOn (fun x => cost b A.rate x 1) (Set.Icc (1/2) R) := by
    intro x hx
    exact (cost_cont b A.rate (u := id) (q := fun _ => 1)
      continuousAt_id continuousAt_const
      (show 0 < x from lt_of_lt_of_le (by norm_num) hx.1) zero_lt_one).continuousWithinAt
  obtain ⟨x,hx,hc⟩ := intermediate_value_Icc (show (1:ℝ)/2 ≤ R by norm_num [R]) hc
    (show (0:ℝ) ∈ Set.Icc (cost b A.rate (1/2) 1) (cost b A.rate R 1)
      from ⟨half_cost A b,le_of_lt h⟩)
  refine ⟨x,hx.1,lt_of_le_of_ne hx.2 ?_,hc⟩
  rintro rfl
  exact (ne_of_gt h) hc

lemma thin_other (h : Good A b) (hx : 0 < x) (hr : x < R) :
    ∃ B : Mask, B.sub A ∧ Good B b ∧ cost b B.rate x 1 < 0 := by
  let a := A.rate * Real.log (boost b R 1)
  let c := A.rate * Real.log (boost b x 1)
  have ap : 0 < A.rate := lt_trans (by norm_num) (good_rate h)
  have cp : 0 < c := mul_pos ap (Real.log_pos (boost_gt hx zero_lt_one b))
  have ca : c < a := mul_lt_mul_of_pos_left
    (Real.log_lt_log (boost_pos hx zero_lt_one b) (boost_inc b hx hr)) ap
  have p : 0 < a := cp.trans ca
  have negR := Real.log_neg rp (by norm_num [R])
  have pos : 0 < -Real.log R / a := div_pos (neg_pos.mpr negR) p
  have lt : -Real.log R / a < 1 := by
    change 0 < Real.log R + a at h
    rw [div_lt_iff₀ p]
    linarith
  have ub : -Real.log R / a < -Real.log x / c := by
    rw [lt_div_iff₀ cp]
    have hh := mul_lt_mul_of_pos_left ca pos
    rw [div_mul_cancel₀ _ p.ne'] at hh
    linarith [Real.log_lt_log hx hr]
  obtain ⟨k,n,hn,hk,l,u⟩ := fraction pos.le (lt_min lt ub) (min_le_left _ _)
  have d := (div_lt_iff₀ p).mp l
  have e := (lt_div_iff₀ cp).mp (lt_min_iff.mp u).2
  refine ⟨A.thin k n hn,A.thin_sub k n hn,?_⟩
  rw [Good,A.thin_rate _ _ hn hk,cost,cost,mul_assoc,mul_assoc]
  change 0 < Real.log R + (k:ℝ)/n * a ∧ Real.log x + (k:ℝ)/n * c < 0
  constructor <;> linarith

end

section

/- The two populations respond differently to weighting edges.
The derivative at a critical point of a triangle mask is uniformly
positive after subtracting the proposed density. -/

def eps (b : Bool) : ℝ := if b then 1/500 else 1/1000

def level (b : Bool) := 1 + eps b

def drift (x e t : ℝ) : ℝ := x * Real.exp (-e*t)

def changeCost (b : Bool) (θ x e t : ℝ) : ℝ :=
  cost b θ (drift x e t) (Real.exp t)

lemma score_change (A : Mask) (a b : Bool) (x t : ℝ) :
    A.score b (tilt x (level a) t) (Real.exp t) = changeCost b A.rate x (eps a) t := by
  have eq : tilt x (level a) t * Real.exp t = drift x (eps a) t := by
    rw [tilt,drift,mul_assoc,← Real.exp_add,level]
    ring_nf
  rw [Mask.score,eq,changeCost]

variable {x θ e : ℝ}

@[simp] lemma drift_zero (x e : ℝ) : drift x e 0 = x := by simp [drift]

@[simp] lemma change_zero (b : Bool) (θ x e : ℝ) :
    changeCost b θ x e 0 = cost b θ x 1 := by simp [changeCost]

lemma drift_pos (hx : 0 < x) (e t : ℝ) : 0 < drift x e t := by
  unfold drift
  positivity

lemma change_x (b : Bool) (θ e t : ℝ) (hx : 0 < x) :
    ContinuousAt (fun y => changeCost b θ y e t) x := by
  exact cost_cont b θ (u := fun y => drift y e t) (q := fun _ => Real.exp t)
    (by unfold drift;fun_prop) continuousAt_const (drift_pos hx e t) (Real.exp_pos _)

lemma change_t (b : Bool) (θ e : ℝ) (hx : 0 < x) :
    ContinuousAt (changeCost b θ x e) 0 := by
  exact cost_cont b θ (u := drift x e) (q := Real.exp)
    (by unfold drift;fun_prop) (by fun_prop) (drift_pos hx e _) (Real.exp_pos _)

def slopeB (θ x e : ℝ) : ℝ :=
  -e + θ * ((x^2/2 - e*x*(1+4*x)) / boost true x 1)

lemma slopeB_deriv (hx : 0 < x) (θ e : ℝ) :
    HasDerivAt (changeCost true θ x e) (slopeB θ x e) 0 := by
  have d : HasDerivAt (drift x e) (-e*x) 0 := by
    convert (((hasDerivAt_id' (0:ℝ)).const_mul (-e)).exp.const_mul x) using 1 <;>
      first | rfl | (norm_num;ring)
  have c : HasDerivAt (fun t => boost true (drift x e t) (Real.exp t))
      (x^2/2 - e*x*(1+4*x)) 0 := by
    convert (d.const_add 1).fun_add
      ((((Real.hasDerivAt_exp 0).const_add 3).fun_mul (d.fun_pow 2)).div_const 2) using 1 <;>
      first | rfl | (norm_num;ring)
  have g : boost true (drift x e 0) (Real.exp 0) ≠ 0 :=
    (boost_pos (drift_pos hx _ _) (Real.exp_pos _) _).ne'
  have h := (d.log (drift_pos hx _ _).ne').fun_add ((c.log g).const_mul θ)
  simp only [drift_zero, Real.exp_zero, mul_div_cancel_right₀ _ hx.ne'] at h
  exact h

lemma slopeB_pos (hθ : 1/10 < θ) (hx : 1/2 ≤ x) (hr : x < R) :
    0 < slopeB θ x (eps true) := by
  have xp : 0 < x := by linarith
  have bp := boost_pos xp zero_lt_one true
  have ub : boost true x 1 < 3 :=
    (boost_inc true xp hr).trans (by norm_num [boost,R])
  have bound : 1/10 < x^2/2 - eps true*x*(1+4*x) := by
    norm_num [eps,R] at *
    nlinarith [sq_nonneg (x-1/2)]
  have m : 1/100 < θ*(x^2/2 - eps true*x*(1+4*x)) :=
    lt_of_eq_of_lt (by norm_num : (1:ℝ)/100 = (1/10)*(1/10))
      ((mul_lt_mul_of_pos_left bound (by norm_num : (0:ℝ) < 1/10)).trans
        (mul_lt_mul_of_pos_right hθ (by linarith)))
  unfold slopeB
  rw [← mul_div_assoc,lt_neg_add_iff_add_lt,add_zero,lt_div_iff₀ bp]
  norm_num [eps] at *
  linarith

end

section

def direction (a : Bool) (t : ℝ) := if a then t < 0 else 0 < t

variable {P : Pair} {x : ℝ}

lemma gain (a : Bool) (h : Good (P a) a) (hx : 1/2 ≤ x) (hr : x < R)
    (zero : cost a (P a).rate x 1 = 0)
    (other : cost (!a) (P (!a)).rate x 1 < 0) :
    ∃ t : ℝ, direction a t ∧ ∀ b, changeCost b (P b).rate x (eps a) t < 0 := by
  have xp : 0 < x := by linarith
  have small' : ∀ᶠ t in 𝓝 (0:ℝ), changeCost (!a) (P (!a)).rate x (eps a) t < 0 :=
    (change_t _ _ _ xp).eventually_lt continuousAt_const (by simpa only [change_zero])
  cases a
  · obtain ⟨t,k,p⟩ := ((small'.filter_mono (nhdsWithin_le_nhds
      (s := Set.Ioi (0:ℝ)))).and eventually_mem_nhdsWithin).exists
    change 0 < t at p
    have z : drift x (eps false) t < x := by
      have e : -eps false*t < 0 := mul_neg_of_neg_of_pos (by norm_num [eps]) p
      exact mul_lt_of_lt_one_right xp (Real.exp_lt_one_iff.mpr e)
    refine ⟨t,p,?_⟩
    intro b
    cases b
    · have m := cost_inc false (P false).rate_mem.1 (drift_pos xp _ _) z
      rw [zero] at m
      exact m
    · exact k
  · have der := slopeB_deriv xp (P true).rate (eps true)
    have sp := slopeB_pos (good_rate h) hx hr
    have ne := (hasDerivAt_iff_tendsto_slope_left_right.mp der).1.eventually
      (eventually_gt_nhds sp)
    obtain ⟨t,sl,k,p⟩ := (ne.and ((small'.filter_mono nhdsWithin_le_nhds).and
      eventually_mem_nhdsWithin)).exists
    change t < 0 at p
    rw [slope_def_field,change_zero,zero,sub_zero,sub_zero] at sl
    refine ⟨t,p,?_⟩
    intro b
    cases b
    · exact k
    · exact ((div_pos_iff.mp sl).resolve_left (fun z => p.not_gt z.2)).1

def Ready (P : Pair) : Prop := ∀ b, Good (P b) b

def Smaller (P Q : Pair) : Prop := ∀ b, (P b).sub (Q b)

lemma tune (a : Bool) (h : Ready P) :
    ∃ Q : Pair, Ready Q ∧ Smaller Q P ∧ ∃ x t : ℝ, 0 < x ∧ direction a t ∧
      0 < (Q a).score a x 1 ∧
      ∀ b, (Q b).score b (tilt x (level a) t) (Real.exp t) < 0 := by
  obtain ⟨x,hx,hr,zero⟩ := critical (h a)
  have xp : 0 < x := by linarith
  obtain ⟨B,hB,gB,lB⟩ := thin_other (h (!a)) xp hr
  let Q : Pair := fun b => if b = a then P a else B
  have pa : Q a = P a := if_pos rfl
  have pb : Q (!a) = B := if_neg (by cases a <;> decide)
  have good : Ready Q := by
    intro b
    by_cases eq : b = a
    · rw [eq,pa]
      exact h _
    have ne : b = !a := by cases a <;> cases b <;> trivial
    rw [ne,pb]
    exact gB
  have sub : Smaller Q P := by
    intro b
    by_cases eq : b = a
    · rw [eq,pa]
      exact fun _ u => u
    have ne : b = !a := by cases a <;> cases b <;> trivial
    rw [ne,pb]
    exact hB
  have z : cost a (Q a).rate x 1 = 0 := pa.symm ▸ zero
  obtain ⟨t,dt,st⟩ := gain a (good a) hx hr z (by rw [pb];exact lB)
  have e (b : Bool) : ∀ᶠ y in 𝓝[>] x, changeCost b (Q b).rate y (eps a) t < 0 :=
    ((change_x b (Q b).rate (eps a) t xp).eventually_lt continuousAt_const (st b)).filter_mono
      nhdsWithin_le_nhds
  obtain ⟨y,e0,e1,hy⟩ := ((e false).and ((e true).and eventually_mem_nhdsWithin)).exists
  change x < y at hy
  refine ⟨Q,good,sub,y,t,xp.trans hy,dt,?_,?_⟩
  · rw [Mask.score,mul_one,← z]
    exact cost_inc a (Q a).rate_mem.1 xp hy
  · intro b
    rw [score_change]
    cases b
    · exact e0
    · exact e1

end

section

/- A single very long row forces a deviation independently of all
future choices, provided those rows respect the present bounds. -/

lemma huge_row {A : Mask} {a : Bool} {x C : ℝ} (hx : 0 < x) (hc : 0 < C)
    (h : 0 < A.score a x 1) (H : ℕ) :
    ∃ m : ℕ, H < m ∧ (3*(m:ℝ)+1)^3*C < value (seg (A.cap a) 0 m) x 1 := by
  let y := value (seg (A.cap a) 0 A.per) x 1
  have hp := A.pos
  have hy : 1 < y := by
    apply (Real.log_lt_log_iff zero_lt_one (A.value_pos a hx zero_lt_one 0 A.per)).mp
    rw [Real.log_one,A.log_turn a hx zero_lt_one]
    exact mul_pos (by positivity) h
  let D := ((3:ℝ)*A.per+1)^3*C
  have tend := (tendsto_pow_const_div_const_pow_of_one_lt 3 hy).mul_const D
  rw [zero_mul] at tend
  obtain ⟨k,hk,ek⟩ := ((eventually_gt_atTop H).and
    (tend.eventually (eventually_lt_nhds zero_lt_one))).exists
  change (k:ℝ)^3 / y^k * D < 1 at ek
  have kp : (1:ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
  have kl : k ≤ A.per*k := Nat.le_mul_of_pos_left _ hp
  refine ⟨A.per*k,hk.trans_le kl,?_⟩
  rw [A.multiple,Nat.cast_mul]
  have p : 0 < y := zero_lt_one.trans hy
  rw [div_mul_eq_mul_div,div_lt_iff₀ (by positivity),one_mul] at ek
  apply lt_of_le_of_lt _ ek
  calc
    _ ≤ (((3:ℝ)*A.per+1)*k)^3*C := by
      apply mul_le_mul_of_nonneg_right _ hc.le
      apply pow_le_pow_left₀ (by positivity)
      linarith
    _ = _ := by unfold D;ring

def Signal (a : Bool) (T : Rows) (m : ℕ) : Prop :=
  ∃ n ≥ m, ∀ D, Admissible (host T) n D →
    if a then level a < mean n D else mean n D < level a

structure State where
  masks : Pair
  good : Ready masks
  len : ℕ

def Step (a : Bool) (S Z : State) : Prop :=
  S.len < Z.len ∧ Smaller Z.masks S.masks ∧
  ∀ T, Below Z.masks S.len T →
    Contains (host T) (seg ((Z.masks a).cap a) 0 Z.len) → Signal a T Z.len

lemma advance (a : Bool) (S : State) : ∃ Z, Step a S Z := by
  obtain ⟨P,good,sub,x,t,hx,sign,v,hs⟩ := tune a S.good
  obtain ⟨C,cp,u⟩ := full_bound S.len (tilt_pos hx _ _) (Real.exp_pos t) hs
  obtain ⟨m,hm,w⟩ := huge_row hx cp v S.len
  refine ⟨⟨P,good,m⟩,hm,sub,?_⟩
  intro T bound contain
  change Signal a T m
  by_contra! bad
  apply w.not_ge
  let L := seg ((P a).cap a) 0 m
  have len : L.length = m := seg_len _ _ _
  have nL := seg_ne ((P a).cap a) 0 (show 0 < m by omega)
  have dir : ∀ n : ℕ, L.length ≤ n →
      ∃ D, Admissible (host T) n D ∧ 0 ≤ t * (mean n D - level a) := by
    intro n hn
    rw [len] at hn
    by_contra! no
    apply bad
    refine ⟨n,hn,?_⟩
    intro D ok
    have f := no D ok
    cases a
    · show mean n D < level false
      by_contra! ge
      exact f.not_ge (mul_nonneg (le_of_lt sign) (sub_nonneg.mpr ge))
    · show level true < mean n D
      by_contra! le
      exact f.not_ge (mul_nonneg_of_nonpos_of_nonpos (le_of_lt sign) (sub_nonpos.mpr le))
  simpa only [L,seg_len] using poly_bound hx cp nL contain (u T bound) dir

end

section

/- Alternate the two choices forever. The length bounds are strict
so the long rows at stage i are exactly those indexed by j ≥ i. -/

def turn (i : ℕ) := decide (i % 2 = 1)

def stage : ℕ → State
  | 0 => ⟨fun _ => allOn,starts,0⟩
  | i+1 => Classical.choose (advance (turn i) (stage i))

lemma stage_step (i : ℕ) : Step (turn i) (stage i) (stage (i+1)) := by
  rw [stage]
  exact Classical.choose_spec (advance _ _)

lemma lens : StrictMono (fun i => (stage i).len) :=
  strictMono_nat_of_lt_succ (fun i => (stage_step i).1)

lemma nested {i j : ℕ} (h : i ≤ j) : Smaller (stage j).masks (stage i).masks := by
  induction h with
  | refl => exact fun _ _ hx => hx
  | @step k _ ih =>
    exact fun b x hx => ih b x ((stage_step k).2.1 b x hx)

def rows : Rows := fun i =>
  ⟨(stage (i+1)).len,((stage (i+1)).masks (turn i)).cap (turn i)⟩

lemma rows_below (i : ℕ) : Below (stage (i+1)).masks (stage i).len rows := by
  intro j hj
  have le : i+1 ≤ j+1 := lens.lt_iff_lt.mp hj
  exact ⟨turn j,fun k => Mask.mono (nested le (turn j)) (turn j) k⟩

lemma signals (i : ℕ) : Signal (turn i) rows (stage (i+1)).len :=
  (stage_step i).2.2 rows (rows_below i) (contains_row rows i)

lemma high (N : ℕ) : ∃ n ≥ N, ∀ D, Admissible (host rows) n D →
    (1+1/500:ℝ) < mean n D := by
  have h := signals (2*N+1)
  rw [show turn (2*N+1) = true by simp [turn,Nat.add_mod]] at h
  obtain ⟨n,hn,e⟩ := h
  have g : 2*N+1+1 ≤ (stage (2*N+1+1)).len := lens.id_le _
  exact ⟨n,by omega,e⟩

lemma low (N : ℕ) : ∃ n ≥ N, ∀ D, Admissible (host rows) n D →
    mean n D < (1+1/1000:ℝ) := by
  have h := signals (2*N)
  rw [show turn (2*N) = false by simp [turn]] at h
  obtain ⟨n,hn,e⟩ := h
  have g : 2*N+1 ≤ (stage (2*N+1)).len := lens.id_le _
  exact ⟨n,by omega,e⟩

lemma oscillation_in {D : ℕ → Finset Edges} (ok : ∀ n, Admissible (host rows) n (D n)) :
    ¬ ∃ L : ℝ, Tendsto (fun n => mean n (D n)) atTop (𝓝 L) := by
  rintro ⟨L,h⟩
  by_cases e : (1+1/1000:ℝ) < L
  · obtain ⟨N,hN⟩ := eventually_atTop.1 (h.eventually (eventually_gt_nhds e))
    obtain ⟨n,hn,l⟩ := low N
    exact (hN n hn).not_gt (l _ (ok n))
  · have lt : L < 1+1/500 := by linarith
    obtain ⟨N,hN⟩ := eventually_atTop.1 (h.eventually (eventually_lt_nhds lt))
    obtain ⟨n,hn,l⟩ := high N
    exact (hN n hn).not_gt (l _ (ok n))

lemma connected_oscillation :
    ¬ ∃ L : ℝ, Tendsto (fun n => mean n (conns (host rows) (range n))) atTop (𝓝 L) :=
  oscillation_in (D := fun n => conns (host rows) (range n)) (just_admissible _)

lemma oscillation : ¬ ∃ L : ℝ, Tendsto (density (host rows)) atTop (𝓝 L) := by
  have e : density (host rows) = fun n => mean n (graphs (host rows) (range n)) :=
    funext (density_eq _)
  rw [e]
  exact oscillation_in (D := fun n => graphs (host rows) (range n)) (all_admissible _)

end

section

/- The original statement is polymorphic in the vertex universe.
Lifting the carrier changes neither the drawing nor any labelled count. -/

universe u

def lifted (G : SimpleGraph Node) : SimpleGraph (ULift.{u} Node) :=
  SimpleGraph.comap ULift.down G

lemma lift_planar {G : SimpleGraph Node} (p : HasPlanarDrawing G) :
    HasPlanarDrawing (lifted.{u} G) := by
  obtain ⟨f,g,h,k⟩ := p
  refine ⟨Equiv.ulift.toEmbedding.trans f,fun x y => g x.down y.down,?_,?_⟩
  · intro a b e
    obtain ⟨c,i,l,r,t,d⟩ := h a.down b.down e
    exact ⟨c,i,l,r,t,fun s hs v => d s hs v.down⟩
  · intro a b c d e z g₁ g₂
    exact k a.down b.down c.down d.down e z
      (g₁.imp (fun ne eq => ne (ULift.ext _ _ eq)) (fun ne eq => ne (ULift.ext _ _ eq)))
      (g₂.imp (fun ne eq => ne (ULift.ext _ _ eq)) (fun ne eq => ne (ULift.ext _ _ eq)))

lemma lift_density (G : SimpleGraph Node) : density (lifted.{u} G) = density G := by
  funext n
  have eq : labeledSubgraphs (lifted.{u} G) n = labeledSubgraphs G n := by
    ext H
    simp only [labeledSubgraphs,mem_filter,mem_univ,true_and]
    constructor
    · rintro ⟨e,h⟩
      exact ⟨e.trans Equiv.ulift.toEmbedding, h⟩
    · rintro ⟨e,h⟩
      exact ⟨e.trans Equiv.ulift.symm.toEmbedding,h⟩
  unfold density
  rw [eq]

lemma refutation : ¬ (∀ (V : Type u) [Infinite V] (G : SimpleGraph V),
    HasPlanarDrawing G → ∃ L : ℝ, Tendsto (density G) atTop (𝓝 L)) := by
  intro h
  have s := h (ULift.{u} Node) (lifted (host rows)) (lift_planar (host_planar rows))
  rw [lift_density] at s
  exact oscillation s

end

end
end Arbor

theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_215750.main) := by
  exact Arbor.refutation
