import OMAStatements.S_mo_137801

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

abbrev Cell := ℕ × ℤ

-- A common finer floor determines every coarser one.
lemma shrink_floor {x y : ℝ} {d D : ℕ} (hD : 0 < D) (hd : d ∣ D)
    (h : ⌊x * (D:ℝ)⌋ = ⌊y * (D:ℝ)⌋) :
    ⌊x * (d:ℝ)⌋ = ⌊y * (d:ℝ)⌋ := by
  obtain ⟨c, rfl⟩ := hd
  have hc : (0:ℝ) < c := by exact_mod_cast Nat.pos_of_mul_pos_left hD
  push_cast at h
  have step : ∀ a b : ℝ, ⌊a * ((d:ℝ) * c)⌋ = ⌊b * ((d:ℝ) * c)⌋ →
      ⌊a * (d:ℝ)⌋ ≤ ⌊b * (d:ℝ)⌋ := by
    intro a b e
    apply Int.le_floor.mpr
    apply le_of_mul_le_mul_right _ hc
    rw [mul_assoc]
    have p : ⌊a * (d:ℝ)⌋ * (c:ℤ) ≤ ⌊a * ((d:ℝ) * c)⌋ := by
      apply Int.le_floor.mpr
      push_cast
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (Int.floor_le _) hc.le
    rw [e] at p
    simpa using Int.le_floor.mp p
  exact le_antisymm (step x y h) (step y x h.symm)

lemma node_parent {i j : Cell} {x y : ℝ} (h : i.1 ≤ j.1)
    (hi : node i x) (hj : node j x) (hy : node j y) : node i y := by
  have e : ⌊y * ((2^j.1:ℕ):ℝ)⌋ = ⌊x * ((2^j.1:ℕ):ℝ)⌋ := by
    push_cast
    exact hy.trans hj.symm
  have g := shrink_floor (by positivity) (Nat.pow_dvd_pow 2 h) e
  push_cast at g
  exact g.trans hi

def Covers (C : Set Cell) (S : Set ℝ) : Prop := ∀ x ∈ S, ∃ i ∈ C, node i x

def bill (s : ℝ≥0) (C : Set Cell) : ℝ≥0∞ := ∑' i, C.indicator (cost s) i

def content (s : ℝ≥0) (S : Set ℝ) : ℝ≥0∞ :=
  ⨅ (C : Set Cell) (_ : Covers C S), bill s C

lemma content_le {s : ℝ≥0} {C : Set Cell} {S : Set ℝ} (h : Covers C S) :
    content s S ≤ bill s C := iInf₂_le C h

lemma bill_le {s : ℝ≥0} {A B : Set Cell} (h : A ⊆ B) : bill s A ≤ bill s B := by
  apply ENNReal.tsum_le_tsum
  intro i
  by_cases hi : i ∈ A
  · simp [hi, h hi]
  · simp [hi]

def front (C : Set Cell) : Set Cell :=
  {i | i ∈ C ∧ ∀ j ∈ C, ∀ x, node i x → node j x → i.1 ≤ j.1}

lemma front_covers {C : Set Cell} {S : Set ℝ} (h : Covers C S) : Covers (front C) S := by
  classical
  intro x hx
  have e : ∃ n, ∃ i ∈ C, node i x ∧ i.1 = n := by
    obtain ⟨i,hi,hx'⟩ := h x hx
    exact ⟨_,i,hi,hx',rfl⟩
  obtain ⟨i,hi,hx',ei⟩ := Nat.find_spec e
  refine ⟨i, ⟨hi, ?_⟩, hx'⟩
  intro j hj y hi' hj'
  by_contra! hl
  have gt := Nat.find_min' e (show ∃ k ∈ C, node k x ∧ k.1 = j.1 from
    ⟨j, hj, node_parent hl.le hj' hi' hx', rfl⟩)
  omega

def meetCover (A B : Set Cell) : Set Cell :=
  ((A ∪ B) \ front (A ∪ B)) ∪ (A ∩ B)

lemma meet_covers {A B : Set Cell} {S : Set ℝ} (ha : Covers A S) (hb : Covers B S) :
    Covers (meetCover A B) S := by
  intro x hx
  obtain ⟨i,hi,xi⟩ := ha x hx
  obtain ⟨j,hj,xj⟩ := hb x hx
  rcases lt_trichotomy i.1 j.1 with h|h|h
  · exact ⟨j, Or.inl ⟨Or.inr hj, fun H => h.not_ge (H.2 i (Or.inl hi) x xj xi)⟩, xj⟩
  · have e : i = j := Prod.ext h (by unfold node at xi xj; rw [h] at xi; exact xi.symm.trans xj)
    exact ⟨i, Or.inr ⟨hi,e.symm ▸ hj⟩,xi⟩
  · exact ⟨i, Or.inl ⟨Or.inl hi, fun H => h.not_ge (H.2 j (Or.inr hj) x xi xj)⟩, xi⟩

lemma merge_bill (s : ℝ≥0) (A B : Set Cell) :
    bill s (front (A ∪ B)) + bill s (meetCover A B) ≤ bill s A + bill s B := by
  classical
  unfold bill
  rw [← ENNReal.tsum_add, ← ENNReal.tsum_add]
  apply ENNReal.tsum_le_tsum
  intro i
  by_cases hi : i ∈ front (A ∪ B)
  · have hu := hi.1
    rcases hu with ha | hb
    · by_cases hb : i ∈ B <;> simp [meetCover, hi, ha, hb]
    · by_cases ha : i ∈ A <;> simp [meetCover, hi, ha, hb]
  · by_cases ha : i ∈ A <;> by_cases hb : i ∈ B <;>
      simp [meetCover, hi, ha, hb]
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

lemma cover_below {s : ℝ≥0} {S : Set ℝ} {z : ℝ≥0∞} (h : content s S < z) :
    ∃ C, Covers C S ∧ bill s C < z := by
  by_contra! hn
  exact h.not_ge (le_iInf₂ fun C hC => hn C hC)

def through (C : ℕ → Set Cell) (n : ℕ) : Set Cell :=
  {i | ∃ k ≤ n, i ∈ C k}

lemma through_succ (C : ℕ → Set Cell) (n : ℕ) :
    front (through C (n+1)) ⊆ front (front (through C n) ∪ C (n+1)) := by
  have he : through C (n+1) = through C n ∪ C (n+1) := by
    ext i
    constructor
    · rintro ⟨k,hk,h⟩
      by_cases H : k = n+1
      · right; exact H ▸ h
      · exact Or.inl ⟨k,by omega,h⟩
    · rintro (⟨k,hk,h⟩|h)
      · exact ⟨k,by omega,h⟩
      · exact ⟨n+1,le_rfl,h⟩
  rw [he]
  rintro i ⟨h,hmin⟩
  constructor
  · exact h.imp (fun p => ⟨p,fun j hj => hmin j (Or.inl hj)⟩) id
  · exact fun j hj => hmin j (hj.imp (fun p => p.1) id)

-- The intersection of two covers pays the old content. Thus at every finite
-- stage the merged cover costs at most the current content plus accumulated errors.
lemma merge_estimate {s : ℝ≥0} {S : ℕ → Set ℝ} {C : ℕ → Set Cell} {e : ℕ → ℝ≥0∞}
    (hS : Monotone S) (hf : ∀ n, content s (S n) ≠ ∞)
    (hc : ∀ n, Covers (C n) (S n)) (hb : ∀ n, bill s (C n) ≤ content s (S n) + e n)
    (n : ℕ) :
    bill s (front (through C n)) ≤ content s (S n) + ∑ i ∈ Finset.range (n+1), e i := by
  induction n with
  | zero =>
    simpa using (bill_le (s := s) (A := front (through C 0)) (B := C 0)
      (by rintro i ⟨⟨k,hk,hi⟩,_⟩; simpa [show k = 0 by omega] using hi)).trans (hb 0)
  | succ n ih =>
    have ha : Covers (front (through C n)) (S n) := by
      apply front_covers
      intro x hx
      obtain ⟨i,hi,hn⟩ := hc n x hx
      exact ⟨i,⟨n,le_rfl,hi⟩,hn⟩
    have hd : Covers (C (n+1)) (S n) := fun x hx => hc _ x (hS n.le_succ hx)
    apply (ENNReal.add_le_add_iff_right (hf n)).mp
    refine (add_le_add (bill_le (through_succ C n))
        (content_le (meet_covers ha hd))).trans ?_
    refine (merge_bill s _ _).trans ((add_le_add ih (hb (n+1))).trans ?_)
    rw [Finset.sum_range_succ _ (n+1)]
    exact le_of_eq (by ac_rfl)

-- Continuity from below of net content. No regularity of the sets is required.
lemma chain_bound {s : ℝ≥0} {S : ℕ → Set ℝ} {z : ℝ≥0∞}
    (hS : Monotone S) (h : ∀ n, content s (S n) ≤ z) : content s (⋃ n, S n) ≤ z := by
  classical
  apply ENNReal.le_of_forall_pos_le_add
  intro δ hδ hz
  obtain ⟨e,he,hsum⟩ := ENNReal.exists_pos_sum_of_countable'
    (show (δ:ℝ≥0∞) ≠ 0 by positivity) ℕ
  have hf (n) := ((h n).trans_lt hz).ne
  choose C hc hb using fun n => cover_below (ENNReal.lt_add_right (hf n) (he n).ne')
  have bd := merge_estimate hS hf hc (fun i => (hb i).le)
  have hcov : Covers (⋃ n, C n) (⋃ n, S n) := by
    intro x hx
    obtain ⟨n,hn⟩ := mem_iUnion.mp hx
    obtain ⟨i,hi,hi'⟩ := hc n x hn
    exact ⟨i,mem_iUnion.mpr ⟨n,hi⟩,hi'⟩
  refine (content_le (front_covers hcov)).trans ?_
  rw [bill, ENNReal.tsum_eq_iSup_sum]
  refine iSup_le fun F => ?_
  have ev : ∀ᶠ n in atTop, ∀ i ∈ F, i ∈ front (⋃ k, C k) → i ∈ front (through C n) := by
    rw [Finset.eventually_all]
    intro i _
    by_cases hi : i ∈ front (⋃ k, C k)
    · obtain ⟨k,hk⟩ := mem_iUnion.mp hi.1
      filter_upwards [eventually_ge_atTop k] with n hn _
      refine ⟨⟨k,hn,hk⟩, ?_⟩
      rintro j ⟨m,_,hm⟩
      exact hi.2 j (mem_iUnion.mpr ⟨m,hm⟩)
    · exact Eventually.of_forall fun _ H => False.elim (hi H)
  obtain ⟨n,hn⟩ := ev.exists
  refine le_trans (b := ∑ i ∈ F, (front (through C n)).indicator (cost s) i) ?_
    ((ENNReal.sum_le_tsum F).trans ((bd n).trans (add_le_add (h n)
      ((ENNReal.sum_le_tsum _).trans hsum.le))))
  apply Finset.sum_le_sum
  intro i hi
  by_cases H : i ∈ front (⋃ k, C k)
  · simp [H, hn i hi H]
  · simp [H]
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

lemma bill_finset (s : ℝ≥0) (F : Finset Cell) :
    bill s (↑F) = ∑ i ∈ F, cost s i := by
  rw [bill, tsum_eq_sum (s := F) (by intro i hi; simp [hi])]
  exact Finset.sum_congr rfl fun i hi => by simp [hi]

lemma node_dist {i : Cell} {x y : ℝ} (hx : node i x) (hy : node i y) :
    dist x y ≤ ((2:ℝ)^i.1)⁻¹ := by
  have h := Int.floor_eq_iff.mp hx
  have g := Int.floor_eq_iff.mp hy
  rw [Real.dist_eq, ← one_div, le_div_iff₀ (by positivity), ← abs_of_pos
    (show (0:ℝ) < 2^i.1 by positivity), ← abs_mul, abs_le]
  constructor <;> linarith

lemma content_zero {s : ℝ≥0} (hs : 0 < s) {S : Set ℝ} (hz : content s S = 0) :
    μH[(s:ℝ)] S = 0 := by
  classical
  have hs' : (0:ℝ) < s := hs
  let e := (Denumerable.eqv Cell).symm
  rw [Measure.hausdorffMeasure_apply]
  apply le_zero_iff.mp
  refine iSup₂_le fun r hr => ?_
  apply le_of_forall_gt_imp_ge_of_dense
  intro ε hε
  have hp : 0 < r ^ (s:ℝ) := by
    rw [← ENNReal.zero_rpow_of_pos hs', ENNReal.rpow_lt_rpow_iff hs']
    exact hr
  obtain ⟨C,hC,hb⟩ := cover_below (show content s S < min ε (r^(s:ℝ)) by
    rw [hz]; exact lt_min hε hp)
  let t (n : ℕ) := {x : ℝ | e n ∈ C ∧ node (e n) x}
  have ht : S ⊆ ⋃ n, t n := by
    intro x hx
    obtain ⟨i,hi,hx'⟩ := hC x hx
    obtain ⟨n,rfl⟩ := e.surjective i
    exact mem_iUnion.mpr ⟨n,hi,hx'⟩
  have hdiam (n) : ediam (t n) ^ (s:ℝ) ≤ C.indicator (cost s) (e n) := by
    by_cases hn : e n ∈ C
    · rw [indicator_of_mem hn]
      apply ENNReal.rpow_le_rpow _ s.2
      exact ediam_le_of_forall_dist_le (fun x hx y hy => node_dist hx.2 hy.2)
    · have he : t n = ∅ := by ext; simp [t,hn]
      simp [he, ENNReal.zero_rpow_of_pos hs']
  have hd (n) : ediam (t n) ≤ r := by
    apply (ENNReal.rpow_le_rpow_iff hs').mp
    exact (hdiam n).trans ((ENNReal.le_tsum (f := C.indicator (cost s)) _).trans
      (hb.le.trans (min_le_right _ _)))
  refine (iInf_le _ t).trans ((iInf_le _ ht).trans ((iInf_le _ hd).trans ?_))
  have hc : (∑' n, C.indicator (cost s) (e n)) = bill s C := e.tsum_eq _
  refine le_trans (b := ∑' n, C.indicator (cost s) (e n)) ?_ (hc.le.trans
    (hb.le.trans (min_le_left _ _)))
  exact ENNReal.tsum_le_tsum fun n => iSup_le fun _ => hdiam n

lemma content_pos {s : ℝ≥0} (hs : 0 < s) {S : Set ℝ} (h : μH[(s:ℝ)] S ≠ 0) :
    0 < content s S := pos_iff_ne_zero.mpr fun e => h (content_zero hs e)
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

-- Simultaneously uniformize countably many eventual conditions without
-- dropping below a fixed content threshold at any finite stage.
lemma schedule {s : ℝ≥0} {c : ℝ≥0∞} {S : Set ℝ} (hc : c < content s S)
    (P : ℕ → ℕ → ℝ → Prop) (h : ∀ x ∈ S, ∀ m, ∀ᶠ k in atTop, P m k x) :
    ∃ r : ℕ → ℕ, ∀ n, ∃ T : Set ℝ, T ⊆ S ∧ c < content s T ∧
    ∀ x ∈ T, ∀ m ≤ n, ∀ k ≥ r m, P m k x := by
  let V := {T : Set ℝ // T ⊆ S ∧ c < content s T}
  have step (m : ℕ) (t : V) :
      ∃ z : ℕ × V, z.2.val ⊆ t.val ∧ ∀ x ∈ z.2.val, ∀ k ≥ z.1, P m k x := by
    let B (N : ℕ) := {x ∈ t.val | ∀ k ≥ N, P m k x}
    have hB : Monotone B := by
      intro i j hij x hx
      exact ⟨hx.1,fun k hk => hx.2 k (hij.trans hk)⟩
    have he : (⋃ N, B N) = t.val := by
      ext x
      constructor
      · intro hx
        obtain ⟨_,h'⟩ := mem_iUnion.mp hx
        exact h'.1
      · intro hx
        obtain ⟨N,hN⟩ := eventually_atTop.1 (h x (t.property.1 hx) m)
        exact mem_iUnion.mpr ⟨N,hx,hN⟩
    have H : ∃ N, c < content s (B N) := by
      by_contra! hn
      exact t.property.2.not_ge (he ▸ chain_bound hB hn)
    obtain ⟨N,hN⟩ := H
    have sub : B N ⊆ t.val := fun _ hx => hx.1
    exact ⟨(N,⟨B N,sub.trans t.property.1,hN⟩),sub,fun _ hx => hx.2⟩
  choose g hg using step
  let a : ℕ → V := Nat.rec ⟨S,Subset.rfl,hc⟩ (fun n t => (g n t).2)
  have ha : Antitone (fun n => (a n).val) :=
    antitone_nat_of_succ_le (fun n => (hg n (a n)).1)
  refine ⟨fun m => (g m (a m)).1,fun n =>
    ⟨(a (n+1)).val, (a (n+1)).property.1, (a (n+1)).property.2, ?_⟩⟩
  intro x hx m hm
  exact (hg m (a m)).2 x (ha (Nat.succ_le_succ hm) hx)

variable {a b : ℕ} {u : Fin a → ℝ} {v : Fin b → ℝ}

def unitSet (a b : ℕ) (u : Fin a → ℝ) (v : Fin b → ℝ) : Set ℝ :=
  Ico (0:ℝ) 1 ∩ (level a u ∩ level b v)

lemma unit_dim (a b : ℕ) (u : Fin a → ℝ) (v : Fin b → ℝ) :
    dimH (level a u ∩ level b v) ≤ dimH (unitSet a b u v) := by
  have sub : level a u ∩ level b v ⊆
      ⋃ z : ℤ, (fun x : ℝ => x + z) '' unitSet a b u v := by
    intro x h
    have hx : Int.fract x ∈ Ico (0:ℝ) 1 := ⟨Int.fract_nonneg _, Int.fract_lt_one _⟩
    refine mem_iUnion.mpr ⟨⌊x⌋, Int.fract x, ⟨hx,?_⟩, ?_⟩
    · simpa only [level,mem_inter_iff,mem_ofPred_eq,Int.fract_eq_self.mpr hx] using h
    · exact sub_add_cancel x _
  apply (dimH_mono sub).trans
  rw [dimH_iUnion]
  exact iSup_le fun z => (isometry_add_right (z:ℝ)).dimH_image _ |>.le

lemma event_test {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1) (h : x ∈ level a u) (m : ℕ) :
    ∀ᶠ k in atTop, test a u x m k := by
  change ∀ᶠ k in atTop, ∀ i, |freq a x k i - u i| ≤ 1 / ((m:ℝ)+1)
  rw [eventually_all]
  intro i
  have he := h i
  rw [Int.fract_eq_self.mpr hx] at he
  filter_upwards [Metric.tendsto_nhds.mp he (1/((m:ℝ)+1)) (by positivity)] with k hk
  exact (Real.dist_eq _ _ ▸ hk.le : |freq a x k i - u i| ≤ _)
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

variable {a b n : ℕ} {u : Fin a → ℝ} {v : Fin b → ℝ}

lemma freq_agree {k : ℕ} {x y : ℝ} (i : Fin a)
    (he : ∀ j < k, ⌊x * (a:ℝ)^(j+1)⌋ = ⌊y * (a:ℝ)^(j+1)⌋) :
    freq a x k i = freq a y k i := by
  unfold freq
  have h : (Finset.range k).filter (fun j => ⌊x * (a:ℝ)^(j+1)⌋ % (a:ℤ) = (i.val:ℤ)) =
      (Finset.range k).filter (fun j => ⌊y * (a:ℝ)^(j+1)⌋ % (a:ℤ) = (i.val:ℤ)) := by
    exact Finset.filter_congr fun j hj => by rw [he j (Finset.mem_range.mp hj)]
  rw [h]

lemma test_agree {k m D e : ℕ} {x y : ℝ}
    (h : ⌊x * (D:ℝ)⌋ = ⌊y * (D:ℝ)⌋) (hD : 0 < D) (hd : a^e ∣ D)
    (hk : k ≤ e) (hx : test a u x m k) : test a u y m k := by
  intro i
  have he (j : ℕ) (hj : j < k) : ⌊y * (a:ℝ)^(j+1)⌋ = ⌊x * (a:ℝ)^(j+1)⌋ := by
    have H := shrink_floor hD ((Nat.pow_dvd_pow a (show j+1 ≤ e by omega)).trans hd) h.symm
    push_cast at H
    exact H
  rw [freq_agree i he]
  exact hx i

lemma mesh_pos (ha : 2 ≤ a) (hb : 2 ≤ b) (n : ℕ) : 0 < mesh a b n := by
  unfold mesh
  positivity

lemma grid {D : ℕ} (hD : 0 < D) {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1) :
    ∃ j : ℕ, j < D ∧ ⌊x * (D:ℝ)⌋ = ⌊((j:ℝ) / D) * (D:ℝ)⌋ := by
  have hd : (0:ℝ) < D := by positivity
  have h0 := mul_nonneg hx.1 hd.le
  refine ⟨⌊x * (D:ℝ)⌋₊, (Nat.floor_lt h0).mpr ?_, ?_⟩
  · simpa using mul_lt_mul_of_pos_right hx.2 hd
  · rw [div_mul_cancel₀ _ hd.ne', Int.floor_natCast, Int.natCast_floor_eq_floor h0]

lemma mesh_cover (ha : 2 ≤ a) (hb : 2 ≤ b) {r : ℕ → ℕ} {F : Finset Cell}
    (hF : ∀ i ∈ F, i.1 ≤ n)
    (hcov : ∀ j < mesh a b n, passes a b u v r n (sample a b n j) →
      ∃ i ∈ F, node i (sample a b n j)) {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1)
    (hp : passes a b u v r n x) : ∃ i ∈ F, node i x := by
  have hd := mesh_pos ha hb n
  obtain ⟨j,hj,he⟩ := grid hd hx
  have h : passes a b u v r n (sample a b n j) := by
    intro m hm k hk h0 hr
    obtain ⟨h₁,h₂⟩ := hp m hm k hk h0 hr
    exact ⟨test_agree he hd (pow_dvd_pow_of_dvd (dvd_mul_of_dvd_left (dvd_mul_left a 2) b : a ∣ 2*a*b) n) hk h₁,
      test_agree he hd (pow_dvd_pow_of_dvd (by simp : b ∣ 2*a*b) n) hk h₂⟩
  obtain ⟨i,hi,hi'⟩ := hcov j hj h
  have e := shrink_floor hd ((Nat.pow_dvd_pow 2 (hF i hi)).trans
    (pow_dvd_pow_of_dvd (dvd_mul_of_dvd_left (dvd_mul_right 2 a) b : 2 ∣ 2*a*b) n)) he
  simp only [Nat.cast_pow, Nat.cast_ofNat] at e
  exact ⟨i,hi,e.trans hi'⟩

lemma dimension_to_cuts (ha : 2 ≤ a) (hb : 2 ≤ b)
    {s : ℝ≥0} (hs : 0 < s) (hd : (s:ℝ≥0∞) < dimH (level a u ∩ level b v)) :
    cutTest a b u v s := by
  have hm := hausdorffMeasure_of_lt_dimH (hd.trans_le (unit_dim a b u v))
  obtain ⟨c,hc,hc'⟩ := exists_between (content_pos hs (by rw [hm]; exact ENNReal.top_ne_zero :
    μH[(s:ℝ)] (unitSet a b u v) ≠ 0))
  obtain ⟨r,hr⟩ := schedule hc' (fun m k x => test a u x m k ∧ test b v x m k)
    (fun _ hx m => (event_test hx.1 hx.2.1 m).and (event_test hx.1 hx.2.2 m))
  refine ⟨r,c,hc,?_⟩
  intro n F hF hcov
  obtain ⟨T,hT,hcT,hp⟩ := hr n
  rw [← bill_finset]
  refine hcT.le.trans (content_le ?_)
  intro x hx
  exact mesh_cover ha hb hF hcov (hT hx).1 fun m hm k _ _ hk => hp x hx m hm k hk
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

variable {a b : ℕ} {u : Fin a → ℝ} {v : Fin b → ℝ} {r : ℕ → ℕ}

def ends : Set ℝ := range (fun p : ℤ × ℕ => (p.1:ℝ) / p.2)

lemma stable_freq {x : ℝ} (hx : x ∉ ends) (ha : 2 ≤ a) {y : ℕ → ℝ}
    (hy : Tendsto y atTop (𝓝 x)) (k : ℕ) :
    ∀ᶠ n in atTop, ∀ i, freq a (y n) k i = freq a x k i := by
  have he : ∀ᶠ n in atTop, ∀ j ∈ Finset.range k,
      ⌊y n * (a:ℝ)^(j+1)⌋ = ⌊x * (a:ℝ)^(j+1)⌋ := by
    rw [Finset.eventually_all]
    intro j _
    let z := ⌊x * (a:ℝ)^(j+1)⌋
    have hl : (z:ℝ) < x * (a:ℝ)^(j+1) := by
      refine lt_of_le_of_ne (Int.floor_le _) ?_
      intro he
      apply hx
      refine ⟨(z,a^(j+1)),?_⟩
      dsimp
      rw [Nat.cast_pow, he, mul_div_cancel_right₀ _ (by positivity)]
    have ht := hy.mul_const ((a:ℝ)^(j+1))
    filter_upwards [ht.eventually (lt_mem_nhds hl),
      ht.eventually (gt_mem_nhds (Int.lt_floor_add_one _))] with n h₁ h₂
    exact Int.floor_eq_iff.mpr ⟨le_of_lt h₁,h₂⟩
  filter_upwards [he] with n hn i
  exact freq_agree i fun j hj => hn j (Finset.mem_range.mpr hj)

lemma limit_level (ha : 2 ≤ a) {x : ℝ} (hx : x ∈ Icc (0:ℝ) 1) (he : x ∉ ends)
    {y : ℕ → ℝ} (hy : Tendsto y atTop (𝓝 x))
    (h : ∀ m k, 0 < k → r m ≤ k → ∀ᶠ n in atTop, test a u (y n) m k) : x ∈ level a u := by
  have hx' : x < 1 := lt_of_le_of_ne hx.2 (by
    rintro rfl; exact he ⟨(1,1),by simp⟩)
  intro i
  rw [Int.fract_eq_self.mpr ⟨hx.1,hx'⟩]
  apply Metric.tendsto_nhds.mpr
  intro ε hε
  obtain ⟨m,hm⟩ := exists_nat_one_div_lt hε
  filter_upwards [eventually_ge_atTop (r m), eventually_gt_atTop 0] with k hk hk'
  obtain ⟨n,hn,hn'⟩ := ((h m k hk' hk).and (stable_freq he ha hy k)).exists
  rw [Real.dist_eq, ← hn' i]
  exact (hn i).trans_lt hm

-- If an open cover contains every point of the desired intersection and all
-- grid endpoints, some finite initial subfamily already covers the passing
-- samples at every sufficiently large stage.
lemma finite_stage (ha : 2 ≤ a) (hb : 2 ≤ b)
    (r : ℕ → ℕ) {G : ℕ → Set ℝ} (ho : ∀ i, IsOpen (G i))
    (hG : (level a u ∩ level b v) ∪ ends ⊆ ⋃ i, G i) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ j < mesh a b n, passes a b u v r n (sample a b n j) →
      ∃ i < N, sample a b n j ∈ G i := by
  by_contra! hn
  choose d hd j hj hp hout using hn
  let y (n : ℕ) := sample a b (d n) (j n)
  have hy (n : ℕ) : y n ∈ Icc (0:ℝ) 1 := by
    have h := mesh_pos ha hb (d n)
    unfold y sample
    exact ⟨by positivity, (div_le_one (by positivity)).mpr (Nat.cast_le.mpr (hj n).le)⟩
  obtain ⟨x,hx,φ,hφ,ht⟩ := isCompact_Icc.tendsto_subseq hy
  have hg : x ∉ (level a u ∩ level b v) ∪ ends := by
    intro H
    obtain ⟨i,hi⟩ := mem_iUnion.mp (hG H)
    obtain ⟨n,hn,gn⟩ := ((hφ.tendsto_atTop.eventually (eventually_gt_atTop i)).and
      (ht.eventually ((ho i).mem_nhds hi))).exists
    exact hout (φ n) i hn gn
  have he : x ∉ ends := fun h => hg (Or.inr h)
  have htest (m k : ℕ) (hk : 0 < k) (hr : r m ≤ k) :
      ∀ᶠ n in atTop, test a u ((y ∘ φ) n) m k ∧ test b v ((y ∘ φ) n) m k := by
    filter_upwards [hφ.tendsto_atTop.eventually (eventually_ge_atTop m),
      hφ.tendsto_atTop.eventually (eventually_ge_atTop k)] with n hm hn
    exact hp (φ n) m (hm.trans (hd _)) k (hn.trans (hd _)) hk hr
  exact hg (Or.inl ⟨limit_level ha hx he ht (r := r) (fun m k hk hr => (htest m k hk hr).mono
    (fun _ h => h.1)),limit_level hb hx he ht (r := r) (fun m k hk hr => (htest m k hk hr).mono
    (fun _ h => h.2))⟩)
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

def side (n : ℕ) : ℝ≥0∞ := ENNReal.ofReal (((2:ℝ)^n)⁻¹)

lemma side_tendsto : Tendsto side atTop (𝓝 0) := by
  unfold side
  simpa only [inv_pow, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal
    (tendsto_pow_atTop_nhds_zero_of_lt_one (show (0:ℝ) ≤ 2⁻¹ by norm_num) (by norm_num))

lemma side_pos (n : ℕ) : 0 < side n := by unfold side; positivity

lemma side_prev (n : ℕ) : side n = 2 * side (n+1) := by
  unfold side
  rw [← ENNReal.ofReal_ofNat (n := 2), ← ENNReal.ofReal_mul (by norm_num)]
  congr 1
  rw [pow_succ]
  field_simp

lemma side_choice {D e : ℝ≥0∞} (hD : D < 1) (he : 0 < e) {s : ℝ≥0} (hs : 0 < s) :
    ∃ n, D < side n ∧ side n ^ (s:ℝ) ≤ 2 ^ (s:ℝ) * D ^ (s:ℝ) + e := by
  classical
  by_cases hz : D = 0
  · have ht := side_tendsto.ennrpow_const (s:ℝ)
    rw [ENNReal.zero_rpow_of_pos (show (0:ℝ) < s from hs)] at ht
    obtain ⟨n,hn⟩ := (ht.eventually (gt_mem_nhds he)).exists
    exact ⟨n,hz ▸ side_pos n,hn.le.trans le_add_self⟩
  · have hp : 0 < 2 * D := by positivity
    have hex : ∃ n, side n ≤ 2 * D := (side_tendsto.eventually (gt_mem_nhds hp)).exists.imp
      (fun _ hn => le_of_lt hn)
    refine ⟨Nat.find hex, ?_, ?_⟩
    · generalize h : Nat.find hex = k
      cases k with
      | zero => simpa [side] using hD
      | succ k =>
        have h' := lt_of_not_ge (Nat.find_min hex (show k < Nat.find hex by omega))
        rw [side_prev] at h'
        by_contra! hn
        exact h'.not_ge (mul_le_mul_right hn _)
    · have H := ENNReal.rpow_le_rpow (Nat.find_spec hex) s.2
      rw [ENNReal.mul_rpow_of_nonneg _ _ s.2] at H
      exact H.trans le_self_add

def threeCells (n : ℕ) (z : ℝ) : Finset Cell :=
  let k := ⌊z * (2:ℝ)^n⌋
  {(n,k-1),(n,k),(n,k+1)}

lemma three_sum (s : ℝ≥0) (n : ℕ) (z : ℝ) :
    ∑ i ∈ threeCells n z, cost s i = 3 * side n ^ (s:ℝ) := by
  let k := ⌊z * (2:ℝ)^n⌋
  change ∑ i ∈ ({(n,k-1),(n,k),(n,k+1)} : Finset Cell), cost s i = _
  rw [Finset.sum_insert (by simp only [Finset.mem_insert,Finset.mem_singleton,Prod.mk.injEq]; omega),
    Finset.sum_insert (by simp only [Finset.mem_singleton,Prod.mk.injEq]; omega),
    Finset.sum_singleton]
  unfold cost side
  dsimp only
  ring

lemma three_covers (n : ℕ) (z : ℝ) : Covers (↑(threeCells n z)) (ball z (((2:ℝ)^n)⁻¹)) := by
  intro x hx
  have h := mem_ball.mp hx
  rw [Real.dist_eq, ← one_div, lt_div_iff₀ (by positivity), ← abs_of_pos
    (show (0:ℝ) < 2^n by positivity), ← abs_mul, abs_lt] at h
  let k := ⌊z * (2:ℝ)^n⌋
  have hl : k - 1 ≤ ⌊x * (2:ℝ)^n⌋ := by
    apply Int.le_floor.mpr
    push_cast
    have : (k:ℝ) ≤ z * 2^n := Int.floor_le _
    linarith
  have hu : ⌊x * (2:ℝ)^n⌋ < k+2 := by
    apply Int.floor_lt.mpr
    push_cast
    have : z * (2:ℝ)^n < k+1 := Int.lt_floor_add_one _
    linarith
  refine ⟨(n,⌊x * (2:ℝ)^n⌋),?_,rfl⟩
  simp only [threeCells, Finset.mem_coe, Finset.mem_insert, Finset.mem_singleton, Prod.mk.injEq, true_and, eq_self]
  dsimp [k] at hl hu
  omega

lemma inflate {s : ℝ≥0} (hs : 0 < s) (T : Set ℝ) (hT : ediam T < 1)
    {e : ℝ≥0∞} (he : 0 < e) :
    ∃ G : Set ℝ, ∃ F : Finset Cell, IsOpen G ∧ T ⊆ G ∧ Covers (↑F) G ∧
      ∑ i ∈ F, cost s i ≤ 3 * (2 ^ (s:ℝ) * ediam T ^ (s:ℝ) + e) := by
  rcases T.eq_empty_or_nonempty with rfl | ⟨z,hz⟩
  · exact ⟨∅,∅,isOpen_empty,Subset.rfl,fun _ hx => False.elim hx,by simp⟩
  obtain ⟨n,hn,hc⟩ := side_choice hT he hs
  refine ⟨_,_,isOpen_ball,?_,three_covers n z,?_⟩
  · exact fun _ hx => mem_ball.mpr (edist_lt_ofReal.mp ((edist_le_ediam_of_mem hx hz).trans_lt hn))
  · rw [three_sum]
    exact mul_le_mul_right hc _
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

lemma small_cover {s : ℝ≥0} (hs : 0 < s) {S : Set ℝ} (h : μH[(s:ℝ)] S = 0)
    {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ T : ℕ → Set ℝ, S ⊆ ⋃ n, T n ∧ (∀ n, ediam (T n) < 1) ∧
      ∑' n, ediam (T n) ^ (s:ℝ) < δ := by
  rw [Measure.hausdorffMeasure_apply] at h
  have hl := ((le_iSup₂ (f := fun (r : ℝ≥0∞) (_ : 0 < r) =>
    ⨅ (t : ℕ → Set ℝ) (_ : S ⊆ ⋃ n, t n) (_ : ∀ n, ediam (t n) ≤ r),
      ∑' n, ⨆ _ : (t n).Nonempty, ediam (t n) ^ (s:ℝ)) (1/2) (by norm_num)).trans_eq h).trans_lt hδ
  obtain ⟨t,ht⟩ := iInf_lt_iff.mp hl
  obtain ⟨hc,hc'⟩ := iInf_lt_iff.mp ht
  obtain ⟨hd,hd'⟩ := iInf_lt_iff.mp hc'
  refine ⟨t,hc,fun n => (hd n).trans_lt (by norm_num), lt_of_le_of_lt ?_ hd'⟩
  apply ENNReal.tsum_le_tsum
  intro n
  rcases (t n).eq_empty_or_nonempty with H|H
  · simp [H,ENNReal.zero_rpow_of_pos (show (0:ℝ) < s from hs)]
  · exact le_iSup (fun _ : (t n).Nonempty => ediam (t n) ^ (s:ℝ)) H

lemma union_bill (s : ℝ≥0) (F : ℕ → Finset Cell) (N : ℕ) :
    ∑ i ∈ (Finset.range N).biUnion F, cost s i ≤ ∑' j, ∑ i ∈ F j, cost s i := by
  refine le_trans (b := ∑ j ∈ Finset.range N, ∑ i ∈ F j, cost s i) ?_
    (ENNReal.sum_le_tsum _)
  induction N with
  | zero => simp
  | succ n ih =>
    rw [Finset.range_add_one,Finset.biUnion_insert,Finset.sum_insert (by simp)]
    refine le_trans (b := (∑ i ∈ F n, cost s i) +
      ∑ i ∈ (Finset.range n).biUnion F, cost s i) ?_ (add_le_add_right ih _)
    rw [← Finset.sum_union_inter]
    exact le_self_add

lemma open_grid {s : ℝ≥0} (hs : 0 < s) {S : Set ℝ} (h : μH[(s:ℝ)] S = 0)
    {c : ℝ≥0∞} (hc : 0 < c) :
    ∃ (G : ℕ → Set ℝ) (F : ℕ → Finset Cell), (∀ n, IsOpen (G n)) ∧ S ⊆ ⋃ n, G n ∧
      (∀ n, Covers (↑(F n)) (G n)) ∧ (∑' j, ∑ i ∈ F j, cost s i) < c := by
  let K : ℝ≥0∞ := 3 * (2 ^ (s:ℝ) + 1)
  have hk : 0 < K := by
    apply ENNReal.mul_pos (by norm_num)
    exact (lt_of_lt_of_le zero_lt_one le_add_self).ne'
  have hf : K ≠ ∞ := ENNReal.mul_ne_top (by norm_num)
    (ENNReal.add_ne_top.mpr ⟨ENNReal.rpow_ne_top_of_nonneg s.2 (by norm_num),ENNReal.one_ne_top⟩)
  obtain ⟨d,hd,hc'⟩ := exists_between hc
  let δ := d / K
  have hδ : 0 < δ := ENNReal.div_pos hd.ne' hf
  obtain ⟨T,ht,hD,hts⟩ := small_cover hs h hδ
  obtain ⟨e,he,hes⟩ := ENNReal.exists_pos_sum_of_countable' hδ.ne' ℕ
  choose G F hg hsub hcov hsum using fun i => inflate hs (T i) (hD i) (he i)
  refine ⟨G,F,hg,ht.trans (iUnion_mono hsub),hcov,?_⟩
  refine (ENNReal.tsum_le_tsum hsum).trans_lt ?_
  rw [ENNReal.tsum_mul_left, ENNReal.tsum_add, ENNReal.tsum_mul_left]
  refine lt_of_le_of_lt (mul_le_mul_right (add_le_add (mul_le_mul_right hts.le _) hes.le) _) ?_
  rw [show (3:ℝ≥0∞) * (2 ^ (s:ℝ) * δ + δ) = K * δ by unfold K; ring,
      show K * δ = d from ENNReal.mul_div_cancel hk.ne' hf]
  exact hc'
end
end DualDigits

namespace DualDigits
open OMA.S_mo_137801
open MeasureTheory Set Filter Topology Metric
open scoped ENNReal NNReal
noncomputable section

variable {a b : ℕ} {u : Fin a → ℝ} {v : Fin b → ℝ}

lemma cuts_to_dimension (ha : 2 ≤ a) (hb : 2 ≤ b)
    {s : ℝ≥0} (hs : 0 < s) (h : cutTest a b u v s) :
    (s:ℝ≥0∞) ≤ dimH (level a u ∩ level b v) := by
  by_contra! hd
  have hz : dimH ((level a u ∩ level b v) ∪ ends) < (s:ℝ≥0∞) := by
    rw [dimH_union,dimH_countable (show ends.Countable from countable_range _)]
    exact max_lt hd (ENNReal.coe_pos.mpr hs)
  obtain ⟨r,c,hc,hcut⟩ := h
  obtain ⟨G,F,ho,hG,hcov,hsum⟩ := open_grid hs (hausdorffMeasure_of_dimH_lt hz) hc
  obtain ⟨N,hN⟩ := finite_stage ha hb r ho hG
  let U := (Finset.range N).biUnion F
  let n := max N (U.sup Prod.fst)
  have hle : ∀ i ∈ U, i.1 ≤ n := fun i hi => (Finset.le_sup (f := Prod.fst) hi).trans
    (le_max_right _ _)
  have hcf : ∀ j < mesh a b n, passes a b u v r n (sample a b n j) →
      ∃ i ∈ U, node i (sample a b n j) := by
    intro j hj hp
    obtain ⟨k,hk,hj'⟩ := hN n (le_max_left _ _) j hj hp
    obtain ⟨i,hi,hi'⟩ := hcov k _ hj'
    exact ⟨i,Finset.mem_biUnion.mpr ⟨k,Finset.mem_range.mpr hk,hi⟩,hi'⟩
  exact hsum.not_ge ((hcut n U hle hcf).trans (union_bill _ _ _))

theorem formula (a b : ℕ) (ha : 2 ≤ a) (hb : 2 ≤ b) (u : Fin a → ℝ) (v : Fin b → ℝ) :
    dimH (level a u ∩ level b v) =
      ⨆ (s : ℝ≥0) (_ : 0 < s) (_ : cutTest a b u v s), (s : ℝ≥0∞) := by
  apply le_antisymm
  · by_contra! hd
    obtain ⟨d,hl,hr⟩ := ENNReal.lt_iff_exists_nnreal_btwn.mp hd
    have hp := ENNReal.coe_pos.mp ((bot_le : (0:ℝ≥0∞) ≤ _).trans_lt hl)
    exact hl.not_ge (le_iSup_of_le d (le_iSup_of_le hp
      (le_iSup_of_le (dimension_to_cuts ha hb hp hr) le_rfl)))
  · exact iSup_le fun _ => iSup_le fun hs => iSup_le fun h => cuts_to_dimension ha hb hs h
end
end DualDigits

theorem OMA.solution : type_of% @OMA.S_mo_137801.main := by
  intro a b ha hb u v _ _
  exact DualDigits.formula a b ha hb u v

