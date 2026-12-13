import OMAStatements.S_mo_409981

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

/-!
The test number has a geometric law with parameter 2/3. Each atom
outweighs the full tail after it. Hence the probability of success to
a given precision determines the results of a finite battery of tests.

Related desk notes on this problem are #1250674 by @jdnsjxhbsjdhj
(congruence classes) and #2440627 by @PianothShaveck (point configurations).
We use simultaneous hits of open balls. These tests also give a uniform
inverse estimate, using a largest attainable hit pattern on a finite grid.
-/

open Classical

def term (P : ℕ → Prop) (n : ℕ) : ℝ := if P n then 2/3*(1/3)^n else 0
def chance (P : ℕ → Prop) : ℝ := ∑' n, term P n
def nextTest (P : ℕ → Prop) (n : ℕ) := P (n+1)

lemma weights : HasSum (fun n : ℕ => (2/3 : ℝ)*(1/3)^n) 1 := by
  convert (hasSum_geometric_of_lt_one (r := (1/3:ℝ)) (by norm_num)
    (by norm_num)).mul_left (2/3) using 1 <;> first | rfl | norm_num

lemma sum_term (P : ℕ → Prop) : Summable (term P) :=
  .of_nonneg_of_le (fun i => by unfold term; split <;> positivity)
    (fun i => by unfold term; split <;> first | exact le_rfl | positivity) weights.summable

lemma chance_range (P : ℕ → Prop) : chance P ∈ Icc (0:ℝ) 1 := by
  refine ⟨tsum_nonneg fun i => by unfold term; split <;> positivity,?_⟩
  exact ((sum_term P).tsum_le_tsum (fun i => by
    unfold term; split <;> first | exact le_rfl | positivity) weights.summable).trans_eq weights.tsum_eq

lemma chance_mono {P Q : ℕ → Prop} (h : ∀ i, P i → Q i) : chance P ≤ chance Q := by
  refine (sum_term P).tsum_le_tsum ?_ (sum_term Q)
  intro i
  by_cases e : P i
  · simp [term,e,h i e]
  · simp only [term,if_neg e]
    split <;> positivity

lemma chance_rec (P : ℕ → Prop) :
    chance P = (if P 0 then 2/3 else 0) + (1/3)*chance (nextTest P) := by
  rw [chance,(sum_term P).tsum_eq_zero_add,chance,← (sum_term _).tsum_mul_left]
  congr 1
  · simp [term]
  · apply tsum_congr
    intro n
    by_cases e : P (n+1) <;> simp [term,nextTest,e,pow_succ]
    ring

lemma finite_lower (n : ℕ) {P Q : ℕ → Prop} (h : ∀ i < n, P i → Q i) :
    chance P ≤ chance Q + (1/3)^n := by
  induction n generalizing P Q with
  | zero => rw [pow_zero]; linarith [(chance_range P).2,(chance_range Q).1]
  | succ n ih =>
    have ht := ih (P := nextTest P) (Q := nextTest Q)
      (fun i hi => h _ (Nat.succ_lt_succ hi))
    have he : P 0 → Q 0 := h 0 (by omega)
    rw [chance_rec P,chance_rec Q,pow_succ]
    split_ifs <;> first | tauto | linarith

lemma read_tests (n : ℕ) {P Q : ℕ → Prop} (h : |chance P - chance Q| < (1/3)^n) :
    ∀ i < n, P i ↔ Q i := by
  induction n generalizing P Q with
  | zero => simp
  | succ n ih =>
    have hw : (1/3:ℝ)^n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    rw [chance_rec P,chance_rec Q,pow_succ,abs_lt] at h
    have he : P 0 ↔ Q 0 := by
      have hl := chance_range (nextTest P)
      have hr := chance_range (nextTest Q)
      split_ifs at h <;> first | tauto | linarith [hl.1,hl.2,hr.1,hr.2]
    have ht : |chance (nextTest P) - chance (nextTest Q)| < (1/3)^n := by
      rw [he] at h
      rw [abs_lt]
      constructor <;> linarith
    intro i hi
    cases i with
    | zero => exact he
    | succ i => exact ih ht i (Nat.lt_of_succ_lt_succ hi)

end
end HitProbability

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

abbrev Test := ℕ × Finset ℕ

def hits (u : ℕ → ℂ) (A : Set ℂ) (t : Test) :=
  ∃ e : Motion, ∀ i ∈ t.2, ∃ x ∈ A, dist (e x) (u i) < (1/2 : ℝ)^t.1

def score (u : ℕ → ℂ) (tests : ℕ → Test) (A : Set ℂ) :=
  chance fun n => hits u A (tests n)

def near (A B : Set ℂ) (δ : ℝ) := ∀ x ∈ A, ∃ y ∈ B, dist x y < δ

variable {u : ℕ → ℂ} {A B : Set ℂ} {t : Test} {tests : ℕ → Test}

lemma hits_move (g : Motion) : hits u (g '' A) t ↔ hits u A t := by
  constructor
  · rintro ⟨e,he⟩
    refine ⟨g.trans e,fun i hi => ?_⟩
    obtain ⟨_,⟨x,hx,rfl⟩,hh⟩ := he i hi
    exact ⟨x,hx,hh⟩
  · rintro ⟨e,he⟩
    refine ⟨g.symm.trans e,fun i hi => ?_⟩
    obtain ⟨x,hx,hh⟩ := he i hi
    exact ⟨g x,mem_image_of_mem _ hx,by simpa using hh⟩

lemma hits_open (h : hits u A t) :
    ∀ᶠ δ : ℝ in 𝓝[>] 0, ∀ B : Set ℂ, near A B δ → hits u B t := by
  obtain ⟨e,he⟩ := h
  have hs : ∀ᶠ δ : ℝ in 𝓝[>] 0, ∀ i ∈ t.2, ∃ x ∈ A, dist (e x) (u i) + δ < (1/2:ℝ)^t.1 := by
    apply (Finset.eventually_all _).mpr
    intro i hi
    obtain ⟨x,hx,hh⟩ := he i hi
    filter_upwards [mem_nhdsWithin_of_mem_nhds (gt_mem_nhds (sub_pos.mpr hh))] with δ hδ
    exact ⟨x,hx,by linarith [show δ < (1/2:ℝ)^t.1 - dist (e x) (u i) from hδ]⟩
  filter_upwards [hs] with δ hδ B hb
  refine ⟨e,fun i hi => ?_⟩
  obtain ⟨x,hx,hh⟩ := hδ i hi
  obtain ⟨y,hy,hy'⟩ := hb x hx
  refine ⟨y,hy,?_⟩
  have ht := dist_triangle (e y) (e x) (u i)
  rw [e.dist_eq,dist_comm y x] at ht
  linarith

lemma geometric (u : ℕ → ℂ) (tests : ℕ → Test) : Quantity (score u tests) := by
  refine ⟨?_,?_,?_⟩
  · intro A e
    simp only [score,hits_move]
  · intro A B h
    refine chance_mono (fun n hh => ?_)
    obtain ⟨e,he⟩ := hh
    exact ⟨e,fun i hi => by
      obtain ⟨x,hx,hx'⟩ := he i hi
      exact ⟨x,h hx,hx'⟩⟩
  · intro A a ha
    obtain ⟨n,hn⟩ := exists_pow_lt_of_lt_one (sub_pos.mpr ha) (show (1/3 : ℝ) < 1 by norm_num)
    have hs : ∀ᶠ δ : ℝ in 𝓝[>] 0, ∀ i ∈ Finset.range n,
        hits u A (tests i) → ∀ B : Set ℂ, near A B δ → hits u B (tests i) := by
      apply (Finset.eventually_all _).mpr
      intro i _
      by_cases e : hits u A (tests i)
      · exact (hits_open e).mono fun _ hh _ => hh
      · exact Eventually.of_forall fun _ h => (e h).elim
    obtain ⟨δ,hδ,hp⟩ := (hs.and (show ∀ᶠ δ : ℝ in 𝓝[>] 0, 0 < δ from self_mem_nhdsWithin)).exists
    refine ⟨δ,hp,fun B hb => ?_⟩
    have hh : score u tests A ≤ score u tests B + (1/3 : ℝ)^n :=
      finite_lower n fun i hi h => hδ i (Finset.mem_range.mpr hi) h B hb
    linarith

lemma same_finite (he : Function.Surjective tests) (u : ℕ → ℂ) (D : Finset Test) :
    ∃ δ > (0:ℝ), ∀ A B : Set ℂ, |score u tests A - score u tests B| < δ →
      ∀ t ∈ D, hits u A t ↔ hits u B t := by
  have hh : ∀ᶠ n : ℕ in atTop, ∀ t ∈ D, ∃ i < n, tests i = t := by
    apply (Finset.eventually_all _).mpr
    intro t _
    obtain ⟨i,rfl⟩ := he t
    exact (eventually_gt_atTop i).mono fun _ hn => ⟨i,hn,rfl⟩
  obtain ⟨n,hn⟩ := hh.exists
  refine ⟨(1/3:ℝ)^n,by positivity,?_⟩
  intro A B h t ht
  obtain ⟨i,hi,rfl⟩ := hn t ht
  exact read_tests n h i hi

end
end HitProbability

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

open Classical

def pattern (u : ℕ → ℂ) (A : Set ℂ) (n : ℕ) (e : Motion) (F : Finset ℕ) :=
  ∀ i ∈ F, ∃ x ∈ A, dist (e x) (u i) < (1/2:ℝ)^n

def net (u : ℕ → ℂ) (R : ℝ) (n : ℕ) (D : Finset ℕ) :=
  0 ∈ D ∧ ∀ x ∈ closedBall (u 0) (R+(1/2:ℝ)^n), ∃ i ∈ D, dist x (u i) < (1/2:ℝ)^n

def biggest (u : ℕ → ℂ) (A : Set ℂ) (n : ℕ) (D F : Finset ℕ) :=
  0 ∈ F ∧ F ⊆ D ∧ hits u A (n,F) ∧
    ∀ G, 0 ∈ G → G ⊆ D → hits u A (n,G) → G.card ≤ F.card

variable {u : ℕ → ℂ} {A B : Set ℂ} {n : ℕ} {D F : Finset ℕ} {R : ℝ}

lemma get_net (hu : DenseRange u) (R : ℝ) (n : ℕ) :
    ∃ D, net u R n D := by
  let d := (1/2:ℝ)^n
  have hd : 0 < d := by unfold d; positivity
  obtain ⟨f,hf⟩ := (isCompact_closedBall (u 0) (R+d)).elim_finite_subcover
    (fun i => ball (u i) d) (fun _ => isOpen_ball)
    (fun x _ => mem_iUnion.mpr (hu.exists_dist_lt x hd))
  refine ⟨insert 0 f,Finset.mem_insert_self _ _,?_⟩
  intro x hx
  obtain ⟨i,hi,hx⟩ := mem_iUnion₂.mp (hf hx)
  exact ⟨i,Finset.mem_insert_of_mem hi,hx⟩

lemma get_biggest (hn : net u R n D) (ha : A.Nonempty) :
    ∃ F, biggest u A n D F := by
  let S := D.powerset.filter (fun G => 0 ∈ G ∧ hits u A (n,G))
  obtain ⟨x,hx⟩ := ha
  have he : hits u A (n,{0}) := by
    refine ⟨IsometryEquiv.addRight (u 0 - x),?_⟩
    intro i hi
    obtain rfl := Finset.mem_singleton.mp hi
    refine ⟨x,hx,?_⟩
    change dist (x + (u 0 - x)) (u 0) < (1/2:ℝ)^n
    rw [add_sub_cancel,dist_self]
    positivity
  have hS : S.Nonempty := ⟨{0},Finset.mem_filter.mpr
    ⟨Finset.mem_powerset.mpr (Finset.singleton_subset_iff.mpr hn.1),Finset.mem_singleton_self _,he⟩⟩
  obtain ⟨F,hF,hm⟩ := S.exists_max_image Finset.card hS
  obtain ⟨h₁,h₂,h₃⟩ := Finset.mem_filter.mp hF
  exact ⟨F,h₂,Finset.mem_powerset.mp h₁,h₃,fun G hg hg' hh =>
    hm G (Finset.mem_filter.mpr ⟨Finset.mem_powerset.mpr hg',hg,hh⟩)⟩

lemma biggest.transfer (h : biggest u A n D F) (hs : ∀ G ⊆ D, hits u A (n,G) ↔ hits u B (n,G)) :
    biggest u B n D F :=
  ⟨h.1,h.2.1,(hs F h.2.1).mp h.2.2.1,
    fun G h1 h2 h3 => h.2.2.2 G h1 h2 ((hs G h2).mpr h3)⟩

lemma biggest.cover (h : biggest u A n D F) (hn : net u R n D)
    (ha : IsCompact A) (hR : diam A ≤ R) {e : Motion} (he : pattern u A n e F)
    (x : ℂ) (hx : x ∈ A) : ∃ i ∈ F, dist (e x) (u i) < (1/2:ℝ)^n := by
  obtain ⟨z,hz,h₀⟩ := he _ h.1
  have hx' : e x ∈ closedBall (u 0) (R+(1/2:ℝ)^n) := by
    apply mem_closedBall.mpr
    refine (dist_triangle _ (e z) _).trans (add_le_add ?_ h₀.le)
    rw [e.dist_eq]
    exact (dist_le_diam_of_mem ha.isBounded hx hz).trans hR
  obtain ⟨i,hi,hh⟩ := hn.2 _ hx'
  have hg : hits u A (n,insert i F) := by
    refine ⟨e,?_⟩
    intro j hj
    rcases Finset.mem_insert.mp hj with rfl|hj
    · exact ⟨x,hx,hh⟩
    · exact he _ hj
  have hsub : insert i F ⊆ D := Finset.insert_subset hi h.2.1
  have heq := Finset.eq_of_subset_of_card_le (Finset.subset_insert i F)
    (h.2.2.2 _ (Finset.mem_insert_of_mem h.1) hsub hg)
  exact ⟨i,heq.symm ▸ Finset.mem_insert_self i F,hh⟩

end
end HitProbability

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

variable {u : ℕ → ℂ} {tests : ℕ → Test} {A B : Set ℂ} {ε R : ℝ}

def fits (A B : Set ℂ) (e : Motion) (ε : ℝ) :=
  (∀ x ∈ A, ∃ y ∈ B, dist (e x) y < ε) ∧
  (∀ y ∈ B, ∃ x ∈ A, dist (e x) y < ε)

lemma inv_dist (e : Motion) (x y : ℂ) : dist (e.symm x) y = dist x (e y) := by
  rw [← e.dist_eq (e.symm x),e.apply_symm_apply]

-- Uniform stability on *all* nonempty compact sets of bounded diameter.
-- Requiring a hit at center u(0) keeps placements inside a common window.
lemma stable (hu : DenseRange u) (he : Function.Surjective tests) (R : ℝ) (hp : 0 < ε) :
    ∃ δ > (0:ℝ), ∀ A B : Set ℂ, IsCompact A → IsCompact B → A.Nonempty →
      diam A ≤ R → diam B ≤ R → |score u tests A - score u tests B| < δ →
      ∃ e : Motion, fits A B e ε := by
  obtain ⟨n,hn⟩ := exists_pow_lt_of_lt_one (half_pos hp) (show (1/2:ℝ) < 1 by norm_num)
  obtain ⟨D,hD⟩ := get_net hu R n
  obtain ⟨δ,hδ,hs⟩ := same_finite he u (D.powerset.image (fun F => (n,F)))
  refine ⟨δ,hδ,?_⟩
  intro A B ha hb hne hR hR' h
  obtain ⟨F,hF⟩ := get_biggest hD hne
  have hG := hF.transfer (B := B) fun G hg =>
    hs A B h _ (Finset.mem_image_of_mem _ (Finset.mem_powerset.mpr hg))
  obtain ⟨e,h1⟩ := hF.2.2.1
  obtain ⟨g,h2⟩ := hG.2.2.1
  have hh (x y : ℂ) (i : ℕ) (hx : dist (e x) (u i) < (1/2:ℝ)^n)
      (hy : dist (g y) (u i) < (1/2:ℝ)^n) : dist ((e.trans g.symm) x) y < ε := by
    rw [IsometryEquiv.trans_apply,inv_dist]
    linarith [dist_triangle (e x) (u i) (g y),dist_comm (u i) (g y)]
  refine ⟨e.trans g.symm,?_,?_⟩
  · intro x hx
    obtain ⟨i,hi,hh'⟩ := hF.cover hD ha hR h1 x hx
    obtain ⟨y,hy,hy'⟩ := h2 i hi
    exact ⟨y,hy,hh x y i hh' hy'⟩
  · intro y hy
    obtain ⟨i,hi,hh'⟩ := hG.cover hD hb hR' h2 y hy
    obtain ⟨x,hx,hx'⟩ := h1 i hi
    exact ⟨x,hx,hh x y i hx' hh'⟩

-- Compactness for anchored motions. Use both the map and its inverse,
-- in the pointwise topology, so the limit retains surjectivity.
abbrev Pair := (ℂ → ℂ) × (ℂ → ℂ)
def rel (A B : Set ℂ) (ε : ℝ) : Set Pair :=
  {p | ∃ e : Motion, fits A B e ε ∧ p = ((e : ℂ → ℂ),(e.symm : ℂ → ℂ))}

lemma bounded_motions (hb : IsCompact B) (hna : A.Nonempty) :
    IsCompact (closure (rel A B 1)) := by
  obtain ⟨a,hx⟩ := hna
  obtain ⟨C,hC⟩ := hb.exists_bound_of_continuousOn (f := id) continuous_id.continuousOn
  let V := fun z : ℂ => closedBall (0:ℂ) (‖z‖ + (‖a‖ + 1 + C))
  have hk := isCompact_univ_pi (fun z => show IsCompact (V z) from isCompact_closedBall _ _)
  apply (hk.prod hk).of_isClosed_subset isClosed_closure
  apply closure_minimal _ (hk.prod hk).isClosed
  rintro p ⟨e,he,rfl⟩
  obtain ⟨y,hy,hy'⟩ := he.1 a hx
  have hc : ‖y‖ ≤ C := hC y hy
  constructor
  · intro z _
    change e z ∈ V z
    simp only [V,mem_closedBall,dist_zero_right]
    have h1 := dist_triangle (e z) (e a) y
    have h2 := dist_triangle (e z) y 0
    have h3 := dist_triangle z 0 a
    rw [e.dist_eq] at h1
    rw [dist_zero_right,dist_zero_right] at h2
    rw [dist_zero_right,dist_zero_left] at h3
    linarith
  · intro z _
    change e.symm z ∈ V z
    simp only [V,mem_closedBall,dist_zero_right]
    have h1 := dist_triangle (e.symm z) a 0
    have h2 := dist_triangle z y (e a)
    have h3 := dist_triangle z 0 y
    rw [inv_dist e z a,dist_zero_right,dist_zero_right] at h1
    rw [dist_comm y (e a)] at h2
    rw [dist_zero_right,dist_zero_left] at h3
    linarith

end
end HitProbability

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

variable {A B : Set ℂ} {p : Pair} {u : ℕ → ℂ} {tests : ℕ → Test}

lemma limit_motion (h : p ∈ closure (rel A B 1)) :
    ∃ e : Motion, p = ((e : ℂ → ℂ),(e.symm : ℂ → ℂ)) := by
  have he (x y : ℂ) : dist (p.1 x) y = dist x (p.2 y) := by
    have hs : IsClosed {q : Pair | dist (q.1 x) y = dist x (q.2 y)} :=
      isClosed_eq (by fun_prop) (by fun_prop)
    refine closure_minimal ?_ hs h
    rintro _ ⟨e,_,rfl⟩
    change dist (e x) y = dist x (e.symm y)
    rw [← e.dist_eq x (e.symm y),e.apply_symm_apply]
  have hl (x : ℂ) : p.2 (p.1 x) = x :=
    (dist_eq_zero.mp (by rw [← he,dist_self] : dist x (p.2 (p.1 x)) = 0)).symm
  have hr (y : ℂ) : p.1 (p.2 y) = y :=
    dist_eq_zero.mp (by rw [he,dist_self])
  have hi : Isometry p.1 := isometry_iff_dist_eq.mpr fun x y => by rw [he,hl]
  exact ⟨⟨⟨p.1,p.2,hl,hr⟩,hi⟩,rfl⟩

lemma close_point {φ : Pair → ℂ} (hc : Continuous φ) {K : Set ℂ} (hk : IsClosed K)
    (hp : ∀ n : ℕ, p ∈ closure (rel A B ((1/2:ℝ)^n)))
    (h : ∀ e : Motion, ∀ n : ℕ, fits A B e ((1/2:ℝ)^n) →
      ∃ x ∈ K, dist (φ ((e : ℂ → ℂ),(e.symm : ℂ → ℂ))) x < (1/2:ℝ)^n) :
    φ p ∈ K := by
  rw [← hk.closure_eq,Metric.mem_closure_iff]
  intro ε he
  obtain ⟨n,hn⟩ := exists_pow_lt_of_lt_one (half_pos he) (show (1/2:ℝ) < 1 by norm_num)
  obtain ⟨q,hq,⟨e,hf,rfl⟩⟩ := mem_closure_iff_nhds.mp (hp n)
    (φ ⁻¹' ball (φ p) (ε/2)) (hc.continuousAt.preimage_mem_nhds (ball_mem_nhds _ (half_pos he)))
  obtain ⟨x,hx,hx'⟩ := h e n hf
  let z : Pair := ((e : ℂ → ℂ),(e.symm : ℂ → ℂ))
  have hz : dist (φ z) (φ p) < ε/2 := hq
  rw [dist_comm] at hz
  exact ⟨x,hx,(dist_triangle (φ p) (φ z) x).trans_lt
    ((add_lt_add hz (hx'.trans hn)).trans_eq (add_halves ε))⟩

lemma congruent (hu : DenseRange u) (ht : Function.Surjective tests)
    (ha : IsCompact A) (hb : IsCompact B) (hna : A.Nonempty)
    (he : score u tests A = score u tests B) :
    ∃ e : Motion, e '' A = B := by
  let S := fun n : ℕ => closure (rel A B ((1/2:ℝ)^n))
  have hne (n : ℕ) : (S n).Nonempty := by
    obtain ⟨δ,hδ,hs⟩ := stable hu ht (max (diam A) (diam B))
      (show (0:ℝ) < (1/2:ℝ)^n by positivity)
    obtain ⟨e,h⟩ := hs A B ha hb hna (le_max_left _ _) (le_max_right _ _) (by simpa [he] using hδ)
    exact ⟨_,subset_closure ⟨e,h,rfl⟩⟩
  have hsub (n : ℕ) : S (n+1) ⊆ S n := by
    apply closure_mono
    have hh : (1/2:ℝ)^(n+1) ≤ (1/2:ℝ)^n := pow_le_pow_of_le_one
      (by norm_num) (by norm_num) (by omega)
    rintro _ ⟨e,h,rfl⟩
    refine ⟨e,⟨?_,?_⟩,rfl⟩
    · intro x hx
      obtain ⟨y,hy,hy'⟩ := h.1 _ hx
      exact ⟨y,hy,hy'.trans_le hh⟩
    · intro y hy
      obtain ⟨x,hx,hx'⟩ := h.2 _ hy
      exact ⟨x,hx,hx'.trans_le hh⟩
  have h0 : IsCompact (S 0) := by simpa [S] using bounded_motions hb hna
  obtain ⟨p,hp⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed S
    hsub hne h0 (fun _ => isClosed_closure)
  replace hp := mem_iInter.mp hp
  obtain ⟨e,rfl⟩ := limit_motion (by simpa [S] using hp 0 : p ∈ closure (rel A B 1))
  refine ⟨e,Subset.antisymm ?_ ?_⟩
  · rintro _ ⟨x,hx,rfl⟩
    exact close_point (φ := fun q => q.1 x) (by fun_prop) hb.isClosed hp
      (fun _ _ he' => he'.1 _ hx)
  · intro y hy
    refine ⟨e.symm y,?_,e.apply_symm_apply y⟩
    apply close_point (φ := fun q => q.2 y) (by fun_prop) ha.isClosed hp
    intro f n hf
    obtain ⟨x,hx,hx'⟩ := hf.2 _ hy
    exact ⟨x,hx,by change dist (f.symm y) x < _; rwa [inv_dist,dist_comm]⟩

end
end HitProbability

namespace HitProbability
open OMA.S_mo_409981
open Set Metric MeasureTheory Filter Topology
open scoped ENNReal
noncomputable section

variable {A B : Set ℂ}

lemma area_move (e : Motion) (h : IsCompact A) : volume (e '' A) = volume A := by
  let U : ℂ ≃ₗᵢ[ℝ] ℂ := e.toRealAffineIsometryEquiv.linearIsometryEquiv
  have he : (e : ℂ → ℂ) = (fun x : ℂ => x + e 0) ∘ U := by
    ext x : 1
    have H := e.toRealAffineIsometryEquiv.map_vadd 0 x
    change e (x + 0) = U x + e 0 at H
    rw [add_zero] at H
    exact H
  have hm : MeasurePreserving (e : ℂ → ℂ) volume volume := by
    rw [he]
    exact (measurePreserving_add_right volume (e 0)).comp U.measurePreserving
  have h1 := hm.measure_preimage (h.image e.continuous).isClosed.measurableSet.nullMeasurableSet
  rwa [preimage_image_eq _ e.injective,eq_comm] at h1

lemma regular (h : Body A) : closure (interior A) = A := by
  rw [h.2.1.closure_interior_eq_closure_of_nonempty_interior h.2.2,h.1.isClosed.closure_eq]

lemma full (h : closure (interior A) = A) (ha : IsCompact A) (hb : IsClosed B)
    (hm : volume A ≤ volume (A ∩ B)) : A ⊆ B := by
  have hc := ha.inter_right hb
  have hh : volume (A \ (A ∩ B)) = 0 := by
    rw [measure_sdiff inter_subset_left hc.isClosed.measurableSet.nullMeasurableSet hc.measure_ne_top,
      tsub_eq_zero_of_le hm]
  have hi : interior A ⊆ B := by
    intro x hx
    by_contra hn
    have hs : interior A \ B ⊆ A \ (A ∩ B) :=
      fun _ ht => ⟨interior_subset ht.1,fun ht' => ht.2 ht'.2⟩
    exact ((isOpen_interior.sdiff hb).measure_pos volume ⟨x,hx,hn⟩).not_ge
      ((measure_mono hs).trans_eq hh)
  exact h ▸ closure_minimal hi hb

lemma best (ha : Body A) (hb : Body B) (f : Motion) (hf : f '' B = A) :
    (∃ e, MaxOverlap A B e) ∧ (∀ e, MaxOverlap A B e → MinHull A B e) := by
  refine ⟨⟨f,?_⟩,?_⟩
  · intro g
    rw [hf,inter_self]
    exact measure_mono inter_subset_left
  · intro e he
    have hp := he f
    rw [hf,inter_self] at hp
    have hc := hb.1.image e.continuous
    have hr : closure (interior (e '' B)) = e '' B := by
      let E := e.toHomeomorph
      change closure (interior (E '' B)) = E '' B
      rw [← E.image_interior,← E.image_closure,regular hb]
    have hq : volume (e '' B) ≤ volume (e '' B ∩ A) := by
      rw [inter_comm,area_move e hb.1,← area_move f hb.1,hf]
      exact hp
    have heq := Subset.antisymm (full hr hc ha.1.isClosed hq) (full (regular ha) ha.1 hc.isClosed hp)
    intro g
    rw [heq,union_self,ha.2.1.convexHull_eq]
    exact measure_mono (subset_union_left.trans (subset_convexHull ℝ _))

theorem main_result : ∃ I : Set ℂ → ℝ, Quantity I ∧
    ∀ K L : Set ℂ, Body K → Body L → I K = I L →
      (∃ e, MaxOverlap K L e) ∧ (∀ e, MaxOverlap K L e → MinHull K L e) := by
  obtain ⟨u,hu⟩ := TopologicalSpace.exists_dense_seq ℂ
  obtain ⟨tests,ht⟩ := exists_surjective_nat Test
  refine ⟨score u tests,geometric u tests,?_⟩
  intro K L hK hL he
  obtain ⟨f,hf⟩ := congruent hu ht hL.1 hK.1 (hL.2.2.mono interior_subset) he.symm
  exact best hK hL f hf

end
end HitProbability

theorem OMA.solution : type_of% @OMA.S_mo_409981.main := by
  exact HitProbability.main_result

