import FormalConjectures.ErdosProblems.«49»

/-! Fix the terms other than primes and prime squares in a strict totient chain.
The compatible prime squares have disjoint intervals of excluded primes. This
splits exact maximality into prime-square interval existence and a counting
inequality on the fixed terms and the square intervals they fully exclude. -/

namespace OMA.R_Erdos49_erdos_49_variants_primes_maximal_R2

-- The obstruction that remains even if the only composites allowed are prime squares.
def H1 : Prop := ∀ p : ℕ, p.Prime →
  ∃ q : ℕ, q.Prime ∧ (p ^ 2).totient < q ∧ q < p ^ 2

-- C contains the elements other than primes and prime squares. U is the set
-- of primes incompatible with C. T counts the compatible prime squares
-- whose nonempty exclusion intervals have already lost all their primes.
def H2 : Prop := by
  classical
  exact ∀ (N : ℕ) (C U : Finset ℕ), 2 ≤ N → C ⊆ Finset.Icc 1 N →
    (∀ c ∈ C, ¬ c.Prime ∧ ¬ ∃ p : ℕ, p.Prime ∧ c = p ^ 2) →
    StrictMonoOn Nat.totient (C : Set ℕ) →
    (∀ q, q ∈ U ↔ q ∈ N.primesLE ∧ ∃ c ∈ C,
      ¬ ((q < c → q.totient < c.totient) ∧ (c < q → c.totient < q.totient))) →
    let T := (Finset.Icc 1 N).filter fun s =>
      (∃ p : ℕ, p.Prime ∧ s = p ^ 2) ∧
      (∀ c ∈ C, (c < s → c.totient < s.totient) ∧ (s < c → s.totient < c.totient)) ∧
      (∃ q : ℕ, q.Prime ∧ s.totient < q ∧ q < s) ∧
      (∀ q : ℕ, q.Prime → s.totient < q → q < s → q ∈ U)
    C.card + T.card ≤ U.card

lemma square_separation {p r : ℕ} (hr : r.Prime) (h : p ^ 2 < r ^ 2) :
    p ^ 2 ≤ (r ^ 2).totient := by
  have hpr : p < r := by
    by_contra! he
    exact (not_lt_of_ge (Nat.pow_le_pow_left he 2)) h
  rw [Nat.totient_prime_pow_succ hr 1, pow_one, pow_two]
  exact Nat.mul_le_mul (by omega) (by omega)

lemma bound_chain (one : H1) (two : H2) {N : ℕ} (hn : 2 ≤ N)
    (A : Finset ℕ) (sub : A ⊆ Finset.Icc 1 N)
    (mono : StrictMonoOn Nat.totient (A : Set ℕ)) : A.card ≤ N.primeCounting := by
  classical
  let sq (s : ℕ) := ∃ p : ℕ, p.Prime ∧ s = p ^ 2
  let compatible (a b : ℕ) := (a < b → a.totient < b.totient) ∧
    (b < a → b.totient < a.totient)
  let C := A.filter fun c => ¬ c.Prime ∧ ¬ sq c
  let U := N.primesLE.filter fun q => ∃ c ∈ C, ¬ compatible q c
  let witness (s q : ℕ) := q.Prime ∧ s.totient < q ∧ q < s
  let T := (Finset.Icc 1 N).filter fun s => sq s ∧ (∀ c ∈ C, compatible c s) ∧
    (∃ q, witness s q) ∧ (∀ q : ℕ, q.Prime → s.totient < q → q < s → q ∈ U)
  have csub : C ⊆ A := Finset.filter_subset _ _
  have usub : U ⊆ N.primesLE := Finset.filter_subset _ _
  have compat {a b : ℕ} (ha : a ∈ A) (hb : b ∈ A) : compatible a b :=
    ⟨fun h => mono ha hb h, fun h => mono hb ha h⟩
  have counts : C.card + T.card ≤ U.card :=
    two N C U hn (csub.trans sub) (fun c hc => (Finset.mem_filter.mp hc).2)
      (fun _ ha _ hb h => mono (csub ha) (csub hb) h) (fun _ => Finset.mem_filter)
  let D := A \ (C ∪ T)
  have dsub : D ⊆ A := Finset.sdiff_subset
  have free {s : ℕ} (hs : s ∈ D) (hp : ¬ s.Prime) :
      sq s ∧ ∃ q, witness s q ∧ q ∉ U := by
    obtain ⟨ha, hnot⟩ := Finset.mem_sdiff.mp hs
    have hsq : sq s := by
      by_contra h
      exact hnot (Finset.mem_union_left T (Finset.mem_filter.mpr ⟨ha, hp, h⟩))
    refine ⟨hsq, ?_⟩
    by_contra hempty
    apply hnot
    apply Finset.mem_union_right C
    apply Finset.mem_filter.mpr
    obtain ⟨p, pp, ep⟩ := hsq
    refine ⟨sub ha, ⟨p, pp, ep⟩, fun c hc => compat (csub hc) ha, ?_, ?_⟩
    · simpa only [ep, witness] using one p pp
    · intro q pq hl hu
      by_contra hnq
      exact hempty ⟨q, ⟨pq, hl, hu⟩, hnq⟩
  let w (s : ℕ) := if h : ∃ q, witness s q ∧ q ∉ U then Classical.choose h else 0
  have spec {s : ℕ} (hs : s ∈ D) (hp : ¬ s.Prime) : witness s (w s) ∧ w s ∉ U := by
    have he := (free hs hp).2
    simpa [w, he] using Classical.choose_spec he
  have omitted {s : ℕ} (hs : s ∈ D) (hp : ¬ s.Prime) : w s ∉ A := by
    obtain ⟨⟨pq, hl, hu⟩, _⟩ := spec hs hp
    intro ha
    have h := mono ha (dsub hs) hu
    rw [Nat.totient_prime pq] at h
    omega
  let charge (s : ℕ) := if s.Prime then s else w s
  have rest : D.card ≤ (N.primesLE \ U).card := by
    apply Finset.card_le_card_of_injOn charge
    · intro s hs
      have ha := dsub hs
      have hn' := (Finset.mem_Icc.mp (sub ha)).2
      by_cases hp : s.Prime
      · simp only [charge, if_pos hp]
        apply Finset.mem_sdiff.mpr
        refine ⟨Nat.mem_primesLE.mpr ⟨hn', hp⟩, ?_⟩
        intro h
        obtain ⟨c, hc, hnc⟩ := (Finset.mem_filter.mp h).2
        exact hnc (compat ha (csub hc))
      · obtain ⟨⟨pq, _, hu⟩, hnq⟩ := spec hs hp
        simpa [charge, hp] using Finset.mem_sdiff.mpr
          (And.intro (Nat.mem_primesLE.mpr ⟨hu.le.trans hn', pq⟩) hnq)
    · intro a ha b hb eq
      by_cases pa : a.Prime <;> by_cases pb : b.Prime
      · simpa [charge, pa, pb] using eq
      · have e : a = w b := by simpa [charge, pa, pb] using eq
        exact False.elim ((omitted hb pb) (e ▸ dsub ha))
      · have e : w a = b := by simpa [charge, pa, pb] using eq
        exact False.elim ((omitted ha pa) (e.symm ▸ dsub hb))
      · have e : w a = w b := by simpa [charge, pa, pb] using eq
        obtain ⟨p, pp, ep⟩ := (free ha pa).1
        obtain ⟨r, pr, er⟩ := (free hb pb).1
        obtain ⟨⟨_, la, ua⟩, _⟩ := spec ha pa
        obtain ⟨⟨_, lb, ub⟩, _⟩ := spec hb pb
        rcases lt_trichotomy a b with h | h | h
        · have sep : a ≤ b.totient := by
            rw [ep, er]; exact square_separation pr (ep ▸ er ▸ h)
          omega
        · exact h
        · have sep : b ≤ a.totient := by
            rw [er, ep]; exact square_separation pp (ep ▸ er ▸ h)
          omega
  have split := Finset.card_sdiff_add_card_inter A (C ∪ T)
  have cap := (Finset.card_le_card (Finset.inter_subset_right : A ∩ (C ∪ T) ⊆ C ∪ T)).trans
    (Finset.card_union_le C T)
  have prime_split := Finset.card_sdiff_add_card_eq_card usub
  rw [Nat.primesLE_card_eq_primeCounting] at prime_split
  change (A \ (C ∪ T)).card ≤ _ at rest
  omega

theorem main : H1 → H2 → type_of% @Erdos49.erdos_49.variants.primes_maximal := by
  intro one two N hn
  unfold Erdos49.f
  apply le_antisymm
  · apply csSup_le'
    rintro k ⟨A, hsub, hm, rfl⟩
    exact bound_chain one two hn A hsub hm
  · apply le_csSup
    · refine ⟨N.primeCounting, ?_⟩
      rintro k ⟨A, hsub, hm, rfl⟩
      exact bound_chain one two hn A hsub hm
    · refine ⟨N.primesLE, ?_, ?_, Nat.primesLE_card_eq_primeCounting N⟩
      · intro p hp
        obtain ⟨h, prime⟩ := Nat.mem_primesLE.mp hp
        exact Finset.mem_Icc.mpr ⟨prime.one_le, h⟩
      · intro p hp q hq hlt
        have pp := (Nat.mem_primesLE.mp hp).2
        have pq := (Nat.mem_primesLE.mp hq).2
        rw [Nat.totient_prime pp, Nat.totient_prime pq]
        have := pp.two_le
        omega

end OMA.R_Erdos49_erdos_49_variants_primes_maximal_R2
