import FormalConjectures.ErdosProblems.«49»

/-! A minimal obstruction is a singleton with no prime witness or a composite
chain with exactly one missing witness. The latter has a prescribed prime
between each consecutive pair of witness interval endpoints. -/

namespace OMA.R_Erdos49_erdos_49_variants_primes_maximal_R3

-- Every singleton composite has a witness prime strictly between its endpoints.
def H1 : Prop := ∀ n : ℕ, 2 < n → ¬ n.Prime →
  n.totient.primeCounting < n.primeCounting

-- Exclude the exact ordered prime counts forced by a minimal nonsingleton failure.
def H2 : Prop := by
  classical
  exact ∀ (C : Finset ℕ) (l b : ℕ), 2 ≤ C.card → l ∈ C → b ∈ C →
    (∀ n ∈ C, 2 < n ∧ ¬ n.Prime ∧ l ≤ n ∧ n ≤ b) →
    StrictMonoOn Nat.totient (C : Set ℕ) →
    ¬ (b.primeCounting + 1 = l.totient.primeCounting + C.card ∧
      ∀ c ∈ C, ∀ d ∈ C, c < d → (∀ z ∈ C, c < z → d ≤ z) →
        let i := (C.filter (· ≤ c)).card
        d.totient.primeCounting < l.totient.primeCounting + i ∧
          l.totient.primeCounting + i ≤ c.primeCounting)

lemma local_budget (one : H1) (two : H2) (C : Finset ℕ) :
    ∀ a b : ℕ, 2 ≤ a → a ≤ b →
    (∀ n ∈ C, a < n ∧ n ≤ b ∧ ¬n.Prime ∧ a ≤ n.totient) →
    StrictMonoOn Nat.totient (C : Set ℕ) → a.primeCounting + C.card ≤ b.primeCounting := by
  classical
  induction C using Finset.strongInductionOn with
  | _ C ih =>
    intro a b ha hab mem mono
    by_cases empty : C = ∅
    · simpa [empty] using Nat.monotone_primeCounting hab
    have ne := Finset.nonempty_iff_ne_empty.mpr empty
    let l := C.min' ne
    let u := C.max' ne
    have hl : l ∈ C := C.min'_mem ne
    have hu : u ∈ C := C.max'_mem ne
    have lower (n) (hn : n ∈ C) := C.min'_le n hn
    have upper (n) (hn : n ∈ C) := C.le_max' n hn
    have ltself (n) (hn : n ∈ C) : n.totient < n :=
      Nat.totient_lt n (by obtain h := (mem n hn).1; omega)
    have start := (mem l hl).2.2.2
    have finish := (mem u hu).2.1
    have pa := Nat.monotone_primeCounting start
    have pb := Nat.monotone_primeCounting finish
    suffices enough : l.totient.primeCounting + C.card ≤ u.primeCounting by omega
    by_cases short : C.card < 2
    · have h₁ := Finset.card_pos.mpr ne
      have eq : l = u := by
        by_contra diff
        have z := Finset.card_le_card (show ({l,u} : Finset ℕ) ⊆ C by
          intro n h
          simp only [Finset.mem_insert,Finset.mem_singleton] at h
          exact h.elim (fun e => e ▸ hl) (fun e => e ▸ hu))
        simp [diff] at z
        omega
      have h := one l (by have := (mem l hl).1; omega) (mem l hl).2.2.1
      rw [← eq]
      omega
    by_contra! deficient
    have ll : 2 ≤ l.totient := ha.trans start
    have bounds (n) (hn : n ∈ C) : l.totient ≤ n.totient :=
      mono.monotoneOn hl hn (lower n hn)
    have ht : l.totient ≤ u := (bounds u hu).trans (ltself u hu).le
    have almost := ih (C.erase u) (Finset.erase_ssubset hu) l.totient u ll ht
      (fun n hn => by
        have hc := Finset.mem_of_mem_erase hn
        exact ⟨(bounds n hc).trans_lt (ltself n hc), upper n hc, (mem n hc).2.2.1, bounds n hc⟩)
      (fun _ hx _ hy hlt => mono (Finset.mem_of_mem_erase hx) (Finset.mem_of_mem_erase hy) hlt)
    have card := Finset.card_erase_add_one hu
    have ends : u.primeCounting + 1 = l.totient.primeCounting + C.card := by omega
    apply two C l u (by omega) hl hu (fun n hn =>
      ⟨by have := (mem n hn).1; omega, (mem n hn).2.2.1, lower n hn, upper n hn⟩) mono
    refine ⟨ends, ?_⟩
    intro c hc d hd cd next
    let P := C.filter (· ≤ c)
    let S := C.filter (fun n => ¬ n ≤ c)
    have leftSmall : P ⊂ C := Finset.filter_ssubset.mpr ⟨d,hd,by omega⟩
    have rightSmall : S ⊂ C := Finset.filter_ssubset.mpr ⟨c,hc,by simp⟩
    have pc {n} (h : n ∈ P) := Finset.mem_filter.mp h
    have sc {n} (h : n ∈ S) := Finset.mem_filter.mp h
    have left := ih P leftSmall l.totient c ll ((bounds c hc).trans (ltself c hc).le)
      (fun n hn =>
        ⟨(bounds n (pc hn).1).trans_lt (ltself n (pc hn).1), (pc hn).2,
         (mem n (pc hn).1).2.2.1, bounds n (pc hn).1⟩)
      (fun _ hx _ hy hlt => mono (pc hx).1 (pc hy).1 hlt)
    have right := ih S rightSmall d.totient u (ll.trans (bounds d hd))
      ((ltself d hd).le.trans (upper d hd))
      (fun n hn => by
        have h := (sc hn).1
        have z := mono.monotoneOn hd h (next n h (lt_of_not_ge (sc hn).2))
        exact ⟨z.trans_lt (ltself n h), upper n h, (mem n h).2.2.1, z⟩)
      (fun _ hx _ hy hlt => mono (sc hx).1 (sc hy).1 hlt)
    have count : P.card + S.card = C.card := C.card_filter_add_card_filter_not (· ≤ c)
    exact ⟨by change d.totient.primeCounting < l.totient.primeCounting + P.card; omega, left⟩

private theorem small_prefix {A : Finset ℕ} (hA : A ⊆ Finset.Icc 1 2)
    (hm : StrictMonoOn Nat.totient (A : Set ℕ)) : A.card ≤ (2 : ℕ).primeCounting := by
  have neither : 1 ∈ A → 2 ∉ A := by
    intro h₁ h₂
    have h := hm h₁ h₂ (by decide : 1 < 2)
    exact (by decide : ¬ (1 : ℕ).totient < (2 : ℕ).totient) h
  have hc : A.card ≤ 1 := by
    by_cases h : 1 ∈ A
    · have hs : A ⊆ {1} := by
        intro n hn
        obtain ⟨hl, hu⟩ := Finset.mem_Icc.mp (hA hn)
        have : n ≠ 2 := fun e => neither h (e ▸ hn)
        simp only [Finset.mem_singleton]
        omega
      simpa using Finset.card_le_card hs
    · have hs : A ⊆ {2} := by
        intro n hn
        obtain ⟨hl, hu⟩ := Finset.mem_Icc.mp (hA hn)
        have : n ≠ 1 := fun e => h (e ▸ hn)
        simp only [Finset.mem_singleton]
        omega
      simpa using Finset.card_le_card hs
  exact hc.trans (by decide)

private theorem prime_step {p : ℕ} (hp : p.Prime) :
    (p-1).primeCounting + 1 = p.primeCounting := by
  obtain ⟨r,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hp.ne_zero
  simp only [Nat.succ_sub_one]
  rw [← Nat.primesLE_card_eq_primeCounting, Nat.succ_eq_add_one,
    ← Nat.primesLE_card_eq_primeCounting (r+1), Nat.primesLE_succ, if_pos hp,
    Finset.card_insert_of_notMem (Nat.notMem_primesLE r)]

lemma prefix_bound (one : H1) (two : H2) :
    ∀ N, 2 ≤ N → ∀ A : Finset ℕ, A ⊆ Finset.Icc 1 N →
      StrictMonoOn Nat.totient (A : Set ℕ) → A.card ≤ N.primeCounting := by
  classical
  intro N
  induction N using Nat.strong_induction_on with
  | h N ih =>
    intro hN A sub mono
    let P := insert 2 (A.filter Nat.Prime)
    have twoMem : 2 ∈ P := Finset.mem_insert_self _ _
    let p := P.max' ⟨2,twoMem⟩
    have hp2 : 2 ≤ p := P.le_max' _ twoMem
    have hp : p = 2 ∨ p ∈ A ∧ p.Prime := by
      simpa only [p,P,Finset.mem_insert,Finset.mem_filter] using P.max'_mem ⟨2,twoMem⟩
    have hpb : p ≤ N := hp.elim (fun e => e ▸ hN) (fun h => (Finset.mem_Icc.mp (sub h.1)).2)
    let B := A.filter (· ≤ p)
    let C := A.filter fun n => ¬ n ≤ p
    have hB {n} (hn : n ∈ B) := Finset.mem_filter.mp hn
    have hC {n} (hn : n ∈ C) := Finset.mem_filter.mp hn
    have bsub : B ⊆ Finset.Icc 1 p := fun n hn =>
      Finset.mem_Icc.mpr ⟨(Finset.mem_Icc.mp (sub (hB hn).1)).1, (hB hn).2⟩
    have bmono : StrictMonoOn Nat.totient (B : Set ℕ) :=
      fun _ hx _ hy hlt => mono (hB hx).1 (hB hy).1 hlt
    have prefixCount : B.card ≤ p.primeCounting := by
      by_cases e : p = 2
      · rw [e] at bsub ⊢
        exact small_prefix bsub bmono
      · obtain ⟨pa, pp⟩ := hp.resolve_left e
        have mem : p ∈ B := Finset.mem_filter.mpr ⟨pa,le_rfl⟩
        have smaller : B.erase p ⊆ Finset.Icc 1 (p-1) := by
          intro n hn
          obtain ⟨hne, hb⟩ := Finset.mem_erase.mp hn
          obtain ⟨hl,hu⟩ := Finset.mem_Icc.mp (bsub hb)
          exact Finset.mem_Icc.mpr ⟨hl, by omega⟩
        have h := ih (p-1) (by omega) (by omega) _ smaller
          (fun _ hx _ hy hlt => bmono (Finset.mem_of_mem_erase hx) (Finset.mem_of_mem_erase hy) hlt)
        have c := Finset.card_erase_add_one mem
        have step := prime_step pp
        omega
    have suffix : p.primeCounting + C.card ≤ N.primeCounting := by
      apply local_budget one two C p N hp2 hpb
      · intro n hn
        obtain ⟨na,hgt⟩ := hC hn
        have np : ¬ n.Prime := by
          intro prime
          exact hgt (P.le_max' _ (Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨na,prime⟩)))
        refine ⟨by omega, (Finset.mem_Icc.mp (sub na)).2,np,?_⟩
        rcases hp with e | ⟨hpa, pp⟩
        · have pos := Nat.totient_pos.mpr (show 0 < n by omega)
          by_contra! hlt
          have := Nat.totient_eq_one_iff.mp (show n.totient = 1 by omega)
          omega
        · have hm := mono hpa na (show p < n by omega)
          rw [Nat.totient_prime pp] at hm
          omega
      · exact fun _ hx _ hy hlt => mono (hC hx).1 (hC hy).1 hlt
    have count : B.card + C.card = A.card := A.card_filter_add_card_filter_not (· ≤ p)
    omega

private theorem sizes_bdd (N : ℕ) : BddAbove
    {k | ∃ A : Finset ℕ, A ⊆ Finset.Icc 1 N ∧ StrictMonoOn Nat.totient (A : Set ℕ) ∧ A.card = k} := by
  refine ⟨(Finset.Icc 1 N).card, ?_⟩
  rintro _ ⟨A,sub,_,rfl⟩
  exact Finset.card_le_card sub

theorem main : H1 → H2 → type_of% @Erdos49.erdos_49.variants.primes_maximal := by
    intro one two N hN
    change sSup _ = N.primeCounting
    apply le_antisymm
    · apply csSup_le'
      rintro _ ⟨A,hA,hmono,rfl⟩
      exact prefix_bound one two N hN A hA hmono
    · apply le_csSup (sizes_bdd N)
      refine ⟨N.primesLE, ?_, ?_, Nat.primesLE_card_eq_primeCounting N⟩
      · intro p h
        obtain ⟨le,prime⟩ := Nat.mem_primesLE.mp h
        exact Finset.mem_Icc.mpr ⟨prime.one_le,le⟩
      · intro p hp q hq hlt
        have pp := (Nat.mem_primesLE.mp hp).2
        have pq := (Nat.mem_primesLE.mp hq).2
        rw [Nat.totient_prime pp,Nat.totient_prime pq]
        have := pp.two_le
        omega


end OMA.R_Erdos49_erdos_49_variants_primes_maximal_R3
