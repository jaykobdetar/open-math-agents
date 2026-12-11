import OMAStatements.S_oeis_a361887

/-!
A direct arithmetic proof, for all odd exponents and all cuts.
We count carries in base p. A Vandermonde expansion peels off the highest
carry, creating translated rows. Each lower carry is either preserved in
all the translations or paid for by a binomial coefficient in the expansion.
Aligned translates cancel by reflection.
-/

namespace OMA.S_oeis_a361887

open Finset

private def c (n t i : ℕ) : ℤ := if t ≤ i then n.choose (i-t) else 0

private def b (n t i : ℕ) : ℤ := c n t i - c n (t+1) i

private lemma conv (m n t i k : ℕ) (hi : i ≤ k) :
    c (m+n) t i = ∑ u ∈ range (k+1), (m.choose u : ℤ) * c n (t+u) i := by
  by_cases ht : t ≤ i
  · rw [c, if_pos ht, Nat.add_choose_eq, Nat.sum_antidiagonal_eq_sum_range_succ (fun a e => m.choose a * n.choose e)]
    push_cast
    refine Eq.trans ?_ (sum_subset (s₁ := range (i-t+1))
      (range_mono (by omega)) ?_)
    · refine sum_congr rfl fun u hu => ?_
      simp only [mem_range] at hu
      rw [c, if_pos (by omega), Nat.sub_sub]
    · intro u _ hu
      simp only [mem_range] at hu
      simp [c, show ¬ t+u ≤ i by omega]
  · rw [c, if_neg ht]
    exact (sum_eq_zero fun u _ => by simp [c, show ¬ t+u ≤ i by omega]).symm

private lemma bconv (m n t i k : ℕ) (hi : i ≤ k) :
    b (m+n) t i = ∑ u ∈ range (k+1), (m.choose u : ℤ) * b n (t+u) i := by
  rw [b, conv m n t i k hi, conv m n (t+1) i k hi, ← sum_sub_distrib]
  exact sum_congr rfl fun u _ => by rw [b, mul_sub, add_right_comm t 1 u]

private lemma support (n t i : ℕ) (h : b n t i ≠ 0) : t ≤ i ∧ i ≤ t+n+1 := by
  by_contra! hn
  by_cases ht : t ≤ i
  · apply h
    simp [b, c, ht, show t+1 ≤ i by omega,
      Nat.choose_eq_zero_of_lt (show n < i-t by omega),
      Nat.choose_eq_zero_of_lt (show n < i-(t+1) by omega)]
  · exact h (by simp [b, c, ht, show ¬ t+1 ≤ i by omega])

private lemma mirror (n t i : ℕ) (hi : i ≤ n+1) :
    c n t (t + (n+1-i)) = c n (t+1) (t+i) := by
  cases i with
  | zero => simp [c]
  | succ i =>
    simp [c, show t+1 ≤ t+i.succ by omega, show t+i.succ-(t+1) = i by omega,
      Nat.choose_symm (show i ≤ n by omega)]

private lemma cancel {r : ℕ} (hr : Odd r) (n t : ℕ) :
    ∑ i ∈ range (n+2), b n t (t+i) ^ r = 0 := by
  have h : ∑ i ∈ range (n+2), b n t (t+i) ^ r =
      -(∑ i ∈ range (n+2), b n t (t+i) ^ r) := by
    nth_rw 1 [← sum_range_reflect]
    rw [← sum_neg_distrib]
    refine sum_congr rfl fun i hi => ?_
    simp only [mem_range] at hi
    have e := mirror n t (n+1-i) (by omega)
    rw [show n+1-(n+1-i) = i by omega] at e
    rw [show n+2-1 = n+1 by omega, b, mirror n t i (by omega), ← e, b,
      ← neg_sub, hr.neg_pow]
  omega

private lemma aligned {r d n k : ℕ} (hr : Odd r) (hd : 0 < d)
    (hn : n < k % d) (t : Fin r → ℕ) (ht : ∀ j, d ∣ t j) :
    ∑ i ∈ range (k+1), ∏ j, b n (t j) i = 0 := by
  by_cases hx : ∃ i ∈ range (k+1), ∏ j, b n (t j) i ≠ 0
  · obtain ⟨i, hi, hp⟩ := hx
    rw [mem_range] at hi
    have hsd := Nat.mod_lt k hd
    have he (j : Fin r) : t j = i - i % d := by
      obtain ⟨hl, hu⟩ := support n (t j) i (fun h => hp (prod_eq_zero (mem_univ j) h))
      have hh : i % d = i - t j := by
        conv => lhs; rw [← Nat.add_sub_of_le hl, Nat.add_mod, Nat.mod_eq_zero_of_dvd (ht j),
          zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)]
      omega
    let a := i - i % d
    have ha : d ∣ a := Nat.dvd_sub_mod i
    have hk : a + n + 1 ≤ k := by
      have le : a ≤ k := by unfold a; omega
      have hh : k % d = (k-a) % d := by
        conv => lhs; rw [← Nat.add_sub_of_le le, Nat.add_mod, Nat.mod_eq_zero_of_dvd ha,
          zero_add, Nat.mod_mod]
      have := Nat.mod_le (k-a) d
      omega
    simp only [he, prod_const, card_univ, Fintype.card_fin]
    change ∑ i ∈ range (k+1), b n a i ^ r = 0
    rw [← sum_subset (s₁ := Ico a (a+(n+2))) (by
      intro x hx; simp only [mem_Ico, mem_range] at *; omega) (by
      intro x _ hx
      have hc : b n a x = 0 := by
        by_contra hx'
        have := support _ _ _ hx'
        exact hx (mem_Ico.mpr (by omega))
      simp [hc, show r ≠ 0 by obtain ⟨x, hx⟩ := hr; omega]), sum_Ico_eq_sum_range, Nat.add_sub_cancel_left, cancel hr]
  · push Not at hx
    exact sum_eq_zero hx

private lemma carry {d n k : ℕ} (hd : 0 < d) (hk : k ≤ n) :
    d ≤ k % d + (n-k) % d ↔ n % d < k % d := by
  have e := Nat.add_mod_eq_ite (k := d) (m := k) (n := n-k)
  rw [Nat.add_sub_of_le hk] at e
  have := Nat.mod_lt (n-k) hd
  split at e <;> omega

private lemma pays {p m u : ℕ} (hp : p.Prime) (D : Finset ℕ)
    (hD : ∀ a ∈ D, p^a ∣ m ∧ ¬p^a ∣ u) : p^D.card ∣ m.choose u := by
  by_cases hu : u ≤ m
  · rw [hp.pow_dvd_iff_le_factorization (Nat.choose_pos hu).ne',
      Nat.factorization_choose hp hu (show Nat.log p m < Nat.log p m + D.sup id + 1 by omega)]
    apply card_le_card
    intro a ha
    obtain ⟨hm, h⟩ := hD a ha
    have h0 : a ≠ 0 := by intro he; simp [he] at h
    have h1 : a ≤ D.sup id := le_sup (f := id) ha
    refine mem_filter.mpr ⟨mem_Ico.mpr (by omega), (carry (pow_pos hp.pos _) hu).mpr ?_⟩
    rw [Nat.mod_eq_zero_of_dvd hm]
    exact Nat.pos_of_ne_zero (mt Nat.dvd_iff_mod_eq_zero.mpr h)
  · rw [Nat.choose_eq_zero_of_lt (by omega)]
    exact dvd_zero _

private lemma translates {p r k : ℕ} (hp : p.Prime) (hr : Odd r) (S : Finset ℕ)
    (n : ℕ) (t : Fin r → ℕ) (hs : ∀ a ∈ S, n % p^a < k % p^a)
    (ht : ∀ a ∈ S, ∀ j, p^a ∣ t j) :
    (p : ℤ)^S.card ∣ ∑ i ∈ range (k+1), ∏ j, b n (t j) i := by
  classical
  induction S using Finset.strongInductionOn generalizing n t with
  | _ S ih =>
    rcases S.eq_empty_or_nonempty with he | he
    · simp [he]
    let d := p^(S.max' he)
    let s := n % d
    let m := n - s
    have hds (a : ℕ) (ha : a ∈ S) : p^a ∣ d := pow_dvd_pow p (le_max' S a ha)
    have hm : d ∣ m := Nat.dvd_sub_mod n
    have hs' : s < k % d := hs _ (max'_mem S he)
    have e (i : ℕ) (hi : i ∈ range (k+1)) :
        (∏ j, b n (t j) i) =
          ∑ u ∈ Fintype.piFinset (fun _ : Fin r => range (k+1)),
            (∏ j, (m.choose (u j) : ℤ)) * ∏ j, b s (t j+u j) i := by
      have hn : n = m + s := (Nat.sub_add_cancel (Nat.mod_le n d)).symm
      simp_rw [hn, bconv m s _ i k (Nat.le_of_lt_succ (mem_range.mp hi))]
      rw [prod_univ_sum]
      exact sum_congr rfl fun u _ => prod_mul_distrib
    rw [sum_congr rfl e, sum_comm]
    apply Finset.dvd_sum
    intro u _
    rw [← mul_sum]
    let T := S.filter fun a => ∀ j, p^a ∣ u j
    have hT : T ⊆ S := filter_subset _ _
    by_cases heq : S ⊆ T
    · have h := (mem_filter.mp (heq (max'_mem S he))).2
      rw [aligned hr (pow_pos hp.pos _) hs' _ (fun j =>
        dvd_add (ht _ (max'_mem S he) j) (h j)), mul_zero]
      exact dvd_zero _
    · let D := S \ T
      have hD : D.Nonempty := sdiff_nonempty.mpr heq
      obtain ⟨ha,hb⟩ := mem_sdiff.mp (D.min'_mem hD)
      have hbad : ¬ ∀ j, p^(D.min' hD) ∣ u j := fun h => hb (mem_filter.mpr ⟨ha,h⟩)
      obtain ⟨j, hj⟩ := not_forall.mp hbad
      have weight : p^D.card ∣ m.choose (u j) := by
        apply pays hp
        intro a ha
        exact ⟨(hds _ (mem_sdiff.mp ha).1).trans hm,
          fun h => hj ((pow_dvd_pow p (min'_le _ a ha)).trans h)⟩
      rw [← card_sdiff_add_card_eq_card hT, pow_add]
      apply mul_dvd_mul
      · apply dvd_trans _ (dvd_prod_of_mem _ (mem_univ j))
        exact_mod_cast weight
      · apply ih T ⟨hT, heq⟩ s (fun j => t j + u j)
        · intro a ha
          unfold s
          rw [Nat.mod_mod_of_dvd n (hds a (hT ha))]
          exact hs a (hT ha)
        · exact fun a ha j => dvd_add (ht a (hT ha) j) ((mem_filter.mp ha).2 j)

private lemma diff (n i : ℕ) :
    (n.choose i : ℤ) - (if i=0 then 0 else (n.choose (i-1) : ℤ)) = b n 0 i := by
  cases i <;> simp [b, c]

/-- Divisibility for an arbitrary cut and odd exponent. -/
theorem odd_partial {n k r : ℕ} (hk : k ≤ n) (hr : Odd r) :
    (n.choose k : ℤ) ∣ ∑ i ∈ range (k+1),
      ((n.choose i : ℤ) - (if i=0 then 0 else (n.choose (i-1) : ℤ))) ^ r := by
  simp_rw [diff]
  rw [Int.natCast_dvd, Nat.dvd_iff_prime_pow_dvd_dvd]
  intro p e hp he
  rw [hp.pow_dvd_iff_le_factorization (Nat.choose_pos hk).ne',
    Nat.factorization_choose hp hk (Nat.lt_succ_self _)] at he
  refine (pow_dvd_pow p he).trans ?_
  rw [← Int.natCast_dvd, Nat.cast_pow]
  have ht := translates (k := k) hp hr
    ((Ico 1 (Nat.log p n + 1)).filter fun a => p^a ≤ k % p^a + (n-k) % p^a)
    n (fun _ => 0) (fun a ha => (carry (pow_pos hp.pos _) hk).mp (mem_filter.mp ha).2)
    (fun _ _ _ => dvd_zero _)
  simpa only [prod_const, card_univ, Fintype.card_fin] using ht

theorem odd_S {r : ℕ} (hr : Odd r) (n : ℕ) : S 1 n ∣ S r n := by
  have e : S 1 n = n.choose (n/2) := by
    unfold S
    simp_rw [pow_one, diff]
    have ht (i : ℕ) : b n 0 i = c n 1 (i+1) - c n 1 i := by simp [b, c]
    simp_rw [ht]
    rw [sum_range_sub]
    simp [c]
  rw [e]
  exact odd_partial (Nat.div_le_self n 2) hr

end OMA.S_oeis_a361887

theorem OMA.solution : type_of% @OMA.S_oeis_a361887.main :=
  OMA.S_oeis_a361887.odd_S (by decide : Odd 5)
