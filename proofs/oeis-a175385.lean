import OMAStatements.S_oeis_a175385
import Mathlib

/-!
The least prime obstruction works for every integral trace T.
Over the residue field at the smallest prime p of an odd index n,
raising a root of X² - T X + 1 to the n-th power loses no information:
the roots are fixed by the square of Frobenius and n is coprime to p²-1.
Thus the n-th Dickson polynomial is injective on that field.
-/
namespace OrbitTrace

open Polynomial

private theorem pair {K : Type} [Field K] [IsAlgClosed K] (a : K) :
    ∃ x y : K, x + y = a ∧ x * y = 1 := by
  obtain ⟨x, hx⟩ := IsAlgClosed.exists_root
    (C (1 : K) * X ^ 2 + C (-a) * X + C 1)
    (by rw [degree_quadratic one_ne_zero]; decide)
  simp only [IsRoot, eval_add, eval_mul, eval_C, eval_pow, eval_X] at hx
  exact ⟨x, a-x, by ring, by linear_combination -hx⟩

private theorem same {K : Type} [Field K] {x y u v : K}
    (s : x+y = u+v) (d : x*y = 1) (e : u*v = 1) : x = u ∨ x = v := by
  have : (x-u)*(x-v) = 0 := by linear_combination x*s - d + e
  simpa [mul_eq_zero, sub_eq_zero] using this

private theorem period {K : Type} [Field K] (p : ℕ) [Fact p.Prime] [CharP K p]
    {x y : K} (d : x*y = 1) (h : (x+y)^p = x+y) :
    x ^ (p^2-1) = 1 := by
  have hp : 0 < p := (Fact.out : Nat.Prime p).pos
  rw [add_pow_char] at h
  have e : x^p*y^p = 1 := by rw [← mul_pow, d, one_pow]
  have eq : x^(p^2) = x := by
    rw [sq, pow_mul]
    rcases same h e d with r|r
    · rw [r, r]
    · rw [r] at h ⊢
      linear_combination h
  apply mul_right_cancel₀ (left_ne_zero_of_mul_eq_one d)
  rw [← pow_succ, Nat.sub_add_cancel (by exact Nat.one_le_iff_ne_zero.mpr (by positivity)), eq,
    one_mul]

private theorem raise {K : Type} [Field K] {n q : ℕ} (h : n.Coprime q)
    {x y : K} (hx : x^q = 1) (hy : y^q = 1) (e : x^n = y^n) (ny : y ≠ 0) : x = y := by
  have : (x/y)^(n.gcd q) = 1 := pow_gcd_eq_one.mpr
    ⟨by rw [div_pow, e, div_self (pow_ne_zero _ ny)], by rw [div_pow, hx, hy, one_div, inv_one]⟩
  rwa [h.gcd_eq_one, pow_one, div_eq_one_iff_eq ny] at this

theorem inject {K : Type} [Field K] [IsAlgClosed K] (p n : ℕ)
    [Fact p.Prime] [CharP K p] (h : n.Coprime (p^2-1))
    {a b : K} (ha : a^p = a) (hb : b^p = b)
    (e : (dickson 1 (1:K) n).eval a = (dickson 1 (1:K) n).eval b) : a = b := by
  obtain ⟨x,y,rfl,d⟩ := pair a
  obtain ⟨u,v,rfl,f⟩ := pair b
  rw [dickson_one_one_eval_add_inv x y d, dickson_one_one_eval_add_inv u v f] at e
  have solve {u v : K} (hu : u*v=1) (hs : (u+v)^p=u+v) (he : x^n=u^n) : x+y=u+v := by
    have nu := left_ne_zero_of_mul_eq_one hu
    have r := raise h (period p d ha) (period p hu hs) he nu
    rw [r] at d ⊢
    rw [mul_left_cancel₀ nu (d.trans hu.symm)]
  rcases same e (by rw [← mul_pow, d, one_pow]) (by rw [← mul_pow, f, one_pow]) with r|r
  · exact solve f hb r
  · rw [add_comm u v] at hb ⊢
    exact solve ((mul_comm v u).trans f) hb r

end OrbitTrace


namespace OrbitTrace
open Polynomial

noncomputable def D (n : ℕ) (a : ℤ) : ℤ := (dickson 1 (1:ℤ) n).eval a

lemma step (k : ℕ) (a : ℤ) : D (k+2) a = a * D (k+1) a - D k a := by
  simp [D, dickson_add_two]

lemma cycle (k : ℕ) : D (k+6) 1 = D k 1 := by
  simp only [step]
  ring

lemma reduction {K : Type} [Field K] (n : ℕ) (a : ℤ) :
    (dickson 1 (1:K) n).eval (a : K) = (D n a : K) := by
  simpa [map_dickson, D] using
    eval_map_apply (p := dickson 1 (1:ℤ) n) (Int.castRingHom K) a

lemma relPrime (n : ℕ) (hn : 1 < n) (ho : Odd n) :
    n.Coprime (n.minFac^2 - 1) := by
  have hp := Nat.minFac_prime (by omega : n ≠ 1)
  have h := hp.two_le
  have h₂ := Nat.coprime_two_right.mpr ho
  have hp' := hp.eq_two_or_odd.resolve_left (fun he =>
    (Nat.not_even_iff_odd.mpr ho) (even_iff_two_dvd.mpr (he ▸ Nat.minFac_dvd n)))
  have : n.minFac^2-1 = (n.minFac-1)*(2*((n.minFac+1)/2)) := by
    rw [show 2*((n.minFac+1)/2) = n.minFac+1 by omega]
    zify [show 1 ≤ n.minFac by omega, show 1 ≤ n.minFac^2 by nlinarith]
    ring
  rw [this]
  exact (Nat.coprime_of_lt_minFac (by omega) (by omega)).mul_right
    (h₂.mul_right (Nat.coprime_of_lt_minFac (by omega) (by omega)))

/-- At every odd index the smallest prime factor sees exactly the same
    congruences before and after the Dickson polynomial is applied. -/
theorem reflect (n : ℕ) (hn : 1 < n) (ho : Odd n) (a b : ℤ) :
    (n.minFac : ℤ) ∣ D n a - D n b ↔ (n.minFac : ℤ) ∣ a - b := by
  let p := n.minFac
  have : Fact p.Prime := ⟨Nat.minFac_prime (by omega)⟩
  let K := AlgebraicClosure (ZMod p)
  have fix (t : ℤ) : (t : K)^p = (t : K) := map_intCast (frobenius K p) t
  rw [← CharP.intCast_eq_zero_iff K p, ← CharP.intCast_eq_zero_iff K p,
    Int.cast_sub, Int.cast_sub, sub_eq_zero, sub_eq_zero, ← reduction, ← reduction]
  exact ⟨inject p n (relPrime n hn ho) (fix a) (fix b), fun e => by rw [e]⟩

theorem odd_test (n : ℕ) (hn : 1 < n) (ho : Odd n) (a : ℤ) :
    (n.minFac : ℤ) ∣ D n a - 1 ↔ (n.minFac : ℤ) ∣ a - 1 := by
  have per : D n 1 = D (n%6) 1 := by
    suffices ∀ k : ℕ, D (n%6+6*k) 1 = D (n%6) 1 by
      simpa only [Nat.mod_add_div] using this (n/6)
    intro k
    induction k with
    | zero => simp
    | succ k ih => rw [Nat.mul_succ, ← add_assoc, cycle, ih]
  have h : (n.minFac : ℤ) ∣ D n 1 - 1 := by
    rw [per]
    have e := Nat.odd_iff.mp ho
    rcases (show n%6 = 1 ∨ n%6 = 3 ∨ n%6 = 5 by omega) with r|r|r
    · rw [r, show D 1 1 = 1 by simp [D, dickson_one], sub_self]; exact dvd_zero _
    · have h₃ : n.minFac = 3 := by
        have l := Nat.minFac_le_of_dvd (by decide : 2 ≤ 3) (show 3 ∣ n by omega)
        have d := Nat.minFac_dvd n
        have m := (Nat.minFac_prime (by omega : n ≠ 1)).two_le
        by_contra ne
        rw [show n.minFac = 2 by omega] at d
        omega
      rw [r, h₃, show D 3 1 = -2 by rw [show (3:ℕ)=1+2 by rfl, step]; norm_num [D, dickson_two, dickson_one]]
      decide
    · rw [r, show D 5 1 = 1 by rw [show 5 = (3:ℕ)+2 by rfl, step, show (3:ℕ)+1=2+2 by rfl, step, show (3:ℕ)=1+2 by rfl, step]; norm_num [D, dickson_two, dickson_one], sub_self]; exact dvd_zero _
  rw [← reflect n hn ho a 1]
  constructor
  · intro e
    simpa using dvd_sub e h
  · intro e
    simpa using dvd_add e h

end OrbitTrace


namespace OrbitTrace
open Polynomial

/-- An even index gives a different obstruction, at 4, for any integral trace. -/
theorem even_test (n : ℕ) (he : Even n) (a : ℤ) : ¬ (4:ℤ) ∣ D n a - 1 := by
  obtain ⟨m, rfl⟩ := he
  rw [← two_mul]
  have eq : D (2*m) a = D m a ^ 2 - 2 := by
    simp only [D, dickson_one_one_mul, eval_comp, dickson_two, eval_sub, eval_pow, eval_X,
      eval_mul, eval_C]
    norm_num
  rw [eq]
  intro h
  have : ((D m a : ZMod 4)^2 - 2) - 1 = 0 := by
    simpa using (ZMod.intCast_zmod_eq_zero_iff_dvd _ 4).mpr h
  exact (by decide : ∀ x : ZMod 4, x^2 - 2 - 1 ≠ 0) _ this

end OrbitTrace

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/5209c18a9efbd5105a92de080b5c754513c53e1b/proofs/oeis-a175385.lean (via LTS Wiki)
-- The binomial sum identity through key_sum is by @schulzee.
namespace OMA.A175385

open Finset

lemma sum_Icc_eq_range {M : Type*} [AddCommMonoid M] (f : ℕ → M) (n : ℕ) :
    ∑ k ∈ Icc 1 n, f k = ∑ j ∈ range n, f (j + 1) := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_Icc_succ_top (by omega), ih, sum_range_succ]

/-- The Lucas number L(m), for m ≥ 1. -/
def luc (m : ℕ) : ℕ := Nat.fib (m + 1) + Nat.fib (m - 1)

lemma fib_sum (m : ℕ) : ∑ i ∈ range (m + 1), (m - i).choose i = Nat.fib (m + 1) := by
  rw [Nat.fib_succ_eq_sum_choose, Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
  have h := sum_range_reflect (fun k => k.choose (m - k)) (m + 1)
  rw [← h]
  apply sum_congr rfl
  intro i hi
  have := mem_range.1 hi
  have e1 : m + 1 - 1 - i = m - i := by omega
  have e2 : m - (m - i) = i := by omega
  simp only [e1, e2]

lemma sumA (n : ℕ) : ∑ i ∈ range (n + 1), (2 * n - i).choose i = Nat.fib (2 * n + 1) := by
  rw [← fib_sum (2 * n)]
  apply sum_subset (range_subset_range.2 (by omega))
  intro i hi hni
  have h1 := mem_range.1 hi
  have h2 : ¬ i < n + 1 := fun h => hni (mem_range.2 h)
  exact Nat.choose_eq_zero_of_lt (by omega)

lemma sumB (n : ℕ) (hn : 1 ≤ n) :
    ∑ j ∈ range n, (2 * n - j - 2).choose j = Nat.fib (2 * n - 1) := by
  have e : 2 * n - 1 = (2 * n - 2) + 1 := by omega
  rw [e, ← fib_sum (2 * n - 2)]
  have h : ∑ j ∈ range n, (2 * n - j - 2).choose j = ∑ j ∈ range n, (2 * n - 2 - j).choose j :=
    sum_congr rfl (fun j _ => by congr 1; omega)
  rw [h]
  apply sum_subset (range_subset_range.2 (by omega))
  intro i hi hni
  have h1 := mem_range.1 hi
  have h2 : ¬ i < n := fun h => hni (mem_range.2 h)
  exact Nat.choose_eq_zero_of_lt (by omega)

lemma key_sum (n : ℕ) (hn : 1 ≤ n) :
    (2 * n : ℚ) * ∑ i ∈ Icc 1 n, ((2 * n - i - 1).choose (i - 1) : ℚ) / (i : ℚ)
      = (luc (2 * n) : ℚ) - 1 := by
  rw [sum_Icc_eq_range, mul_sum]
  have hterm : ∀ j ∈ range n,
      (2 * n : ℚ) * (((2 * n - (j + 1) - 1).choose (j + 1 - 1) : ℚ) / ((j + 1 : ℕ) : ℚ))
        = (((2 * n - (j + 1)).choose (j + 1) : ℕ) : ℚ) + (((2 * n - j - 2).choose j : ℕ) : ℚ) := by
    intro j hj
    have hj' := mem_range.1 hj
    have e1 : 2 * n - (j + 1) - 1 = 2 * n - j - 2 := by omega
    have h := Nat.add_one_mul_choose_eq (2 * n - j - 2) j
    have e2 : 2 * n - j - 2 + 1 = 2 * n - (j + 1) := by omega
    rw [e2] at h
    rw [e1, Nat.add_sub_cancel]
    have hq : ((2 * n - (j + 1) : ℕ) : ℚ) * (((2 * n - j - 2).choose j : ℕ) : ℚ)
        = (((2 * n - (j + 1)).choose (j + 1) : ℕ) : ℚ) * ((j : ℚ) + 1) := by exact_mod_cast h
    have hc : ((2 * n - (j + 1) : ℕ) : ℚ) = 2 * n - (j + 1) := by
      rw [Nat.cast_sub (by omega)]; push_cast; ring
    rw [hc] at hq
    have hne : ((j : ℚ) + 1) ≠ 0 := by positivity
    push_cast
    field_simp
    linear_combination hq
  rw [sum_congr rfl hterm, sum_add_distrib]
  have hA := sumA n
  rw [sum_range_succ'] at hA
  have hB := sumB n hn
  have hA' : (∑ j ∈ range n, (((2 * n - (j + 1)).choose (j + 1) : ℕ) : ℚ))
      = (Nat.fib (2 * n + 1) : ℚ) - 1 := by
    have := congrArg (fun x : ℕ => (x : ℚ)) hA
    simp only [Nat.cast_add, Nat.cast_sum, Nat.sub_zero, Nat.choose_zero_right, Nat.cast_one] at this
    linarith
  have hB' : (∑ j ∈ range n, (((2 * n - j - 2).choose j : ℕ) : ℚ)) = (Nat.fib (2 * n - 1) : ℚ) := by
    have := congrArg (fun x : ℕ => (x : ℚ)) hB
    simpa only [Nat.cast_sum] using this
  rw [hA', hB']
  unfold luc
  push_cast
  ring

open OrbitTrace
private lemma shifted (k : ℕ) :
    (luc (2*(k+1)) : ℤ) = D (k+1) 3 := by
  induction k using Nat.twoStepInduction with
  | zero => norm_num [luc, D, Polynomial.dickson_one, Nat.fib_add_two]
  | one => norm_num [luc, D, Polynomial.dickson_two, Nat.fib_add_two]
  | more k h j =>
    rw [show k+2+1 = k+1+2 by omega, step, ← h, ← j]
    have form (m : ℕ) : luc (2*(m+1)) = Nat.fib (2*m+3) + Nat.fib (2*m+1) := by
      unfold luc
      rw [show 2*(m+1)+1=2*m+3 by omega, show 2*(m+1)-1=2*m+1 by omega]
    rw [form (k+2), form (k+1), form k]
    simp only [Nat.mul_add, Nat.mul_one, Nat.add_assoc, Nat.reduceMul, Nat.reduceAdd]
    simp only [Nat.fib_add_two]
    push_cast
    ring

theorem test (n : ℕ) (hn : 1 < n) : ¬ ((2*n:ℕ):ℤ) ∣ (luc (2*n) : ℤ) - 1 := by
  have eq : (luc (2*n) : ℤ) = D n 3 := by
    simpa [Nat.sub_add_cancel (show 1 ≤ n by omega)] using shifted (n-1)
  rw [eq]
  intro hd
  rcases Nat.even_or_odd n with he|ho
  · apply even_test n he 3
    apply dvd_trans _ hd
    obtain ⟨m,rfl⟩ := he
    exact ⟨m, by push_cast; ring⟩
  · have h := (odd_test n hn ho 3).mp
      (dvd_trans (Int.natCast_dvd_natCast.mpr ((Nat.minFac_dvd n).mul_left 2)) hd)
    have hp := (Nat.minFac_prime (by omega : n ≠ 1)).two_le
    have h₂ : n.minFac ∣ 2 := by exact_mod_cast (show (n.minFac : ℤ) ∣ 2 from h)
    have : n.minFac = 2 := le_antisymm (Nat.le_of_dvd (by decide) h₂) hp
    exact (Nat.not_even_iff_odd.mpr ho) (even_iff_two_dvd.mpr (this ▸ Nat.minFac_dvd n))

end OMA.A175385

open OMA.A175385 in
theorem OMA.solution : type_of% @OMA.S_oeis_a175385.main := by
  intro n hn
  rintro ⟨z,hz⟩
  have h := key_sum n (by omega)
  rw [hz] at h
  exact test n hn ⟨z, by exact_mod_cast h.symm⟩

