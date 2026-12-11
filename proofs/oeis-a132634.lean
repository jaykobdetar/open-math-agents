import OMAStatements.S_oeis_a132634

/-!
A132634. A uniform descent rules out all multiples of 24, 36 and 25.
For the other primes we only need the Frobenius action on two roots.
-/

namespace FibSquare
open Nat

/-- The first-order term in an index multiplication. The extra coordinate
lets us carry out the induction without forming a matrix or a quotient. -/
lemma linear (m k : ℕ) :
    fib (m * (k + 1)) ≡ fib m * ((k + 1) * fib (m + 1) ^ k) [MOD fib m ^ 2] ∧
    fib (m * (k + 1) + 1) ≡ fib (m + 1) ^ (k + 1) [MOD fib m] := by
  induction k with
  | zero => simp only [Nat.zero_add, mul_one, pow_zero, pow_one]; exact ⟨.refl _, .refl _⟩
  | succ k ih =>
    obtain ⟨a, b⟩ := ih
    rw [mul_add m (k + 1) 1, mul_one]
    constructor
    · cases m with
      | zero => simp
      | succ m =>
        have h : fib m ≡ fib (m + 1 + 1) [MOD fib (m + 1)] := by
          simp [fib_add_two]
        rw [← add_assoc, fib_add, pow_two]
        rw [pow_two] at a
        have c := (h.mul_left ((k+1)*fib (m+1+1)^k)).mul_left' (fib (m+1))
        rw [← mul_assoc] at c
        refine (((a.mul_right (fib m)).trans c).add (b.mul_right' (fib (m+1)))).trans ?_
        ring_nf
        exact .refl _
    · rw [fib_add, pow_succ _ (k + 1)]
      simpa using ((modEq_zero_iff_dvd.mpr (dvd_mul_left (fib m) (fib (m*(k+1))))).add
        (b.mul_right (fib (m+1))))

/-- At an index m with p-adic order e ≥ 2 in F_m, multiplication
by p raises that order by exactly one. A hypothetical multiple that
satisfies the square divisibility thus has a strictly smaller multiplier. -/
lemma descent (p : ℕ) (hp : p.Prime) (k m e u : ℕ) (hk : 0 < k)
    (hu : p.Coprime u) (he : 2 ≤ e) (hf : fib m = p ^ e * u)
    (hm : p ^ (e + 1) ∣ m ^ 2) : ¬ (m * k) ^ 2 ∣ fib (m * k) := by
  induction k using Nat.strong_induction_on generalizing m e u with
  | h k ih =>
    intro hn
    have hpm : p ^ e ∣ fib m := ⟨u, hf⟩
    have hs : p.Coprime (fib (m+1)) :=
      (fib_coprime_fib_succ m).of_dvd_left ((dvd_pow_self _ (by omega : e ≠ 0)).trans hpm)
    have step (b d : ℕ) (hb : 0 < b) (hd : d ∣ p^2) :
        p^e * d ∣ fib (m*b) ↔ d ∣ b := by
      obtain _ | b := b
      · omega
      have hdiv : p^e * d ∣ fib m ^ 2 := by
        rw [pow_two]
        exact mul_dvd_mul hpm (hd.trans ((pow_dvd_pow p he).trans hpm))
      rw [((linear m b).1.dvd_iff hdiv), hf, mul_assoc, Nat.mul_dvd_mul_iff_left
        (pow_pos hp.pos e), ((hu.pow_left 2).of_dvd_left hd).dvd_mul_left,
        (((hs.pow_right b).pow_left 2).of_dvd_left hd).dvd_mul_right]
    have hpk : p ∣ k := (step k p hk (dvd_pow_self _ two_ne_zero)).mp (by
      rw [← pow_succ]
      exact hm.trans ((pow_dvd_pow_of_dvd (dvd_mul_right m k) 2).trans hn))
    obtain ⟨t, rfl⟩ := hpk
    have ha := (step p p hp.pos (dvd_pow_self _ two_ne_zero)).mpr (dvd_refl p)
    rw [← pow_succ] at ha
    obtain ⟨v,hv⟩ := ha
    have hv' : p.Coprime v := by
      rw [hp.coprime_iff_not_dvd]
      intro h
      have h2 := (step p (p^2) hp.pos (dvd_refl _)).mp (by
        rw [hv, pow_succ p e, pow_two, ← mul_assoc]
        exact mul_dvd_mul_left _ h)
      exact (not_le_of_gt (by nlinarith [hp.two_le] : p < p^2)) (le_of_dvd hp.pos h2)
    rw [← mul_assoc] at hn
    have ht := Nat.pos_of_mul_pos_left hk
    exact ih t (by nlinarith [hp.two_le]) (m*p) (e+1) v ht hv' (by omega) hv
      (by rw [pow_succ _ (e+1), mul_pow]; exact mul_dvd_mul hm (dvd_pow_self _ two_ne_zero)) hn

/-- Frobenius either fixes both roots of X²-X-1 or interchanges them. -/
lemma period {p : ℕ} (hp : p.Prime) (h : 5 < p) :
    p ∣ fib (p-1) ∨ p ∣ fib (p+1) := by
  let _ : Fact p.Prime := ⟨hp⟩
  let K := AlgebraicClosure (ZMod p)
  have nz (n : ℕ) (hn : 0 < n) (hl : n < p) : (n : K) ≠ 0 :=
    fun he => hl.not_ge (le_of_dvd hn ((CharP.cast_eq_zero_iff K p n).mp he))
  have h2 : (2 : K) ≠ 0 := by simpa using nz 2 (by decide) (by omega)
  have h5 : (5 : K) ≠ 0 := by simpa using nz 5 (by decide) h
  obtain ⟨r,hr⟩ := IsAlgClosed.exists_pow_nat_eq (5 : K) (by decide : 0 < 2)
  let x := (1+r)/2
  let y := (1-r)/2
  have ex : 2*x = 1+r := by rw [mul_comm]; exact div_mul_cancel₀ _ h2
  have ey : 2*y = 1-r := by rw [mul_comm]; exact div_mul_cancel₀ _ h2
  have hx : x^2 = x+1 := by
    apply mul_left_cancel₀ (pow_ne_zero 2 h2)
    linear_combination (2*x-1+r)*ex + hr
  have hy : y^2 = y+1 := by
    apply mul_left_cancel₀ (pow_ne_zero 2 h2)
    linear_combination (2*y-1-r)*ey + hr
  have hxy : x + y = 1 := by apply mul_left_cancel₀ h2; linear_combination ex + ey
  have hne : x-y ≠ 0 := by
    have : x-y = r := by apply mul_left_cancel₀ h2; linear_combination ex - ey
    rw [this]
    exact fun hz => h5 (by rw [← hr, hz]; simp)
  have binet (n : ℕ) : (x-y) * (fib n : K) = x^n - y^n := by
    induction n using Nat.twoStepInduction with
    | zero => simp
    | one => simp
    | more n a b =>
      rw [fib_add_two, cast_add, mul_add, a, b, pow_add x n 2, pow_add y n 2, hx, hy]
      ring
  have test (n : ℕ) (en : x^n = y^n) : p ∣ fib n :=
    (CharP.cast_eq_zero_iff K p _).mp
      ((mul_eq_zero.mp ((binet n).trans (sub_eq_zero.mpr en))).resolve_left hne)
  have hroot : (x^p-x)*(x^p-y) = 0 := by
    have hpow : (x^p)^2 = x^p+1 := by
      rw [← pow_mul, Nat.mul_comm, pow_mul, hx, add_pow_char _ _ p, one_pow]
    linear_combination hpow - hx + (x-x^p) * hxy
  have hsum : x^p+y^p = 1 := by rw [← add_pow_char _ _ p, hxy, one_pow]
  rcases mul_eq_zero.mp hroot with hfx|hfx
  · left
    have fix (z : K) (hz : z^2 = z+1) (hf : z^p = z) : z^(p-1) = 1 := by
      have hz0 : z ≠ 0 := fun he => by simp [he] at hz
      apply mul_right_cancel₀ hz0
      rw [← pow_succ, Nat.sub_add_cancel hp.pos, hf, one_mul]
    exact test _ ((fix x hx (sub_eq_zero.mp hfx)).trans
      (fix y hy (by linear_combination hsum - hxy - hfx)).symm)
  · right
    apply test
    have hfy : y^p = x := by linear_combination hsum - hxy - hfx
    rw [pow_succ, pow_succ, sub_eq_zero.mp hfx, hfy, mul_comm]

/-- A useful transfer of divisibility down to a small index. -/
lemma transfer {a b d : ℕ} (ha : d ∣ fib a) (hb : d ∣ fib b) :
    d ∣ fib (Nat.gcd a b) := by rw [fib_gcd]; exact Nat.dvd_gcd ha hb

lemma classify (n : ℕ) (hn : 0 < n) (hs : n^2 ∣ fib n) : n = 1 ∨ n = 12 := by
  have hg : Nat.gcd n 12 = 1 ∨ Nat.gcd n 12 = 12 := by
    have hg := transfer ((pow_dvd_pow_of_dvd (Nat.gcd_dvd_left n 12) 2).trans hs)
      (show Nat.gcd n 12 ^ 2 ∣ fib 12 from
        (pow_dvd_pow_of_dvd (Nat.gcd_dvd_right n 12) 2).trans (by decide))
    have hlo := gcd_pos_of_pos_left 12 hn
    have hhi := le_of_dvd (by decide : 0 < 12) (Nat.gcd_dvd_right n 12)
    generalize Nat.gcd n 12 = d at *
    interval_cases d <;> first | decide | exact absurd hg (by decide)
  obtain ⟨k, hk⟩ := Nat.gcd_dvd_left n 12
  by_cases h1 : k = 1
  · rw [h1, mul_one] at hk
    rwa [← hk] at hg
  let p := minFac k
  have hp : p.Prime := minFac_prime h1
  have hpk : p ∣ k := minFac_dvd k
  have hpn : p ∣ n := hpk.trans ⟨Nat.gcd n 12, by rw [mul_comm]; exact hk⟩
  have forbid (m e u : ℕ) (he : 2 ≤ e) (hu : p.Coprime u)
      (hf : fib m = p ^ e * u) (hm : p ^ (e+1) ∣ m^2) : ¬m ∣ n := by
    rintro ⟨t,ht⟩
    rw [ht] at hn hs
    exact descent p hp t m e u (Nat.pos_of_mul_pos_left hn) hu he hf hm hs
  exfalso
  by_cases h23 : p ≤ 3
  · have hle := hp.two_le
    have hg12 : Nat.gcd n 12 = 12 := hg.resolve_left (fun he => by
      have hd := Nat.dvd_gcd hpn (show p ∣ 12 by rcases show p = 2 ∨ p = 3 by omega with h|h <;> rw [h] <;> decide)
      rw [he, Nat.dvd_one] at hd
      omega)
    have hd : 12 * p ∣ n := by rw [hk, hg12]; exact mul_dvd_mul_left 12 hpk
    rcases show p = 2 ∨ p = 3 by omega with h|h
    · exact forbid 24 5 1449 (by decide) (by rw [h]; decide)
        (by rw [h, fib_eq_fastFib]; decide) (by rw [h]; decide) (by rwa [h] at hd)
    · exact forbid 36 3 552976 (by decide) (by rw [h]; decide)
        (by rw [h, fib_eq_fastFib]; decide) (by rw [h]; decide) (by rwa [h] at hd)
  by_cases h5 : p = 5
  · have d : 25 ∣ fib n := by
      rw [h5] at hpn
      exact (pow_dvd_pow_of_dvd hpn 2).trans hs
    have f := transfer d (by rw [fib_eq_fastFib]; decide : 25 ∣ fib 25)
    have hle := le_of_dvd (by decide : 0 < 25) (Nat.gcd_dvd_right n 25)
    have hpos := gcd_pos_of_pos_left 25 hn
    have heq : Nat.gcd n 25 = 25 := by
      generalize Nat.gcd n 25 = g at *
      interval_cases g <;> first | rfl | exact absurd f (by rw [fib_eq_fastFib]; decide)
    exact forbid 25 2 3001 (by decide) (by rw [h5]; decide)
      (by rw [h5, fib_eq_fastFib]; decide) (by rw [h5]; decide)
      (heq ▸ Nat.gcd_dvd_left n 25)
  have h4 : p ≠ 4 := by rintro h; rw [h] at hp; exact absurd hp (by decide)
  have h6 : 5 < p := by omega
  have big (a : ℕ) (ha : p ∣ fib a) (hc : k.Coprime a) : False := by
    have hdiv : Nat.gcd n a ∣ 12 := by
      have hco := (hc.of_dvd_right (Nat.gcd_dvd_right n a)).symm
      exact (hco.dvd_of_dvd_mul_right (show Nat.gcd n a ∣ Nat.gcd n 12 * k by rw [← hk]; exact Nat.gcd_dvd_left n a)).trans (Nat.gcd_dvd_right n 12)
    have hd := (transfer ((hpn.trans (dvd_pow_self _ two_ne_zero)).trans hs) ha).trans
      (isDvdSequence_fib _ _ hdiv)
    have hh : p ∣ 2^4 * 3^2 := hd
    rcases hp.dvd_mul.mp hh with h|h
    · have := le_of_dvd (by decide : 0 < 2) (hp.dvd_of_dvd_pow h); omega
    · have := le_of_dvd (by decide : 0 < 3) (hp.dvd_of_dvd_pow h); omega
  have small (a : ℕ) (ha : 0 < a) (hl : a < p) := coprime_of_lt_minFac (n := k) ha.ne' hl
  rcases period hp h6 with h|h
  · exact big _ h (small _ (by omega) (by omega))
  · have hodd := hp.odd_of_ne_two (by omega)
    have ev : p+1 = 2*((p+1)/2) := by obtain ⟨j,hj⟩ := hodd; omega
    apply big _ h
    rw [ev]
    exact (small 2 (by decide) (by omega)).mul_right (small _ (by omega) (by omega))
end FibSquare

theorem OMA.solution : type_of% @OMA.S_oeis_a132634.main := by
  intro n hn
  unfold OMA.S_oeis_a132634.a
  rw [← Nat.dvd_iff_mod_eq_zero]
  exact ⟨FibSquare.classify n hn, by rintro (rfl|rfl) <;> decide⟩
