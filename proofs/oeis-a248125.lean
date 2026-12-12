import OMAStatements.S_oeis_a248125

/-!
# A248125. A small sum modulus for two central binomial coefficients

Credit: @jaykobdetar. Conjecture by Zhi-Wei Sun.
Write the modulus as 2pq. The two odd primes can be chosen so that
doubling either index incurs carries at both p² and q². To supply the
primes, we use explicit finite linear combinations of log factorials.
Their pointwise weights and analytic constants are checked below.

The idea of separating the small exceptions appears in LTS note
1876191 by @perturbedmuffin. The full existence and strict inequalities
are proved together here.
-/

namespace SunModulus

open Real Finset ArithmeticFunction

/- The identities and log factorial estimates through T_div_le are
   from the Nagura development by @TheLittleOne1234. -/
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/c222c2e6059b7489cb6a4632beb43a73ba3f210b/proofs/oeis-a102237.R1.H2.lean#L22-L78 (via LTS Wiki)
/-- `T N = log N!`. -/
noncomputable def T (N : ℕ) : ℝ := Real.log (N.factorial : ℝ)

/-- `S N = ψ(N) = ∑_{0 < n ≤ N} Λ n`. -/
noncomputable def S (N : ℕ) : ℝ := ∑ n ∈ Ioc 0 N, Λ n

theorem psi_nat (N : ℕ) : Chebyshev.psi N = S N := by
  simp [Chebyshev.psi, S]

theorem S_nonneg (N : ℕ) : 0 ≤ S N :=
  Finset.sum_nonneg fun _ _ => vonMangoldt_nonneg

theorem divisors_eq_filter (m : ℕ) (hm : m ≠ 0) :
    m.divisors = (Ioc 0 m).filter (· ∣ m) := by
  ext d
  simp only [Nat.mem_divisors, Finset.mem_filter, Finset.mem_Ioc]
  constructor
  · rintro ⟨h, -⟩
    exact ⟨⟨Nat.pos_of_dvd_of_pos h (Nat.pos_of_ne_zero hm), Nat.le_of_dvd (Nat.pos_of_ne_zero hm) h⟩, h⟩
  · rintro ⟨-, h⟩
    exact ⟨h, hm⟩

/-- Chebyshev's identity: `log N! = ∑_{n ≤ N} Λ(n) ⌊N/n⌋`. -/
theorem T_eq (N : ℕ) : T N = ∑ n ∈ Ioc 0 N, Λ n * ((N / n : ℕ) : ℝ) := by
  induction N with
  | zero => simp [T]
  | succ N ih =>
    have h1 : T (N + 1) = Real.log ((N + 1 : ℕ) : ℝ) + T N := by
      simp only [T, Nat.factorial_succ, Nat.cast_mul]
      rw [Real.log_mul (by positivity) (by positivity)]
    have h2 : ∀ n ∈ Ioc 0 (N + 1), Λ n * (((N + 1) / n : ℕ) : ℝ)
        = Λ n * ((N / n : ℕ) : ℝ) + (if n ∣ N + 1 then Λ n else 0) := by
      intro n _
      rw [Nat.succ_div]
      split_ifs <;> push_cast <;> ring
    rw [h1, ih, Finset.sum_congr rfl h2, Finset.sum_add_distrib, ← Finset.sum_filter,
      ← divisors_eq_filter (N + 1) (Nat.succ_ne_zero N), ArithmeticFunction.vonMangoldt_sum,
      Finset.sum_Ioc_succ_top (Nat.zero_le N), Nat.div_eq_of_lt (Nat.lt_succ_self N)]
    simp only [Nat.cast_zero, mul_zero, add_zero]
    ring

theorem T_div (N d : ℕ) (_hd : 0 < d) :
    T (N / d) = ∑ n ∈ Ioc 0 N, Λ n * (((N / n) / d : ℕ) : ℝ) := by
  rw [T_eq]
  have hc : ∀ n, (N / d) / n = (N / n) / d := by
    intro n; rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, Nat.mul_comm]
  simp_rw [hc]
  apply Finset.sum_subset
  · intro n hn
    simp only [Finset.mem_Ioc] at hn ⊢
    exact ⟨hn.1, le_trans hn.2 (Nat.div_le_self N d)⟩
  · intro n hn hn'
    simp only [Finset.mem_Ioc, not_and, not_le] at hn hn'
    have : N / d < n := hn' hn.1
    rw [← hc, Nat.div_eq_of_lt this]
    simp

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/c222c2e6059b7489cb6a4632beb43a73ba3f210b/proofs/oeis-a102237.R1.H2.lean#L166-L250 (via LTS Wiki)
/-- `g y = y log y - y`. -/
noncomputable def g (y : ℝ) : ℝ := y * Real.log y - y

/-- Tangent-line inequality for the convex function `g`. -/
theorem g_tangent {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) : g a + Real.log a * (b - a) ≤ g b := by
  unfold g
  rcases hb.eq_or_lt with rfl | hb
  · simp; nlinarith [Real.log_le_sub_one_of_pos ha]
  · have h := Real.one_sub_inv_le_log_of_pos (div_pos hb ha)
    rw [Real.log_div hb.ne' ha.ne', inv_div] at h
    have h2 : b * (1 - a / b) = b - a := by field_simp
    have h3 : b * (1 - a / b) ≤ b * (Real.log b - Real.log a) := mul_le_mul_of_nonneg_left h hb.le
    nlinarith

theorem g_ge_neg_one (y : ℝ) (hy : 0 ≤ y) : -1 ≤ g y := by
  have := g_tangent (a := 1) one_pos hy
  simp [g] at this ⊢; linarith

theorem T_zero : T 0 = 0 := by simp [T]

theorem T_ge (M : ℕ) : g M ≤ T M := by
  rcases Nat.eq_zero_or_pos M with rfl | hM
  · simp [g, T]
  · have h := Stirling.le_log_factorial_stirling (Nat.pos_iff_ne_zero.mp hM)
    have h1 : 0 ≤ Real.log (M : ℝ) := Real.log_nonneg (by exact_mod_cast hM)
    have h2 : 0 ≤ Real.log (2 * π) := Real.log_nonneg (by nlinarith [Real.two_le_pi])
    unfold g T; linarith

theorem T_le (M : ℕ) (hM : 1 ≤ M) : T M ≤ g M + Real.log M / 2 + 1 := by
  obtain ⟨k, rfl⟩ : ∃ k, M = k + 1 := ⟨M - 1, by omega⟩
  have h := Stirling.log_stirlingSeq'_antitone (Nat.zero_le k)
  simp only [Function.comp, Nat.succ_eq_add_one, zero_add, Stirling.stirlingSeq_one] at h
  rw [Stirling.log_stirlingSeq_formula, Real.log_div (Real.exp_pos 1).ne' (by positivity),
    Real.log_exp, Real.log_sqrt (by norm_num)] at h
  have hk : (0 : ℝ) < (k + 1 : ℕ) := by positivity
  rw [Real.log_mul (by norm_num) hk.ne', Real.log_div hk.ne' (Real.exp_pos 1).ne', Real.log_exp] at h
  unfold g T
  push_cast at h ⊢
  linarith

theorem log_nat_mono {m N : ℕ} (h : m ≤ N) : Real.log m ≤ Real.log N := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp only [Nat.cast_zero, Real.log_zero]
    exact Real.log_natCast_nonneg N
  · exact Real.log_le_log (by exact_mod_cast hm) (by exact_mod_cast h)

theorem T_div_ge (N d : ℕ) (hN : 1 ≤ N) (hd : 1 ≤ d) :
    g ((N : ℝ) / d) - Real.log N ≤ T (N / d) := by
  set y : ℝ := (N : ℝ) / d with hy
  have hy0 : 0 < y := by rw [hy]; positivity
  have hyN : y ≤ N := by
    rw [hy]; exact div_le_self (by positivity) (by exact_mod_cast hd)
  have hMle : ((N / d : ℕ) : ℝ) ≤ y := Nat.cast_div_le
  have hMge : y - 1 < ((N / d : ℕ) : ℝ) := by
    have := Nat.sub_one_lt_floor y
    rwa [hy, Nat.floor_div_eq_div] at this
  have ht := g_tangent hy0 (Nat.cast_nonneg (N / d))
  have hlogN : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  have key : -Real.log N ≤ Real.log y * (((N / d : ℕ) : ℝ) - y) := by
    rcases le_or_gt 1 y with h1 | h1
    · have hl : 0 ≤ Real.log y := Real.log_nonneg h1
      have hl2 : Real.log y ≤ Real.log N := Real.log_le_log hy0 hyN
      nlinarith
    · have hl : Real.log y < 0 := Real.log_neg hy0 h1
      nlinarith
  have := T_ge (N / d)
  linarith

theorem T_div_le (N d : ℕ) (hN : 1 ≤ N) (hd : 1 ≤ d) :
    T (N / d) ≤ g ((N : ℝ) / d) + Real.log N / 2 + 1 := by
  set y : ℝ := (N : ℝ) / d with hy
  have hy0 : 0 < y := by rw [hy]; positivity
  have hMle : ((N / d : ℕ) : ℝ) ≤ y := Nat.cast_div_le
  have hlogN : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  rcases Nat.eq_zero_or_pos (N / d) with h0 | hpos
  · rw [h0, T_zero]
    have := g_ge_neg_one y hy0.le
    linarith
  · have hM : (0 : ℝ) < ((N / d : ℕ) : ℝ) := by exact_mod_cast hpos
    have ht := g_tangent hM hy0.le
    have hl : 0 ≤ Real.log ((N / d : ℕ) : ℝ) := Real.log_nonneg (by exact_mod_cast hpos)
    have hl2 : Real.log ((N / d : ℕ) : ℝ) ≤ Real.log N := log_nat_mono (Nat.div_le_self N d)
    have h1 := T_le (N / d) hpos
    nlinarith

end SunModulus

namespace SunModulus

open Real Finset ArithmeticFunction

/-- Each pair stores a denominator and a positive multiplicity.
The actual coefficient in the log-factorial formula is their product. -/
abbrev Weights := List (ℕ × ℕ)
def rems (k : ℕ) : Weights → ℕ
  | [] => 0
  | (d,c) :: w => c * (k % d) + rems k w

def cnt : Weights → ℕ
  | [] => 0
  | (_,c) :: w => c + cnt w

def sizeW : Weights → ℕ
  | [] => 0
  | (d,c) :: w => c * d + sizeW w

/-- Locate the dyadic interval containing d^8192. The inequalities
themselves are checked by `bitOK`. -/
def locate (u : ℕ) : ℕ → ℕ → ℕ
  | 0,k => k
  | j+1,k =>
    let z := k + 2^j
    locate u j (if 2^z ≤ u then z else k)

def mark (d : ℕ) : ℕ := locate (d^8192) 17 0

def bitOK : Weights → Bool
  | [] => true
  | (d,_) :: w => decide (2^mark d ≤ d^8192 ∧ d^8192 ≤ 2^(mark d+1)) && bitOK w

def bits : Weights → ℕ
  | [] => 0
  | (d,c) :: w => c * mark d + bits w

def validW : Weights → Bool
  | [] => true
  | (d,_) :: w => decide (0 < d) && validW w

lemma rems_le (k : ℕ) {w : Weights} (h : validW w = true) :
    rems k w + cnt w ≤ sizeW w := by
  induction w with
  | nil => simp [rems, cnt, sizeW]
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    have ht := Nat.mul_le_mul_left c (Nat.mod_lt k h.1)
    rw [Nat.mul_succ] at ht
    have := ih h.2
    rw [rems, cnt, sizeW]
    omega

end SunModulus

namespace SunModulus

/-!
The finite certificates involve many short rows. Pack an entire column
into a natural number in base 2^40, first row most significant.
The following formulas compute these numbers by geometric series.
All decisions use kernel arithmetic.
-/

def B : ℕ := 2^40
def W : ℕ := 2^39
def ones (n : ℕ) := (B^n - 1) / (B - 1)
def hits (d n : ℕ) := B^n / (B^d - 1)
def floors (d n : ℕ) := (B * hits d n - n / d) / (B - 1)
def codes (d n : ℕ) := floors 1 n - d * floors d n
def packed (n : ℕ) : Weights → ℕ
  | [] => 0
  | (d,c) :: w => c * codes d n + packed n w

def pack (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n+1 => B * pack f n + f (n+1)

lemma base_big : 3 ≤ B := by decide

lemma hits_eq {d : ℕ} (hd : 0 < d) (n : ℕ) :
    hits d n = pack (fun i => if d ∣ i then 1 else 0) n := by
  let f : ℕ → ℕ := fun i => if d ∣ i then 1 else 0
  have eq (j : ℕ) : B^j = (B^d-1) * pack f j + B^(j%d) := by
    induction j with
    | zero => simp [pack]
    | succ j ih =>
      rw [pow_succ, ih, pack]
      by_cases h : d ∣ j + 1
      · have a := Nat.mod_eq_zero_of_dvd h
        have m : j % d + 1 = d := by
          have t := Nat.div_add_mod (j+1) d
          rw [Nat.succ_div, if_pos h, Nat.mul_add, Nat.mul_one] at t
          have := Nat.div_add_mod j d
          omega
        have u : f (j+1) = 1 := if_pos h
        rw [a, pow_zero, u]
        have e : B^(j%d) * B = B^d := by rw [← pow_succ, m]
        have hp : 0 < B^d := pow_pos (by have := base_big; omega) _
        nlinarith only [e, Nat.sub_add_cancel hp]
      · have m : (j+1)%d = j%d+1 := by
          have t := Nat.div_add_mod (j+1) d
          rw [Nat.succ_div, if_neg h, Nat.add_zero] at t
          have := Nat.div_add_mod j d
          omega
        have u : f (j+1) = 0 := if_neg h
        rw [m, pow_succ, u]
        ring
  have gap : B^(n%d) < B^d - 1 := by
    have h := Nat.pow_le_pow_right (show 0 < B by have := base_big; omega)
      (show n % d + 1 ≤ d from Nat.mod_lt n hd)
    rw [pow_succ] at h
    have p : 0 < B^(n%d) := pow_pos (by have := base_big; omega) _
    have l := Nat.mul_le_mul_left (B^(n%d)) base_big
    omega
  unfold hits
  rw [eq n, Nat.mul_add_div (by omega), Nat.div_eq_of_lt gap, Nat.add_zero]

lemma floors_eq {d : ℕ} (hd : 0 < d) (n : ℕ) :
    floors d n = pack (fun i => i / d) n := by
  let f : ℕ → ℕ := fun i => if d ∣ i then 1 else 0
  let h : ℕ → ℕ := fun i => i / d
  have eq (j : ℕ) : B * pack f j = (B-1) * pack h j + j / d := by
    induction j with
    | zero => simp [pack]
    | succ j ih =>
      have t : (j+1)/d = j/d + f (j+1) := Nat.succ_div
      have e : h (j+1) = j/d + f (j+1) := t
      rw [pack, pack, e, t, Nat.mul_add B (B * pack f j), ih]
      have hb : B = (B-1) + 1 := by have := base_big; omega
      generalize B - 1 = b at *
      rw [hb]
      ring
  unfold floors
  rw [hits_eq hd]
  change (B * pack f n - n / d) / (B-1) = pack h n
  rw [eq, Nat.add_sub_cancel, Nat.mul_div_cancel_left _ (by have := base_big; omega)]

lemma codes_eq {d : ℕ} (hd : 0 < d) (n : ℕ) :
    codes d n = pack (fun i => i % d) n := by
  unfold codes
  rw [floors_eq (by decide : 0 < 1), floors_eq hd]
  apply Nat.sub_eq_of_eq_add
  induction n with
  | zero => simp [pack]
  | succ n ih =>
    rw [pack, pack, pack, ih, Nat.div_one]
    linarith only [Nat.mod_add_div (n+1) d]

lemma ones_eq (n : ℕ) : ones n = pack (fun _ => 1) n := by
  have e : B^n = (B-1) * pack (fun _ => 1) n + 1 := by
    induction n with
    | zero => simp [pack]
    | succ n ih =>
      rw [pow_succ, ih, pack]
      have h : B-1+1=B := by have := base_big; omega
      linarith only [h]
  unfold ones
  rw [e, Nat.add_sub_cancel, Nat.mul_div_cancel_left _ (by have := base_big; omega)]

lemma packed_succ {w : Weights} (h : validW w = true) (n : ℕ) :
    packed (n+1) w = B * packed n w + rems (n+1) w := by
  induction w with
  | nil => simp [packed, rems]
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [packed, packed, rems, ih h.2, codes_eq h.1, codes_eq h.1, pack]
    ring

lemma packed_zero {w : Weights} (h : validW w = true) : packed 0 w = 0 := by
  induction w with
  | nil => rfl
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [packed, ih h.2, codes_eq h.1, pack, mul_zero, zero_add]

end SunModulus

namespace SunModulus

/-- Check the top bit at every position after adding half a digit.
The bounds in `checked` preclude carries and borrows between digits. -/
def checkRows (P Q : Weights) (a b n : ℕ) : Bool :=
  ((packed n P + (b+W)*ones n - (packed n Q + a * ones n)) &&& (W * ones n)) == W * ones n

lemma mask_sound (f : ℕ → ℕ) (hf : ∀ i, f i < B) (n : ℕ)
    (mask : (pack f n &&& (W * ones n)) = W * ones n) (i : ℕ)
    (hi : 0 < i) (hn : i ≤ n) : W ≤ f i := by
  induction n with
  | zero => omega
  | succ n ih =>
    have hor : W * ones (n+1) = B * (W * ones n) + W := by
      rw [ones_eq, ones_eq, pack]
      ring
    rw [pack, hor] at mask
    have hw : W < B := by decide
    rcases eq_or_ne i (n+1) with rfl | h
    · have e := congrArg (fun t => t % B) mask
      have a (x y : ℕ) : (x &&& y) % B = (x % B) &&& (y % B) := Nat.and_mod_two_pow
      rw [a, Nat.mul_add_mod, Nat.mul_add_mod, Nat.mod_eq_of_lt (hf _),
        Nat.mod_eq_of_lt hw] at e
      exact le_trans (le_of_eq e.symm) Nat.and_le_left
    · have e := congrArg (fun t => t / B) mask
      have a (x y : ℕ) : (x &&& y) / B = (x / B) &&& (y / B) := Nat.and_div_two_pow
      have hb : B > 0 := by decide
      rw [a, Nat.mul_add_div hb, Nat.mul_add_div hb, Nat.div_eq_of_lt (hf _),
        Nat.div_eq_of_lt hw, add_zero, add_zero] at e
      exact ih e (by omega)

lemma checked {P Q : Weights} {a b n : ℕ}
    (hp : validW P = true) (hq : validW Q = true)
    (bp : sizeW P + b < W) (bq : sizeW Q + a < W)
    (test : checkRows P Q a b n = true)
    (i : ℕ) (hi : 0 < i) (hin : i ≤ n) :
    rems i Q + a ≤ rems i P + b := by
  let f (j : ℕ) := rems j P + b + W - (rems j Q + a)
  have jf (j : ℕ) : f j + (rems j Q + a) = rems j P + b + W := by
    have := rems_le j hq
    unfold f
    omega
  have hf (j : ℕ) : f j < B := by
    have := rems_le j hp
    have h := jf j
    have : B = 2*W := by decide
    omega
  have he (k : ℕ) :
      packed k P + (b+W)*ones k = pack f k + (packed k Q + a * ones k) := by
    induction k with
    | zero => simp [ones, pack, packed_zero hp, packed_zero hq]
    | succ k ih =>
      have step : ones (k+1) = B * ones k + 1 := by rw [ones_eq, ones_eq, pack]
      rw [packed_succ hp, packed_succ hq, step, pack]
      linarith only [congrArg (B * ·) ih, jf (k+1)]
  unfold checkRows at test
  rw [he, Nat.add_sub_cancel, beq_iff_eq] at test
  have := mask_sound f hf n test i hi hin
  have := jf i
  omega

/-- A finite integer certificate of a one-sided bound for the
second Chebyshev function. The coefficient of ψ is b-a, the lower
bound for the log-factorial slope is u-v. -/
def certified (P Q : Weights) (a b u v : ℕ) : Prop :=
    validW P = true ∧ validW Q = true ∧
    bitOK P = true ∧ bitOK Q = true ∧
    cnt P = cnt Q ∧ sizeW P + sizeW Q ≤ 77000000000 ∧
    sizeW P + b < W ∧ sizeW Q + a < W ∧
    sizeW Q + a ≤ cnt Q + b + 35000000000 ∧
    (bits P + cnt P) * 69314719 + u * 8192 * 100000000 ≤
      bits Q * 69314718 + v * 8192 * 100000000 ∧
    checkRows P Q a b 10499 = true

instance (P Q : Weights) (a b u v : ℕ) : Decidable (certified P Q a b u v) := by
  unfold certified
  infer_instance

end SunModulus

namespace SunModulus

/-!
Certificate guide.

A list w of pairs (d,c) records the positive sum of
c d log((N/d)!) for integer division. Subtract the Q sum from the
P sum. The c's have equal totals, so the remaining weight of Λ(j)
is the Q sum of c ((N/j) mod d) minus the corresponding P sum.
For j > N/10500 the residue difference is at most 10^9 in the
lower certificate and at most -10^9 in the upper certificate. At
smaller j it exceeds that bound by at most 35 times 10^9.

The lists came from linear optimization over 1 ≤ d ≤ 315.
The integer inequalities checked in certified suffice on their own.
The logarithms of d are enclosed by raising d to 8192 and comparing
to successive powers of two. The resulting estimates give the prime
interval in prime_interval. The final proof uses the carry criterion
in pair, along with a short table of intervals and a finite list
of explicit small witnesses.
-/

def PL : Weights :=
  [(1,999999885), (6,166666667), (10,100000001), (14,71428572), (15,66666667),
   (21,47619048), (22,32504568), (26,38461539), (33,30303031), (34,29411765), (35,20542948),
   (38,26315790), (39,13614658), (44,6474990), (46,11128104), (51,14019641), (55,9532934),
   (56,1550048), (57,12715822), (58,12673157), (62,10415310), (63,193394), (64,1898611),
   (65,4073652), (69,4236630), (74,8141558), (77,268531), (79,1091461), (81,968903),
   (84,6710728), (85,5573410), (86,7191272), (87,1238661), (89,1976173), (90,5822259),
   (91,4311535), (92,515389), (94,2517829), (95,4020831), (100,471752), (112,668548),
   (115,3600973), (116,1365655), (117,3103507), (118,2323446), (119,3897575), (120,3451019),
   (121,1471029), (122,2472638), (123,1240014), (129,1590726), (133,120884), (134,2214458),
   (143,388071), (145,101815), (146,2371882), (148,787351), (151,753916), (159,2087615),
   (161,992560), (164,1122983), (166,2370681), (167,1715996), (169,1152280), (171,737316),
   (173,1070118), (179,239703), (180,739095), (183,587430), (185,1013867), (188,1174121),
   (189,636118), (191,97121), (194,1434163), (198,1937085), (201,167022), (203,304475),
   (207,1752164), (208,278292), (210,6211929), (213,2146292), (216,207349), (218,1626676),
   (221,1501227), (223,148244), (224,796553), (226,314454), (228,1434008), (231,318271),
   (235,840696), (237,1359219), (239,822358), (241,305766), (244,225673), (247,340859),
   (248,214018), (253,887693), (254,636330), (256,244347), (272,582502), (275,637189),
   (279,1120140), (282,18118), (284,1886061), (287,481941), (288,344025), (289,141240),
   (290,347876), (291,369), (292,268541), (294,1609944), (297,695573), (299,1482500),
   (300,99274), (301,1011230), (303,381417), (305,757077), (308,1744306), (310,454058),
   (312,131378), (314,1484278), (315,2139929)]
def QL : Weights :=
  [(2,499999999), (3,333333333), (5,200000000), (7,142857142), (11,90909090), (13,76923076),
   (17,58823529), (19,52631578), (23,31091325), (28,8406050), (29,26366571), (30,40685198),
   (31,25143356), (36,3236886), (37,16283114), (40,4747242), (41,8319072), (42,31626945),
   (43,15620192), (45,4999248), (47,12166512), (52,6641540), (53,6974369), (59,1202692),
   (60,1509983), (61,11292541), (66,9842108), (67,4929979), (68,2022828), (70,9645458),
   (71,7544241), (72,5647475), (73,5817922), (76,3781021), (78,6095201), (80,1277226),
   (83,3860503), (88,204706), (97,780970), (98,2501207), (99,3485630), (102,5350659),
   (103,528174), (105,11368160), (107,543432), (108,2602353), (109,3253351), (110,4321535),
   (113,777683), (114,6357910), (127,1002212), (130,2436434), (132,2213813), (135,175729),
   (136,1299), (137,266620), (138,3627093), (139,982601), (140,1490843), (147,1021975),
   (150,1483581), (152,1220412), (153,1645944), (154,5160113), (155,792690), (157,2377494),
   (158,2783133), (163,815520), (165,987877), (168,430791), (170,2327578), (172,520239),
   (174,384609), (175,1071821), (176,1072669), (177,336689), (178,273024), (182,898637),
   (186,1524476), (187,657560), (190,2647679), (192,632870), (199,525820), (200,659818),
   (209,578213), (211,1009872), (212,1275120), (214,328093), (227,186076), (230,753391),
   (234,1415837), (236,345689), (238,533510), (243,209492), (249,293618), (251,56350),
   (255,1519077), (258,1062858), (259,80487), (263,24362), (265,579012), (266,439146),
   (269,470270), (270,421066), (277,421102), (278,5082), (281,438222), (283,960650),
   (285,374669), (293,665506), (296,393675), (313,1581941)]
def PU : Weights :=
  [(2,500000000), (3,333333334), (5,200000000), (7,142857143), (11,90909091), (13,76923077),
   (17,58823530), (19,51830689), (20,760847), (23,43478261), (29,31749253), (30,35975723),
   (31,20699237), (32,5167506), (37,17722536), (41,20044473), (42,28051825), (43,7413819),
   (44,8579601), (45,1911873), (47,9543037), (48,1858201), (50,2459931), (53,9109437),
   (54,867490), (59,10402301), (60,4862929), (61,651734), (63,1751701), (66,11528760),
   (67,3024328), (68,5384220), (70,14285715), (71,11338786), (72,2707587), (73,1162616),
   (78,10526847), (79,2163521), (80,1516944), (81,4379605), (89,184445), (92,2187163),
   (97,3378323), (99,3445716), (101,579251), (102,6477578), (103,3143112), (104,1206173),
   (105,5713016), (107,1723960), (110,1739900), (112,1842252), (113,1001855), (114,5104544),
   (117,1992583), (127,2687594), (128,1797757), (130,2441988), (138,2128864), (163,1055896),
   (165,1849227), (167,1516275), (169,355050), (171,1233704), (174,2017126), (175,1626444),
   (176,325974), (178,303439), (182,1171027), (183,445500), (184,861119), (186,3494316),
   (188,2415129), (189,412987), (190,3296599), (192,1177109), (195,1393448), (197,1087721),
   (207,762777), (208,22848), (211,2469029), (215,492469), (216,33020), (218,481807),
   (223,21864), (225,1307189), (227,403754), (231,102068), (233,1333572), (235,867821),
   (237,1560409), (238,1549976), (242,941602), (245,895967), (247,1342565), (248,123811),
   (250,642219), (252,987340), (255,436367), (256,133865), (260,308996), (263,76504),
   (266,1404002), (270,513703), (271,151714), (273,1138268), (274,269929), (275,106515),
   (278,122454), (279,601457), (282,1233399), (283,713959), (285,2853528), (290,2305194),
   (293,461018), (296,125872), (297,241156), (303,921653), (304,99227), (308,1868510),
   (313,421974), (314,208662), (315,947138)]
def QU : Weights :=
  [(1,1000000111), (6,166666666), (10,99999999), (14,71428571), (15,66666666),
   (21,47619047), (22,45454545), (26,38461538), (33,24455651), (34,29411764), (35,28571428),
   (38,21563760), (39,21053692), (40,380423), (46,17007193), (51,12955154), (55,9629901),
   (57,17276896), (58,15874626), (62,3034363), (64,3887151), (65,8003709), (69,7574181),
   (74,5247652), (75,663154), (77,6076649), (82,5717621), (83,1992291), (84,6775739),
   (85,4579724), (86,2273375), (87,3119715), (88,2323603), (90,3169919), (91,3465020),
   (93,8533181), (94,6231955), (95,7322025), (96,2651601), (111,1081644), (115,858596),
   (118,633655), (120,740260), (121,1501894), (122,631464), (124,2354444), (125,646147),
   (126,1648931), (129,261875), (132,1129875), (133,1132477), (134,1068794), (136,722101),
   (139,873035), (140,2532471), (141,3709224), (142,1408807), (143,1197056), (144,29790),
   (145,2243327), (147,782811), (155,2725570), (156,1147139), (157,2733241), (158,2459233),
   (159,2272964), (160,1293068), (162,1111431), (164,658230), (168,77624), (177,1206792),
   (179,540104), (185,1646840), (187,1147515), (191,1121622), (194,1199027), (198,1221452),
   (201,73361), (202,225979), (204,149098), (205,630405), (206,1224941), (210,2270766),
   (212,911733), (213,1288182), (214,444657), (217,927280), (219,843680), (220,319039),
   (221,414241), (234,636933), (236,706511), (240,544561), (246,421782), (259,937736),
   (265,67598), (277,245835), (284,2130292), (289,71094), (291,768943), (292,597506),
   (300,15122), (307,446521), (309,394258)]

set_option maxHeartbeats 3000000 in
lemma lowerCert : certified PL QL 0 1000000000 973600000 0 := by decide +kernel

set_option maxHeartbeats 3000000 in
lemma upperCert : certified PU QU 1000000000 0 0 1026500000 := by decide +kernel

end SunModulus

namespace SunModulus

open Real Finset ArithmeticFunction

noncomputable def cost : Weights → ℝ
  | [] => 0
  | (d,c) :: w => c * Real.log d + cost w

noncomputable def total (N : ℕ) : Weights → ℝ
  | [] => 0
  | (d,c) :: w => c * (d:ℝ) * T (N/d) + total N w

lemma bit_estimate {w : Weights} (h : validW w = true) (t : bitOK w = true) :
    (bits w : ℝ) * 69314718 ≤ cost w * 8192 * 100000000 ∧
    cost w * 8192 * 100000000 ≤ ((bits w : ℝ) + cnt w) * 69314719 := by
  induction w with
  | nil => simp [bits, cnt, cost]
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [bitOK, Bool.and_eq_true, decide_eq_true_eq] at t
    obtain ⟨l,u⟩ := ih h.2 t.2
    have hd : (0:ℝ) < d := by exact_mod_cast h.1
    have hl := Real.log_le_log (by positivity : (0:ℝ) < 2^mark d)
      (by exact_mod_cast t.1.1 : (2:ℝ)^mark d ≤ (d:ℝ)^8192)
    have hu := Real.log_le_log (by positivity : (0:ℝ) < (d:ℝ)^8192)
      (by exact_mod_cast t.1.2 : (d:ℝ)^8192 ≤ (2:ℝ)^(mark d+1))
    rw [Real.log_pow, Real.log_pow] at hl hu
    push_cast at hl hu
    have l' : (mark d:ℝ) * 69314718 ≤ Real.log d * 8192 * 100000000 := by
      linarith only [hl, mul_le_mul_of_nonneg_left
        (show (0.69314718:ℝ) ≤ Real.log 2 by linarith only [Real.log_two_gt_d9])
        (Nat.cast_nonneg (α := ℝ) (mark d))]
    have u' : Real.log d * 8192 * 100000000 ≤ ((mark d:ℝ)+1) * 69314719 := by
      linarith only [hu, mul_le_mul_of_nonneg_left
        (show Real.log 2 ≤ (0.69314719:ℝ) by linarith only [Real.log_two_lt_d9])
        (add_nonneg (Nat.cast_nonneg (α := ℝ) (mark d)) zero_le_one)]
    rw [bits, cnt, cost]
    push_cast
    constructor
    · linarith only [l, mul_le_mul_of_nonneg_left l' (Nat.cast_nonneg (α := ℝ) c)]
    · linarith only [u, mul_le_mul_of_nonneg_left u' (Nat.cast_nonneg (α := ℝ) c)]

lemma total_sum {w : Weights} (h : validW w = true) (N : ℕ) :
    total N w = ∑ n ∈ Ioc 0 N, Λ n *
      ((cnt w : ℝ) * (↑(N/n:ℕ) : ℝ) - rems (N/n) w) := by
  induction w with
  | nil => simp [total,cnt,rems]
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [total, ih h.2, T_div _ _ h.1, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun n hn => ?_
    have e : (d:ℝ) * (↑(N / n / d : ℕ) : ℝ) + ↑(N / n % d : ℕ) = ↑(N/n : ℕ) := by
      exact_mod_cast Nat.div_add_mod (N/n) d
    rw [cnt, rems]
    push_cast
    linear_combination (c:ℝ) * Λ n * e

lemma total_estimate {w : Weights} (h : validW w = true) {N : ℕ} (hn : 1 ≤ N) :
    (cnt w : ℝ)*g N - cost w * N - sizeW w * (Real.log N + 1) ≤ total N w ∧
    total N w ≤ (cnt w : ℝ)*g N - cost w * N + sizeW w * (Real.log N + 1) := by
  induction w with
  | nil => simp [total,cnt,cost,sizeW]
  | cons a w ih =>
    rcases a with ⟨d,c⟩
    rw [validW, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨l,u⟩ := ih h.2
    have hd : (0:ℝ) < d := by exact_mod_cast h.1
    have hn' : (0:ℝ) < N := by exact_mod_cast hn
    have e : (d:ℝ) * g ((N:ℝ)/d) = g N - (N:ℝ)*Real.log d := by
      unfold g
      rw [Real.log_div hn'.ne' hd.ne']
      field_simp
      ring
    have hcd : (0:ℝ) ≤ (c:ℝ)*d := by positivity
    rw [total, cost, cnt, sizeW]
    push_cast
    constructor
    · linarith only [l, hcd, congrArg ((c:ℝ)*·) e,
        mul_le_mul_of_nonneg_left (T_div_ge N d hn h.1) hcd]
    · have h' : T (N/d) ≤ g ((N:ℝ)/d) + (Real.log N + 1) := by
        linarith only [T_div_le N d hn h.1, Real.log_natCast_nonneg N]
      linarith only [u, congrArg ((c:ℝ)*·) e, mul_le_mul_of_nonneg_left h' hcd]

end SunModulus

namespace SunModulus

open Real Finset ArithmeticFunction

lemma small_sum (N : ℕ) :
    S (N/10500) = ∑ n ∈ Ioc 0 N, if n ≤ N/10500 then Λ n else 0 := by
  rw [← Finset.sum_filter]
  have eq : {n ∈ Ioc 0 N | n ≤ N/10500} = Ioc 0 (N/10500) := by
    ext n
    simp only [mem_filter, mem_Ioc]
    have := Nat.div_le_self N 10500
    omega
  rw [eq, S]

lemma sum_side {P Q : Weights} {a b u v : ℕ} (h : certified P Q a b u v) (N : ℕ) :
    total N P - total N Q ≤ ((b:ℝ) - a) * S N + 35000000000 * S (N/10500) := by
  obtain ⟨hp,hq,_,_,counts,_,bp,bq,tail,_,test⟩ := h
  rw [total_sum hp, total_sum hq, ← sum_sub_distrib, small_sum, S,
    Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro n hn
  obtain ⟨hn0,hnN⟩ := mem_Ioc.mp hn
  have hl : 0 ≤ Λ n := vonMangoldt_nonneg
  rw [counts]
  by_cases hn' : n ≤ N / 10500
  · rw [if_pos hn']
    have e : rems (N/n) Q + a ≤ rems (N/n) P + b + 35000000000 := by
      have := rems_le (N/n) hq
      omega
    have e' : (rems (N/n) Q:ℝ) + a ≤ (rems (N/n) P:ℝ) + b + 35000000000 := by
      exact_mod_cast e
    linarith only [mul_le_mul_of_nonneg_left e' hl]
  · rw [if_neg hn']
    have ht : N/n < 10500 := by
      rw [Nat.div_lt_iff_lt_mul hn0, Nat.mul_comm]
      exact lt_of_not_ge fun h => hn' ((Nat.le_div_iff_mul_le (by decide : 0 < 10500)).2 h)
    have e := checked hp hq bp bq test (N/n) (Nat.div_pos hnN hn0) (by omega)
    have e' : (rems (N/n) Q:ℝ) + a ≤ (rems (N/n) P:ℝ) + b := by exact_mod_cast e
    linarith only [mul_le_mul_of_nonneg_left e' hl]

lemma factorial_side {P Q : Weights} {a b u v : ℕ} (h : certified P Q a b u v)
    {N : ℕ} (hn : 1 ≤ N) :
    ((u:ℝ) - v) * N - 77000000000 * (Real.log N + 1) ≤ total N P - total N Q := by
  obtain ⟨hp,hq,pok,qok,counts,hsize,_,_,_,hbits,_⟩ := h
  have big : ((bits P:ℝ) + cnt P) * 69314719 + (u:ℝ) * 8192 * 100000000 ≤
      (bits Q:ℝ) * 69314718 + (v:ℝ) * 8192 * 100000000 := by exact_mod_cast hbits
  have coef : (u:ℝ) - v ≤ cost Q - cost P := by
    linarith only [big, (bit_estimate hp pok).2, (bit_estimate hq qok).1]
  have err : (sizeW P:ℝ) + sizeW Q ≤ 77000000000 := by exact_mod_cast hsize
  have lo := (total_estimate hp hn).1
  have hi := (total_estimate hq hn).2
  rw [counts] at lo
  linarith only [lo, hi, mul_le_mul_of_nonneg_right coef (Nat.cast_nonneg (α := ℝ) N),
    mul_le_mul_of_nonneg_right err (add_nonneg (Real.log_natCast_nonneg N) zero_le_one)]

end SunModulus

namespace SunModulus

open Real Chebyshev

lemma log_small {x : ℝ} (hx : 90000 ≤ x) : Real.log x ≤ Real.sqrt x / 20 := by
  have h0 : (0:ℝ) < x := by linarith
  have h1 : (300:ℝ) ≤ Real.sqrt x :=
    (Real.le_sqrt (by norm_num) h0.le).2 (by norm_num; linarith)
  have h := Real.log_le_sub_one_of_pos
    (div_pos (Real.sqrt_pos.mpr h0) (by norm_num : (0:ℝ) < 2^8))
  rw [Real.log_div (by positivity) (by norm_num), Real.log_sqrt h0.le, Real.log_pow] at h
  push_cast at h
  linarith only [h,h1,Real.log_two_lt_d9]

lemma log_four : Real.log 4 ≤ 1.4 := by
  have h := Real.log_pow (2:ℝ) 2
  norm_num at h
  linarith [Real.log_two_lt_d9]

lemma psi_small {x : ℝ} (hx : 90000 ≤ x) : psi x ≤ 1.5*x := by
  have h0 : (0:ℝ) ≤ x := by linarith
  have a := mul_le_mul_of_nonneg_left (log_small hx) (Real.sqrt_nonneg x)
  linarith only [psi_le (by linarith : 1 ≤ x), mul_le_mul_of_nonneg_right log_four h0,
    a, Real.sq_sqrt h0]

/-- The three prime-power sums are bounded separately as in Mathlib's
`psi_sub_theta_le_mul_sqrt`, retaining an explicit constant. -/
lemma power_error {x : ℝ} (hx : 1 ≤ x) :
    psi x - theta x ≤ 17 * Real.sqrt x := by
  have h (n : ℕ) (hn : 2 ≤ n) :
      psi (x ^ (1 / (n : ℝ))) ≤ (Real.log 4 + 4) * Real.sqrt x := by
    grw [psi_le_const_mul_self (by positivity), Real.sqrt_eq_rpow x]
    gcongr
    norm_cast
  have h2 := h 2 (by decide)
  have h3 := h 3 (by decide)
  have h5 := h 5 (by decide)
  norm_num only [Nat.cast_ofNat, one_div] at h2 h3 h5
  linarith only [psi_sub_theta_le_psi_add_psi_add_psi x, h2,h3,h5,
    mul_le_mul_of_nonneg_right log_four (Real.sqrt_nonneg x), Real.sqrt_nonneg x]

lemma comparison {P Q : Weights} {a b u v : ℕ} (h : certified P Q a b u v)
    {N : ℕ} (hn : 1000000000 ≤ N) :
    ((u:ℝ) - v - 5200000) * N ≤ ((b:ℝ) - a) * psi N := by
  have bign : (1000000000:ℝ) ≤ N := by exact_mod_cast hn
  have hs : (30000:ℝ) ≤ Real.sqrt N :=
    (Real.le_sqrt (by norm_num) (Nat.cast_nonneg N)).2 (by norm_num; linarith)
  have logb : 77000000000 * (Real.log N + 1) ≤ (200000:ℝ) * N := by
    have h1 := mul_le_mul_of_nonneg_right hs (Real.sqrt_nonneg N)
    linarith only [Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) N), hs, h1,
      log_small (show (90000:ℝ) ≤ N by linarith)]
  have tail : 35000000000 * S (N / 10500) ≤ (5000000:ℝ)*N := by
    have h1 : 90000 ≤ N/10500 := by omega
    have h2 : (90000:ℝ) ≤ (↑(N/10500:ℕ) : ℝ) := by exact_mod_cast h1
    have h3 : (↑(N/10500:ℕ) : ℝ)*10500 ≤ N := by exact_mod_cast Nat.div_mul_le_self N 10500
    rw [← psi_nat]
    linarith only [psi_small h2, h3]
  rw [psi_nat]
  linarith only [factorial_side h (by omega : 1 ≤ N), sum_side h N, logb,tail]

theorem theta_bounds {N : ℕ} (hn : 1000000000 ≤ N) :
    (0.9678:ℝ) * N ≤ theta N ∧ theta N ≤ (1.0317:ℝ)*N := by
  have ll := comparison lowerCert hn
  have uu := comparison upperCert hn
  push_cast at ll uu
  have bign : (1000000000:ℝ) ≤ N := by exact_mod_cast hn
  have hs : (30000:ℝ) ≤ Real.sqrt N :=
    (Real.le_sqrt (by norm_num) (Nat.cast_nonneg N)).2 (by norm_num; linarith)
  have e := power_error (show (1:ℝ) ≤ N by linarith)
  constructor
  · linarith only [ll,e, mul_le_mul_of_nonneg_right hs (Real.sqrt_nonneg N),
      Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) N), Real.sqrt_nonneg N]
  · linarith only [uu, theta_le_psi (N:ℝ)]

end SunModulus

namespace SunModulus

open Finset Chebyshev

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/c222c2e6059b7489cb6a4632beb43a73ba3f210b/proofs/oeis-a102237.R1.H2.lean#L402-L416 (via LTS Wiki)
theorem theta_eq_of_no_prime (N M : ℕ) (hNM : N ≤ M) (h : ∀ p, p.Prime → N < p → M < p) :
    Chebyshev.theta M = Chebyshev.theta N := by
  unfold Chebyshev.theta
  simp only [Nat.floor_natCast]
  congr 1
  ext p
  simp only [Finset.mem_filter, Finset.mem_Ioc]
  constructor
  · rintro ⟨⟨h0, hpM⟩, hp⟩
    refine ⟨⟨h0, ?_⟩, hp⟩
    by_contra hc
    push Not at hc
    exact absurd hpM (not_le.mpr (h p hp hc))
  · rintro ⟨⟨h0, hpN⟩, hp⟩
    exact ⟨⟨h0, hpN.trans hNM⟩, hp⟩

theorem prime_large (N : ℕ) (hn : 1000000000 ≤ N) :
    ∃ p : ℕ, p.Prime ∧ N < p ∧ 15*p ≤ 16*N := by
  let M := 16*N/15
  have hnm : N ≤ M := by unfold M; omega
  have hi : (16:ℝ)*N ≤ 15*(M:ℝ)+14 := by
    exact_mod_cast (show 16*N ≤ 15*M+14 by unfold M; omega)
  have hN : (1000000000:ℝ) ≤ N := by exact_mod_cast hn
  have ht : theta N < theta M := by
    linarith only [hN, hi, (theta_bounds hn).2, (theta_bounds (hn.trans hnm)).1]
  by_contra h
  have he := theta_eq_of_no_prime N M hnm (by
    intro p hp hnp
    exact lt_of_not_ge fun le => h ⟨p,hp,hnp,by unfold M at le; omega⟩)
  exact ht.ne he.symm

/-- A balanced product of the integers from s+1 through s+2^k.
Test entire groups of primes at once against this product. -/
def chunk : ℕ → ℕ → ℕ
  | 0, s => s + 1
  | k+1, s => chunk k s * chunk k (s+2^k)

lemma chunk_dvd (k s m : ℕ) (lo : s < m) (hi : m ≤ s + 2^k) : m ∣ chunk k s := by
  induction k generalizing s with
  | zero =>
    have he : m = s+1 := by rw [pow_zero] at hi; omega
    rw [he,chunk]
  | succ k ih =>
    rw [pow_succ] at hi
    rw [chunk]
    rcases le_or_gt m (s+2^k) with h | h
    · exact dvd_mul_of_dvd_left (ih _ lo h) _
    · exact dvd_mul_of_dvd_right (ih _ h (by omega)) _

lemma batch_prime {p k t inv : ℕ} (low : 2 ≤ p) (hi : p ≤ 2^k * 2^k)
    (div : p ∣ t) (h : (chunk k 0 * inv) % t = 1) : p.Prime := by
  refine Nat.prime_def_le_sqrt.2 ⟨low,?_⟩
  intro m hm hmp hd
  have hmk : m ≤ 2^k := by
    by_contra! hh
    have e := Nat.le_sqrt.mp hmp
    exact (not_lt_of_ge (e.trans hi)) (Nat.mul_self_lt_mul_self hh)
  have ha : m ∣ chunk k 0 := chunk_dvd k 0 m (by omega) (by omega)
  have he := (Nat.dvd_mod_iff (hd.trans div)).2 (dvd_mul_of_dvd_left ha inv)
  rw [h, Nat.dvd_one] at he
  omega

/-- Finite prime intervals up to the start of the analytic estimate.
The idea of a short prime chain occurs in the Nagura proof above. -/
def walk (k stop : ℕ) : ℕ → List ℕ → Bool
  | s, [] => decide (stop ≤ s)
  | s, p :: rest =>
    decide (2 ≤ p ∧ p ≤ 2^k * 2^k ∧ 15*p ≤ 16*s) && walk k stop p rest

lemma walk_ok {k stop inv n s : ℕ} {ps : List ℕ}
    (h : walk k stop s ps = true) (test : (chunk k 0 * inv) % ps.prod = 1)
    (lo : s ≤ n) (hi : n < stop) : ∃ p : ℕ, p.Prime ∧ n < p ∧ 15*p ≤ 16*n := by
  suffices aux : ∀ (l : List ℕ) (a : ℕ), walk k stop a l = true →
      (∀ p ∈ l, p ∈ ps) → a ≤ n → ∃ p : ℕ, p.Prime ∧ n < p ∧ 15*p ≤ 16*n from
    aux ps s h (fun _ h => h) lo
  intro l
  induction l with
  | nil =>
    intro a ha _ hn
    rw [walk, decide_eq_true_eq] at ha
    omega
  | cons p l ih =>
    intro a ha sub hn
    rw [walk, Bool.and_eq_true, decide_eq_true_eq] at ha
    rcases le_or_gt p n with hpn | hpn
    · exact ih _ ha.2 (fun q hq => sub q (List.mem_cons_of_mem _ hq)) hpn
    · have hd := List.dvd_prod (sub p (List.mem_cons_self ..))
      exact ⟨p,batch_prime ha.1.1 ha.1.2.1 hd test,hpn,ha.1.2.2.trans (by omega)⟩

end SunModulus

namespace SunModulus

def primes0 : List ℕ :=
  [157, 167, 173, 181, 193, 199, 211, 223, 233, 241, 257, 271, 283, 293, 311, 331, 353, 373,
   397, 421, 449, 467, 491, 523, 557, 593, 631, 673, 709, 751, 797, 839, 887, 941, 997,
   1063, 1129, 1201, 1279, 1361, 1451, 1543, 1637, 1741, 1847, 1951, 2081, 2213, 2357, 2503,
   2663, 2837, 3023, 3221, 3433, 3659, 3889, 4139, 4409, 4691, 5003, 5333, 5683, 6053, 6451,
   6871, 7321, 7793, 8311, 8863, 9439, 10067, 10733, 11447, 12203, 13009, 13873, 14797,
   15773]
def inv0 : ℕ := 1049851592580164404143220187327579138396869549294292046638376625085766855689774820689693002942002082994758402026403781583712741679362923555775142558941779260989804151776867379580231272848728021321466496282939393261005625324766820241490260540538543517
def primes1 : List ℕ :=
  [16823, 17939, 19121, 20393, 21751, 23201, 24733, 26371, 28123, 29989, 31981, 34061,
   36319, 38737, 41299, 44041, 46957, 50087, 53419, 56963, 60757, 64793]
def inv1 : ℕ := 2443193400660709334986246556038771758441185377334311985071913595341086532730364053209037029115832467
def primes2 : List ℕ :=
  [69109, 73709, 78607, 83843, 89431, 95393, 101749, 108529, 115763, 123479, 131707, 140477,
   149839, 159811, 170447, 181789, 193891, 206813, 220589, 235289, 250969, 267679, 285521,
   304553, 324847, 346501, 369581, 394211, 420481, 448451, 478343, 510227, 544223, 580487,
   619181, 660449, 704477, 751423, 801517, 854951, 911947, 972721, 1037567, 1106689,
   1180447, 1259143, 1343081, 1432591, 1528073, 1629937, 1738591, 1854497, 1978117, 2109979,
   2250641, 2400667, 2560697, 2731381, 2913457, 3107647, 3314819, 3535793, 3771503, 4022933,
   4291121, 4577191, 4882333, 5207803, 5554951, 5925277, 6320291, 6741641, 7191077, 7670473,
   8181829, 8727283, 9309077, 9929663, 10591597, 11297683, 12050839, 12854209, 13711147,
   14625223, 15600229, 16640243, 17749549, 18932843, 20195017, 21541339, 22977401, 24509227,
   26143171, 27886039, 29745083, 31728077, 33843269, 36099473, 38506099, 41073169, 43811377,
   46732123, 49847579, 53170723, 56715431, 60496439, 64529489, 68831437, 73420189, 78314861,
   83535833, 89104867, 95045189, 101381521, 108140257, 115349603, 123039571, 131242201,
   139991659, 149324429, 159279377, 169897999, 181224523, 193306147, 206193199, 219939407,
   234602029, 250242149, 266924941, 284719931, 303701231, 323947969, 345544477, 368580743,
   393152789, 419362967, 447320453, 477141809, 508951249, 542881309, 579073367, 617678251,
   658856789, 702780557, 749632591, 799608077, 852915253, 909776213, 970427903, 1035123079]
def inv2 : ℕ := 6793013928064543303370268093573282929878268592358258624519259187323101247006404269348195853888573215229392379617346266692446468342019637933451735448136997167859968874396835728074278291159869108443629087294323570072711166049596031657147637871895443137524720530790664614173177428543384298135711657178479222653734777906492004708581971704763322641908931859870207010561153328765045290350168435950451136953266775323737595451136771557642559348366582897841956249337436177722540294313464052277814376741706667617485495867955885167753620745256309844223993080978074622767948906178478087462508339872348508608001567445373796359875700503150240773847622258195827909833541977944263197466303291189560568680097306273919851885006192512424542378504297896037606545436037708255731576429842400014165539953734310888397104321719419767442206328374885195589449692087557782425084793361169158558900575026095131922841068567891700317898747561828813383648079778435243197250511779475626605619566417898786163922839506846745333740227548150562070893078866494947531850498393496

set_option maxHeartbeats 3000000 in
theorem prime_interval (x : ℕ) (hx : 149 ≤ x) :
    ∃ p : ℕ, p.Prime ∧ x < p ∧ 15*p ≤ 16*x := by
  rcases lt_or_ge x 15773 with lt | ge
  · exact walk_ok (k := 7) (inv := inv0) (ps := primes0) (by decide +kernel)
      (by decide +kernel) hx lt
  rcases lt_or_ge x 64793 with lt | ge'
  · exact walk_ok (k := 8) (inv := inv1) (ps := primes1) (by decide +kernel)
      (by decide +kernel) ge lt
  rcases lt_or_ge x 1000000000 with lt | ge''
  · exact walk_ok (k := 15) (inv := inv2) (ps := primes2) (by decide +kernel)
      (by decide +kernel) ge' lt
  exact prime_large x ge''

end SunModulus

namespace SunModulus

/-- A carry at p² suffices. This is the two-digit application of Kummer. -/
lemma carry {p z : ℕ} (hp : p.Prime)
    (h : p^2 ≤ 2*z ∧ z < p^2 ∨ 3*p^2 ≤ 2*z ∧ z < 2*p^2) :
    p ∣ z.centralBinom := by
  have hv : p^2 ≤ z % p^2 + z % p^2 := by
    rcases h with h | h
    · rw [Nat.mod_eq_of_lt h.2]
      omega
    · have a : p^2 ≤ z := by omega
      rw [Nat.mod_eq_sub_mod a, Nat.mod_eq_of_lt (show z - p^2 < p^2 by omega)]
      omega
  apply Nat.dvd_of_factorization_pos
  unfold Nat.centralBinom
  rw [two_mul, Nat.factorization_choose' hp
    (show Nat.log p (z+z) < Nat.log p (z+z)+3 by omega)]
  exact ne_of_gt (Finset.card_pos.mpr
    ⟨2,Finset.mem_filter.mpr ⟨Finset.mem_Ico.mpr ⟨by omega,by omega⟩,hv⟩⟩)

lemma divisor {p q z : ℕ} (hp : p.Prime) (hq : q.Prime) (h2 : 2 < p) (hpq : p < q)
    (hz : 0 < z) (cp : p^2 ≤ 2*z ∧ z < p^2 ∨ 3*p^2 ≤ 2*z ∧ z < 2*p^2)
    (cq : q^2 ≤ 2*z ∧ z < q^2) :
    2*p*q ∣ z.centralBinom := by
  have a := (Nat.coprime_primes Nat.prime_two hp).2 h2.ne
  have b := (Nat.coprime_primes Nat.prime_two hq).2 (h2.trans hpq).ne
  have c := (Nat.coprime_primes hp hq).2 hpq.ne
  exact (b.mul_left c).mul_dvd_of_dvd_of_dvd
    (a.mul_dvd_of_dvd_of_dvd (Nat.two_dvd_centralBinom_of_one_le hz) (carry hp cp))
    (carry hq (Or.inl cq))

def Good (n : ℕ) : Prop :=
  ∃ m : ℕ, 0 < m ∧ m < n ∧ m + n ∣ m.centralBinom + n.centralBinom

lemma pair {p q n : ℕ} (hp : p.Prime) (hq : q.Prime) (h2 : 2 < p) (hpq : p < q)
    (lt : p*q < n) (pn : 3*p^2 ≤ 2*n ∧ n < 2*p^2) (qn : n < q^2)
    (pm : p^2 ≤ 2*(2*p*q-n) ∧ 2*p*q-n < p^2 ∨ 3*p^2 ≤ 2*(2*p*q-n))
    (qm : q^2 ≤ 2*(2*p*q-n)) : Good n := by
  let m := 2*p*q-n
  have hq0 : 0 < q^2 := pow_pos hq.pos _
  have hmn : m < n := by unfold m; rw [mul_assoc]; omega
  have hm : 0 < m := by unfold m; omega
  have hs : m+n = 2*p*q := by unfold m at *; omega
  refine ⟨m,hm,hmn,?_⟩
  rw [hs]
  exact dvd_add
    (divisor hp hq h2 hpq hm (pm.imp_right fun h => ⟨h,hmn.trans pn.2⟩) ⟨qm,hmn.trans qn⟩)
    (divisor hp hq h2 hpq (hm.trans hmn) (Or.inr pn)
      ⟨le_trans qm (Nat.mul_le_mul_left _ hmn.le),qn⟩)

end SunModulus

namespace SunModulus

/-- The lower bound on p² guarantees that q² is below twice the
smaller index, even at the lower end of the q interval. -/
lemma q_bound {p q n : ℕ} (lo : 51*n < 100*p^2) (eq : 2*n + 3*p^2 < 4*p*q)
    (le : q < 2*p) : q^2 + 2*n ≤ 4*p*q := by
  by_cases h : 204*q ≤ 353*p
  · have h1 := Nat.mul_self_le_mul_self h
    nlinarith only [h1,eq, Nat.zero_le (p^2)]
  · have t : 353*p ≤ 204*q := by omega
    have s : 204*q ≤ 463*p := by omega
    have ht : 353*(p:ℤ) ≤ 204*(q:ℤ) := by exact_mod_cast t
    have hs : 204*(q:ℤ) ≤ 463*(p:ℤ) := by exact_mod_cast s
    have hl : 51*(n:ℤ) < 100*(p:ℤ)^2 := by exact_mod_cast lo
    have h1 := mul_nonneg (sub_nonneg.mpr ht) (sub_nonneg.mpr hs)
    have h2 : (q:ℤ)^2 + 2*n ≤ 4*p*q := by
      linarith only [h1,hl,sq_nonneg (p:ℤ)]
    exact_mod_cast h2

theorem strict_large {n : ℕ} (hn : 45000 ≤ n) : Good n := by
  let t := 51*n/100
  have ht : 149 ≤ Nat.sqrt t := Nat.le_sqrt.mpr (by unfold t; omega)
  obtain ⟨p,hp,hp1,hp2⟩ := prime_interval _ ht
  have h2 : 2 < p := by omega
  have lo : 51*n < 100*p^2 := by
    have h : t < p*p := lt_of_not_ge fun h => hp1.not_ge (Nat.le_sqrt.mpr h)
    unfold t at h
    rw [sq]; omega
  have hi : 12*p^2 < 7*n := by
    have h := Nat.mul_self_le_mul_self hp2
    have h' : 100*(Nat.sqrt t * Nat.sqrt t) ≤ 51*n := by
      have := Nat.sqrt_le t
      have : 100*t ≤ 51*n := by unfold t; omega
      omega
    nlinarith only [h,h',hn]
  have hpos : 0 < 4*p := by omega
  have hs : 149 ≤ (2*n+3*p^2)/(4*p) := by
    apply (Nat.le_div_iff_mul_le hpos).mpr
    have h : 149 ≤ p := by omega
    nlinarith only [hi, hn, Nat.mul_le_mul_right p h]
  obtain ⟨q,hq,hq1,hq2⟩ := prime_interval _ hs
  have hlow : 2*n + 3*p^2 < 4*p*q := by
    rw [mul_comm (4*p)]
    exact (Nat.div_lt_iff_lt_mul hpos).mp hq1
  have small : p*q < n := by
    have h := Nat.mul_le_mul_right (4*p) hq2
    have h' := Nat.div_mul_le_self (2*n+3*p^2) (4*p)
    nlinarith only [hi,h,h']
  have hpq : p < q := by
    by_contra! hb
    nlinarith only [hi,hlow,Nat.mul_le_mul_left p hb,hn]
  have hq' : q < 2*p := by
    by_contra! hb
    nlinarith only [small,lo,Nat.mul_le_mul_left p hb,hn]
  have qn : n < q^2 := by
    have h' : 2*p*q ≤ p^2 + q^2 := by
      exact_mod_cast (show 2*(p:ℤ)*q ≤ p^2 + (q:ℤ)^2 by nlinarith [sq_nonneg ((q:ℤ)-p)])
    nlinarith only [hlow,h', Nat.zero_le (p^2)]
  have hqm := q_bound lo hlow hq'
  rw [mul_assoc 4] at hlow hqm
  have hpqe : 2*p*q = 2*(p*q) := mul_assoc _ _ _
  exact pair hp hq h2 hpq small ⟨by omega,by omega⟩ qn (Or.inr (by omega)) (by omega)

end SunModulus

namespace SunModulus

/-- A row (b,p,q) covers all indices from the previous endpoint plus
one through b by the fixed pair p,q. -/
def rows : ℕ → List (ℕ × ℕ × ℕ) → Bool
  | a, [] => decide (45000 ≤ a)
  | a, (b,p,q) :: l =>
    decide (p.Prime ∧ q.Prime ∧ 2 < p ∧ p < q ∧ p*q < a ∧
      3*p^2 ≤ 2*a ∧ b < 2*p^2 ∧ b < q^2 ∧
      (p^2 ≤ 2*(2*p*q-b) ∧ 2*p*q-a < p^2 ∨ 3*p^2 ≤ 2*(2*p*q-b)) ∧
      q^2 ≤ 2*(2*p*q-b)) && rows (b+1) l

lemma rows_ok {a n : ℕ} {l : List (ℕ × ℕ × ℕ)}
    (test : rows a l = true) (lo : a ≤ n) (hi : n < 45000) : Good n := by
  induction l generalizing a with
  | nil =>
    rw [rows, decide_eq_true_eq] at test
    omega
  | cons r l ih =>
    rcases r with ⟨b,p,q⟩
    rw [rows, Bool.and_eq_true, decide_eq_true_eq] at test
    rcases lt_or_ge b n with lt | ge
    · exact ih test.2 lt
    obtain ⟨hp,hq,t,u,v,w,x,y,z,m⟩ := test.1
    exact pair hp hq t u (v.trans_le lo) ⟨by omega,by omega⟩
      (ge.trans_lt y) (by omega) (by omega)

def middleRows : List (ℕ × ℕ × ℕ) :=
  [(8953,67,127), (9408,73,97), (10477,73,127), (11336,79,131), (12301,79,139),
   (12768,89,113), (13665,83,151), (14996,89,151), (15781,89,167), (16344,97,157),
   (18284,97,167), (20181,101,181), (21636,109,181), (24012,113,191), (25425,113,211),
   (26568,127,163), (27888,127,167), (29540,131,211), (32684,131,223), (35792,139,233),
   (38421,139,257), (43284,149,257), (45000,151,269)]

lemma strict_rest {n : ℕ} (hn : 8510 ≤ n) : Good n := by
  rcases lt_or_ge n 45000 with h | h
  · exact rows_ok (l := middleRows) (by decide +kernel) hn h
  · exact strict_large h

end SunModulus

namespace SunModulus

/-!
For 1 ≤ n ≤ 8509 we give explicit m in base 1024, least significant
first. They were computed by trying positive m in increasing order
and cross-checked against the A248125 b-file. The proof uses no
external table. Its only input is the integer below.
-/
def central : ℕ → ℕ
  | 0 => 1
  | k+1 => (2*(2*k+1)*central k)/(k+1)

def scan : ℕ → ℕ → ℕ → ℕ → Bool
  | 0,_,_,_ => true
  | r+1,k,v,z =>
    let m := z%1024
    let u := 2*(2*k+1)*v/(k+1)
    decide (0 < m ∧ (k+1 ≤ 66 ∨ k+1 = 364 ∨ k+1 = 408 ∨ m < k+1) ∧
      (central m + u) % (m+(k+1)) = 0) && scan r (k+1) u (z/1024)

lemma step_central (k : ℕ) :
    2*(2*k+1)*k.centralBinom / (k+1) = (k+1).centralBinom := by
  rw [← Nat.succ_mul_centralBinom_succ, Nat.mul_div_cancel_left _ (by omega)]

lemma central_eq (k : ℕ) : central k = k.centralBinom := by
  induction k with
  | zero => exact Nat.centralBinom_zero.symm
  | succ k ih => rw [central, ih, step_central]

def Witness (n : ℕ) : Prop :=
  ∃ m : ℕ, 0 < m ∧ (n ≤ 66 ∨ n = 364 ∨ n = 408 ∨ m < n) ∧
    m+n ∣ m.centralBinom + n.centralBinom

lemma scan_sound {r k z n : ℕ} (test : scan r k k.centralBinom z = true)
    (low : k < n) (high : n ≤ k + r) : Witness n := by
  induction r generalizing k z with
  | zero => omega
  | succ r ih =>
    rw [scan] at test
    rw [Bool.and_eq_true, decide_eq_true_eq, step_central, central_eq] at test
    rcases eq_or_ne n (k+1) with rfl | h
    · exact ⟨z%1024,test.1.1,test.1.2.1,Nat.dvd_of_mod_eq_zero test.1.2.2⟩
    · exact ih test.2 (by omega) (by omega)

/-- Most significant 256-bit block first in this display. -/
def smallData : ℕ :=
  List.foldl (fun r d => r * 2^256 + d) 0
    [0x0000000000000000000000000000000000000000c00b81204c4b1304d0c03116,
     0x0590e83b0f02e0bc300c4320cc47170620c8330d0350803c0f4290a82b0b02d0,
     0xb8290a83115843158350d847168490e83b1304d1383f1a051148431504511841,
     0x30c4e11040104140f03d0f83f0644d0604f1405c264350d8371284b1304d0f03,
     0xd0f885218290a82b0b02d0b8590fc401044210c230ac1b0b41d0784a1982b0b0,
     0x2d13c6b1cc5714c250c432058340d42f0dc3807041108431104511847120490a,
     0xc3d1304d1384f1244a12c1605c18030501b82609c280402a084150b4532f0262,
     0xf8bf680c12c8b3394bd0680f0901d098870fc211041710c4410c441142f22880,
     0x17c4a1004110843110450f03b0f8491284b1302f1384f0f83f17441108431585,
     0x71604321c45118471283b0f02d0f83f10059198671a0691a86b050150c8330d0,
     0x3508c370e0b82c86d1b82e0bc300c4320cc350d8370e03903c10044120f43e0c,
     0x81d0781f1a8290a82b068210882324ca70982b0488f3a903248d10b82f0c0310,
     0xc81d0782f110450d436120491282208c4d13826140511ac6d0c0570c45916835,
     0x0d82d0b82f0c01c074330d0350ac2c0e0390f417104421a85f10c44050470ac2,
     0xc0b44a12c4c0982713c501443314c35060190683c0f43e16c4e13c5e0842f0c0,
     0x541cc65198271645a0701d0781f0802f14c2609c280a4270a013050151803c0f,
     0x03d0f82f0701d1044210c3a0ec4611c480fc131044210c3f13c350d8370706d2,
     0xd8b70f03d080731d05c1404311045150200b02d0b82f1104511847120350ac2c,
     0x0b42e0bc300c4be1ac4f1706e1bc141c4722f87f118380e43a0ec3c0f43e0fc4,
     0x01044210c3d0f83f048131a8b62dc350d95b2288b0e83b239cd1983f1a0c40ec,
     0x600983e0e0390e82b0b03d0f83f09841108250a82b0b02d0b82f36c311685b17,
     0x0350d85f2fc430e83b30cc43143f1f03b0541605c1810017110530683a0ec3c0,
     0x701d0fc401042110c44114461244a114bb1582b0b02d0b88214c842145f1803f,
     0x164631283b0c0400ac2c0b42e0bc301d0451184712c4c1345b1705d1784d0984,
     0xf0b82b0c02b0b0842f8bf0c031158a72a0a90f03d0f8570f83f1004110843110,
     0x4511847120491284b0d42b1384f140511d8190683e2301d2389110c440e0230e,
     0x83b0983d0f8290a82b0380f04011118471204915c431104516c5c1745e1284b1,
     0x304d1382314051148331501d0e43a0803c0f43b0f01b0701d0781f1142108823,
     0x090591204908c4b1304d2686f0ec6b2783e1b82e0bc300c4320cc3d0f8482f44,
     0xa0c8330d0350d83e0d0350d8370e0270a0290a82b2e8432f0451184745049128,
     0x4b1304d1084333051148531503f10041108431101d1183a0ec210883e0fc4010,
     0x44210c4432cb71c4810d41a2709d2789f2807a1ec7c14c7e1fc5615c58164350,
     0xd88b230610e83b1b84e13c3f1a0731d0681545615c471643e16c2b0dc2d0e43a,
     0x0ec3c0f43e0fc401044210c36114461702609c280a42a2e8ab2b0ad2b8af318c,
     0x76e9bb6f1bd4645f3383a0edc38ecd30fc2f104140741e07c20118c31ac49128,
     0x4b131233fc770f03d0f83f2c441108432d4c331093318953205f0f04d1381505,
     0x817060190686a0f41d0fc65104671c4691342b13c500b82f1903d05c33238c63,
     0x1c802041437c6f1c01315c581643f0e0390e83b0f03d0f83f100411084311045,
     0x11847120290a82b0c455158571605914c5b170cf490d9180611a865318320cc6,
     0x011c71108431105f0b42e0bc2b0c48d0e42f0ec3c0f43e0fc1110442158572d8,
     0xb72e04210c4e13ca12888b14c6d238bb1344e13c4b1445214c5417c601846218,
     0xc9d0c8330d0351806619c681a4271ac3a0ec2b0f42d0b82f1044210c440701d0,
     0xd8372f8b72e0bb0f03d0f83d2dcb814c2b0d85615c581642d0b82f0c0710f873,
     0x338350d837134531500c0340e03c101384f140430f43e150551584d10c291145,
     0x11483d0f83f1002f0701d0d045118210884915456098270a0100a82b0b02d298,
     0xa72a068160591c86c1707b0d0351384f0e063190271983d158571a859358d317,
     0x0ae118b02c4491284b1304d1384f1505515857160270a0290a82b1783a0ec3c0,
     0xf4b72e0405415110c442a04f2a8ab19949528b72e0c7419c9145092f85423856,
     0x15c583105a2f0bd2f86705085218c5318190688b230230a82b0982d0b8290a82,
     0xb0b02d198350d8ef0b02d0e83b1545615c581445214c541545617c600dc2b0e4,
     0x160ec3c0f43e0fc40104421b46e0502f0481706019140570c4591c461158330d,
     0x0350a8670ac2c0b43b0f03d0c44210c351144611c450ac2c0b4190684b1301d0,
     0xa82b0b059168231709d098330d0290a81b0701d0781f190610f83b0f0311b88b,
     0x38c992382b0b02d0b82f268310c843278372982f455160804b130231384f2984,
     0x3110452a8ab3785f450a80c03d0f83f10041108431104511847120491284b130,
     0x4d138360dc380ac1d0ec3c0bc210fc40104421707b1f05f1802b0282d0b82f0c,
     0x02e0bc300c4592b4ae2bcb02c4b23acec328cb3102d0b82f1a0691a86b088230,
     0x9025098270a0290a82b0b02d0b82f0c0310c8330d03a0ec3c0f43e0fc4010442,
     0x10c442b0de194af158561a46a164c310cc52589711c4b0fc4015c58164350d85,
     0x0310c52d8b70f0b90d8bb2f0bd2f8431483d0f83f10026108430a42a0ac2c0b4,
     0x2e0bc301304d1384f0d436168531702609c280a42a0ac2c0b4c82b05f1806118,
     0x86319065198671a03a0eca5298a726c9c2749e27ca02b4c3428b02c4b2278b42,
     0xd4b62dc310c8330d0352c46f0e04d1384f140510b82f150310c83316c9d0f89f,
     0x4783a0ec3b0f03d0f83f1044210c4136cdc2b0ad0b8be2fc310c82d2b0d908c2,
     0x40942609c280a42a0f83f100b92e8bb0f8b72e0bf084491284b1304d16c5c098,
     0x5e17c601842b0b0300c4320cc4f140340d4360dc380e43a0ec3c0f42e0fc340e,
     0x43a0ec3c2b0ad2388f24091248b31705d0fc2726064194bb2f09a1b46e1bc5c2,
     0x7ca00f03d0f83f320411081f17444114601846218c2712c311341313c150582f,
     0x1146e1bc56288350d8373f84e13c230f0451183e154491284b27c751d87730c6,
     0x91a86b1f0941b85f25c710e83b0f02609c280a42a0ac2c0b4200842208c3f100,
     0x4110843110451183a12049128430e8291384f1403f0c031050330d0350d8190e,
     0x0491284b1303705821088230901e1104507821088230884b1704e05817060192,
     0x88681384f140310c8330d05515837160591684a12c4c1ad2313c682489325095,
     0x2580f0401104813050150584c280782481605c180505f180170603a0343c0f43,
     0xe0fc40104420b02d12c4c1344e13c501705d14c330d0350d8400e43a10c44114,
     0x3d0f83f0c05717c431842b118110481d0781f0803c148350d8500b8270a0130a,
     0x8370781f0e83b0f03d17c60184271883f08c240942609c280d035050150e0350,
     0xd81a1485307855128200882b0b04f0980e03c10044330d0350b83f320410e039,
     0x0e8190f03d0f83f10041108431101c0742208c491506f280a62fc1d0781f1304,
     0xd1b8232f025148391505515838048130504c10c44268a41a01d0781d1284b128,
     0x3f13041108360dc380e43a0ec3c1284b1302f04412140af2c0350d8611585716,
     0x0230741e0982b13c290a82b0b02d190651989f0d45c1745e17c60184320b8290,
     0xc0170c83316013114130501505814060190683f100372b0691a8231b03d12010,
     0x044290a8140b02d1284b110581643b0f03d1b8531a86b0e0390f0591c0ac0dc1,
     0x505817060191b45f1bc260d8490a4110481305015098300d01d10843070330d0,
     0x2a0ac2d0b84b1304d1383d0f83f0d436108430541605c180a82b0b01c0742f10,
     0xc440c8330d0351984a12c4c1344e13c500d42313825098510a42a0f43e158570,
     0x682f1681d0c83308c691a84a12c4c0701d0781f080731d0d32e82f0c0270a087,
     0x2c0382288b1344e13c500e83d20482078140c8330d0350d8110e05d1785f2501,
     0xa0ec4508c650fc0f11045118471204912848110340d4360dc380e43a0ec3c074,
     0x1e07c200842208c240945c1745917c601a46a2f85f1801d0781f1182a1201312,
     0x8252f82f15c190685e17c1d1842d0b82f0ac2324c81170300c41d348932fc953,
     0x586e2c02b2684315c2908422104420dc26114460a42a0ac2c0b42e0bc3010c44,
     0x11446038361241112c673e0f93e8471201d1284b130170604f1406d0e8271c07,
     0x11582b0b82f0c031098330cc340d4350300d0d03a0ec2304825098530b4d5158,
     0x57160590b82f12831060331084311045118471202108855158570984f1685b17,
     0x05d1785f0b86209827288810d42b0b085218870c0310f43729459168360dc1a0,
     0xa42a0ac6112043128451304d10c440d43611c48124340d4360dc380e43a15857,
     0x10c441145615c581644a12c200b82f0c0310c83b284a20a42a0ac41108430f03,
     0xd0f83f12041080211304d1104f1406218c531942b0b02d0b82f0c0310c899268,
     0x5f180611886316898264c10c0310c8330d0350d8370e0ad330a5298a72a0254d,
     0xd4b194430c4450a82b0b02d0b82f2dc310c8330d03526c7f0e0571280b0f03d0,
     0xf84f2944a12c530cc340d4360dc380e43a130290a82b2709d278232807d2a8ab,
     0x2b035170c631cd92c8ab1a42b0b02d0b86720883198bd1185a0c4320cc340d43,
     0x6098270e43a0ec2b0b04611c480c0311f87f4e84e2b0831384f1405716059228,
     0x261588d2388f4589124893250170605c1745e17c60270340d4360dc3811c9a26,
     0xc9c2742f170330d0350d8370e0370a42a0ac3b12c4f1405c174320cc340d4571,
     0x600f110451304d1384f1204b0504b1505515831358d70a82b0b02d0b82f08422,
     0x1705d178350d8140a82b0b02d11811120300c44b130430d4361402e0bc0d0c43,
     0xd0f84d1383114051110490ec5f180c10fc403104e13c50144350d8370984a12c,
     0x4c0f03d0cc340d41f080210882308c25098270a0290a82b0b02d0b84611c130a,
     0xc1505857160591685b1705d0c4320cc340d40c0dc2d0b82f0fc401044210c443,
     0x203f158a5298a72a0732902f2542908c240942d0b82f0b0310c8330d01405416,
     0x05c181683b0f03d0bc300c432050340d4360dc120e43a0ec3c1301d1382e0bc3,
     0x00c473310c5098c71fc290a82b0b02d0b8171642c16ca80784e13c50144520f0,
     0x3d12c4c134310c8330d035084220e02f1604412833130110b44f050800c41706,
     0x0570f8490d4361304d1384f1405114853150551584d2583f074992682f084221,
     0x344e13c261d0750a42a0ac2c0b42e0bc301284b1304d1745e0d0353005d17855,
     0x3103b1384f0f86a1ac6c1b40f04011048472689b10c2b0b02d0b82f0c06d0c43,
     0x20cc340d4360dc381d82f0c0310c8330d0350d837074390c03b0f03d1244a12c,
     0x4d1386334c9e27c671a0d82f05615c580bc300c4320a82b0d4360dc380e43a0c,
     0x81d078350d88e23c901705d1783d0f83f0f84110843110451181204c3308c350,
     0xd04d1384f140852183b1b8190688b2308d2388f1284b1304d24c94254350d81d,
     0x14c54080210f03d0f85a15859168431702b0b02d0b82f0c0310c84d1384f3a85,
     0x11482e0bc300c4571284b1304d1384f140580842208c24094261184732885128,
     0x47268cf1384f348d3280a12888d238ae2bc4f0581706019068170701d0783426,
     0x89b1709d3a82d0b82f0c01d200b7198350d87b0f8c00d436260992583f174411,
     0x08430a42a0ac290a82b0b02d0b82f0c03112c4c1343513c501443b0f02715456,
     0x15c581645a16c5c1745e17c603a89e27ced15857160590380f0fc1104858164e,
     0x41a92b490481243f1509d3002b098590b823170120a42a0ac35188330e08d174,
     0x5e17c341842b0ec3d0f83f170680ac6a1ac2e0bc301203b1284302c3d0f8290a,
     0x82b1b8871185012057078330d03503c460904f1405911c0f0f81d10041108431,
     0x104511847120491281d05817138dc16c5c1f01d2dc7f38cc13086f1e88509887,
     0x0c0290a86c1b481040430fc451048a1705d1785f310c51fc802048220c842145,
     0xc21c430c41a06c1c0741303815058411384f1e079198351a08b1788d098230a0,
     0x290a82b0b02d0b82f0c04511847134350d85615c581645a16c5c0e8170f03d0f,
     0x81104813050151107b1f071248c01d0cd0b44b2184d138300c4320cc340d4360,
     0xdc381dc781e47a1ec7c2288b05c180644411446084221244a12c2b08c2d0b82f,
     0x14c541c8731f01d0c4582489e200812e88521885218892288b2308d4788d2388,
     0xf05817060190681b070c9328cb330ba158bc1705d1784315c451184703c10044,
     0x4b3882d0a82b0a42a0ac2c098270a0290a82b0b02d11c960e83b2f8bf3003f31,
     0x04110843110300c4320cc2b0d44b0f0380703f14015058171606e1bc970741d0,
     0x7c200842208c240b82f0983110c4712049128711c81d1384f080210882312813,
     0x05015214592b0ad2b82b2c01d15809028450741e07c190684b1304d0d4361288,
     0xa22c4d2183d0f8450fc0e03c100b02d1144611c3d0f83f12c411084307445118,
     0x47084491545615c581c8731d0d53583113c50128300c44d1384f1b4452741b23,
     0x41d0781f0b02d0b82f0c0310c8270a82b200931384f0b02d0441204c14054330,
     0xd0350d82f0e039048130502310843110451180d0701d07857160490c0441304d,
     0x1381505817060190681b070101843b0b82f0c0310d8451641a0b02d0b82f1244,
     0xa12c4c1342613c501c8730701d1ac290a82b0b02d054160c0270a0290a8570b8,
     0x591580f078320cc340380f0dc38108430b42e0bc300c43202434108310c8330d,
     0x0350d82f0e019280671a01204c140b02d1b81d1c071080210882327c50144521,
     0x44540f03d0f83f2384110843160591685b1704311045118910e8e8214681a453,
     0x10c430a82b0b02d0b82f1284b2384e13c350d83714c1d2649a0283d0f85f24c5,
     0x114843150290a82b1600f1284b1304d1384f1a8350d81b1901d0781f1a0690a4,
     0x2a0ac2c0b4270bc303b87b1f02b0d40f1302f0e84f1403c0f43e2709d2489328,
     0x0440f84517093250192587d1f87f34cad1984b0884d1384d2040b0300d1ac5b2,
     0x1c371bc2f248d33507410c2f114460b41d0781f080212304e13c3b1443d1b86f,
     0x0502f0c01c074330c035084270a0390e83b0f03d2fc880ac2c0b41d0bc300c43,
     0x00c4320cc340d4360dc381002b10843110171182b0c82d10c2f1142f0a42a0ac,
     0x2c0b42e0bc301441d14c430d421088231b86f098710f4290a82b0b02d0b82f0c,
     0x0192f8bf3e06f1c0710d87311c231243b12c7b190652304f238290a82b0b02d0,
     0xb82f1fc710b82f0c0310d8292ac530f8570b82f0c0bd110451182a0ac2c0b42e,
     0x0bc300c4320cc180641a0e83b0743d1a8290a82b0b02d0b82f0c0312604720c3,
     0x50d85f180610b8221141b0701d0781f080210882309025098270a0280a42a0ac,
     0x581647d1f85c0ec972784b0fc40218872e4852188b2308d158572a85910c4407,
     0x44611c2f084220b82f0c0260c8331d0882243b22c8c0683b0f03d0f83f0642a1,
     0xa46a1ac6c1b46e0841505817094190b82f0c0751e47a1ec2e0e8231341d09829,
     0x0a82b09833144290a82b0b0140b82f0c0310f83f3602b060460f8480e837134b,
     0xe110231184110843110450ac0a02c0c08c2d0b8320d0350a42a0ac2c0b42e030,
     0x300f43e0fc400d44205097260992683c0f43e120491284b13017138230902509,
     0x8551c85a1587b1f0591f87f0b42e1f0831d0430b02d458890c0850380f0f8111,
     0x384f0507326853258970b0300c0320cc340701d0781f13c500c03114c290a82b,
     0x0cc290a82b11446038451702c1001d05c3d0f8321184712049128140b02d0b82,
     0xf0c0310c8330d00f0641a0b82f0c0310c833208510c8330d025098270bc290a8,
     0x2b0b02d04813050b62dc7c0e8190b82f0f83f100410f03d0f87d314d234c2e0b,
     0xc301343f0b02d0b82f1344e13c501585714c371c8432388f368300c4320cc340,
     0xd40b0dc382f8771e00f040110481305015058290a82b09c280a42a048311903c,
     0x0f41c07440104420841d1b8951982108841108870ac2c0b42e10c441144611c3,
     0xd0c02b1ac25098272ac290a82b0b02d0b80f0c8390e83b0f019068371fc1d068,
     0x1b07021088231705d09843180290a82b0b02d0b8330b02b0742f1dc200c86f2f,
     0x0180d0471d0751d8cb0ac3b180610f81525c4b26481110451182c1384f0bc4d0,
     0x4c0b0a42a0380f10c2a0ac2c0742e1a86b084221344e13c1d1a86b14c210b02d,
     0x0b8120c0310c8330d0350d8370e0390c015058171341913c501445210c441147,
     0xf2002320811048130501537c890d4360dc8d2383e1ac351b46e134290a82b0b0,
     0x3b0f02f0f82208c330d0353102e3181f1f43b1fc800f81d0c4320cc340d4360d,
     0xc381b82f24825098e31a45d1785f2bc610b82b0682d0b8111a069080211b0350,
     0xd82b0383909c2f0f0090803f1844912861120b72dc272348e29c232f42509827,
     0x0701d0a82b0b02d0b82f2084d1381314015058173307c1102a0ac1d0882e0bc3,
     0x00c43b1082b0d44f0502c0b42e0bc300c428068220702c08c1d0d82111c1a06c,
     0x1c0741e10430090250982b240811284b1a08509c280a414060191244a12c4c13,
     0x43d0f821088200f82b0981c0742f1d0620843b0b8290a82b0b02d0b82f098270,
     0xa82b144140b05405c180642c0d0350d86713c440a0290a82b0741e07c3f10041,
     0x1081d110450bc300ac170a82b098300c4290a84105015058351304d1883c0f43,
     0xb0fc400f81410c232308d098100441204c140540a0781d13c210882309025138,
     0x4f0b4872203b0f02a0b02d048130502026099040110489d0a42a0ac2c0b42e0b,
     0xc300c40e03c100d4441142b11c480ec4a12c3b1343d0b82f14417074310c80d0,
     0x380f0d8370e04e0ac2c0b43f19c68388cb3303d1b47e1fc2f1c423148250b82f,
     0x15857060190681b0701d0781f080200841d0782a190650b82f0a0290a82b29ca,
     0x82a4aa2acac0c8070a42a0ac3f1d0350d81722c3d0f83f0f0151084311045118,
     0x47120491284b1304d13844114bd0941104813050150ac2c0b41f35c590c82317,
     0x025098271b0290a82b0b02d0b82f0c4321d82b1e02d0b82f11c19068280a42a0,
     0xd837104390e8230f02e0bc300c4290a82b0b02d0b85f20461080430581706019,
     0x1144611c481244a12c210882312c4c0986b1982f1a06f1c0710a8510e4371c42,
     0xf1cc6b1d0751b835170711c8730e8990bc771384f1407b1f07d1f87f904ac1dc,
     0x781e42b0781f0b87e1fc234f025098270d8290a82b0b02d0a888298311944f2a,
     0x8ab2b06a124261a0261bc701b0271cc1d0781f0c40e03c230902514447018541,
     0x54b72e0b90fc1b104601840d0380f0405b1705d17847170c93284b3102d1380a,
     0x1100c11821120491284b2887f33cd0298d234cd4218872200b0c861230150581,
     0x70601910c440b84611c2e1242108843134371b06b0e83b0f03d0a42a1c8cb330,
     0x2e0bc300c4431102b0d44712021088230902509857218872201c0741e07c202a,
     0x8452784f3ac6f044120e80d0380f1384f140511481907455158710942609c280,
     0xa42a1d0751d8691a85e1f86119812078140b0210882309020084501286110417,
     0x06019068460ac2c0b42e0bc300ac230b4bd12843110290a84f05c18250953a02,
     0x30380f098270a0290a82b0b02d09c2108823090250986e1bc7004c720e82b0b0,
     0x2d0b811048130501509c28098271c87310c2b0b03d0f8480c0311782e1485313,
     0xc15058170d4191685b1044210c44114140701d35059168200843d0f83f098270,
     0x5015058300ac2c0b42e034300c4321705d0942608c28188631d042248671a016,
     0x1b443110290a82b0b02d0b82f0c04d08c2c0fc4009c3010c44114460f03d2509,
     0x5318c74c0911384f0981d18c641942b0b1374e0e80c031118470681b0701d078,
     0x1f138210f8bf340350f82b2fc2d0982717c290a82b0b0200942609c280e83b0f,
     0x0350d8c3024c50e83b140300c4321645a0c843124091183e0fc2208c24094260,
     0x9c1d0a42a198210385b1702f04827068601841d138572fc3c1a83b1705d1b893,
     0x104421c02b0b02d1b8261c0711c8731ac6c098270bc290a82b0b02d0b82f1383,
     0x11402b3082d0b82f2fc4302c33088230d83707439040110a82b0502d1705d178,
     0x5f180610681b0701d0781f1f0211a86b1b06d1b8b32d0b52d9273e02f0c03110,
     0x44210c2524cbf300631b0290a82b1344e0c0310c8330d00f0d8370e0531d05e2,
     0x14220842409426078281144611c480ac8b2302e0bc21088711384f0982e1cc7d,
     0x1f87f2003e0b82f0c017234471846f1c0710742f19c200845705c591685b1705,
     0xd1785f0ac2c0b42e0bc300c41f1a0691384f18451148270541605c0b10819068,
     0x2b0b02d0b82f084220d823138260d859168500e83b14c101b83f1c0710a42a09,
     0x81d0b42e0bc1c0743b0f03d0c0311046b1a82b1b84507847170240701d0781f0,
     0x481305065198671a019068301a01d1a86b1b0380e43a0ec1e0781f0fc401041d,
     0x10c44114270a0290a82b14c543149a31c670c8260d0350d84d1384f140271485,
     0x304c140541608021088231384f178701c4721182b08c2d0c4ca32c1104813050,
     0x15170590e05b1705d0542b0d02d0b82f07c330d0330d8110481b0701d0781f10,
     0x8211c86d1b81d0a82b0b02d1384f0fc4f148531503f1004110843110882f8bf3,
     0x00170d0350d8c51701d0f451148530802108824160431685b118290a82b0782f,
     0x048e51d8af2c0350d83b1a813050150ec3c0f43e0fc401041d0988d080873a04,
     0x41144611c230901f098270a01204c140b02d0b02d0b82f0c0350d84f2c8350d8,
     0x370f83f100371084311045118290a82b0b02d0b82f0c0311284b0d04d1384f0e,
     0x05f180530843d15882170410842208c2a0ac260b42e078300c46903c2b0bc300,
     0xc4320cc711b8730d07509827050290a8170602d0b82f160140e8601842609c28,
     0x0701d0741f0b42e0bc171505a0b827048130502b1845c1785f17c60078330d0b,
     0x92e8a31f02d0b82f214591685b1702b0d85f1d0441146319065198350d8691a8,
     0x6b1405114853150551584b16043110451705d178531284b1304d1384f140671a,
     0x06907c200842208c2427ca0178673701204c141b06d1b85c1986717c1c184ad2,
     0x78130e43a0583c1705d080210888d1bc492b065088290a82b0b02d0b82f0c021,
     0x158711c80b19c68158571e0591b4d31705e0e8231841912c3f0c0140a81e07c2,
     0x00842208c24098330d03527c9a0e0570b8080f06b164431b849128471e813050,
     0x1405417060190681b0702b0b0691a86b2ec591284b130351785f2b4610842218,
     0x01d0781f09c280a42a070180b4230bc301846218c1d0480c074290a820084220,
     0x8c110482c0b42b0e0c230cd7748d92c81d1f056058240380f040112108505060,
     0x1846218c6411c481244a0701d0781f0ac500841908422168260a026080280a42,
     0xa0ac2c0b42e0bc300cc4b0f0810b81d114741545615c13158150c8330d035170,
     0x2b0b02d0b82f1ec311384f140511485f1286e1bc5615c58164170781f0802117,
     0x45e17c2f184641946619c2b0b02d0b82f0c0310c83d0f8c03a04a27019068a81,
     0xbc1d4282e0340e03c103304f09859168290a82b0b02d0b8351304d1d0902441f,
     0x1a02917c5515820048130502c0b447120490a4140ac4d1384f0d44b130230cc3,
     0x40981d0f4290a82b0b02d16059180611709f34865120be1504e13c230f03d0f8,
     0x9224c290a82b0b02d0b82f0c0310c81f0d05c180610701d1f0170a82b0b06619,
     0xc110481305015058170602d0b8371741d1eca01401c0742f11045084223081e3,
     0x102609c280a42a0ac2c0b418064290a82b1304d0e83b0501e08c4b04c260d857,
     0x160591685b17021088671b06d09819068320cc170d4360802108823138370985,
     0x8164290a85c158481244a12c1d0781f0802108810044121f0441284b1304d228,
     0x5c230430744513c14158571284b1184d138491285f180530b82f1483002c0c0c,
     0xc340d4360dc190681b0701d0783f188611146515857058170380f040110701d1,
     0x282f0440d03814054350842715c290a81c074130a4572f8611883b0601906833,
     0x1304d0c0310f87f0ac230641605c180641d0602b0b02d0b84b0841d0781f0681,
     0xb03c1004412080212107c1b8bf3002f0d850144520d0470b8150501706c1c074,
     0x190701d0b8571c026038130a411098270b41906817070300c432050150581706,
     0x0192c85f08443110450b02d0541605c1806443098270a0290a81c01c2208c310,
     0xc82614c511545615c581643b0f03d040290a82b0b02d0b82f0c019134150583e,
     0x0fc401a033238353005114848124170601904813050201344e13c500b8221f87,
     0xf06c1c208290a84f158571b86f1c06f1703f0585f1802c0b42e0bc3005015058,
     0x17060191c46a110451181c07414054160842219c4f1702609c170a42a0b82f0c,
     0x01d0c81b0701d0781706019068230902509827098290a8230b02d0b82f0681b0,
     0x701d0781f08014134ab07c4f14452020091544d1380b1144608c3b1503d0b815,
     0x0442a0ac2c0b42f0684b1301d1382609c210f81c270681703c0f43e1d82b0b02,
     0xd0b8170c04d1500f1a86b1645a0984f158170681b0380f078110481305015058,
     0x2f13c500380f10c440e04611c2d0680f18c640983313c180641a06c1c08c2308,
     0x41d0bc41108261a02f07457138201b82c0b40d0d00b0b82f0504b13017060190,
     0x68721cc74234690781511821088491284b1fc1903c100441d0781b1141d03823,
     0x09008098270a0290a8170b02d0b860058140606f1104511847120491d8772087,
     0x91e82b1f07d0f8190a849128181304d128210504d138320cc511484f15055158,
     0x570b82f0ac3e0b44311045118290a82b0b02d0b82f0c04c13415058170605f18,
     0x01d04c1405485060190884a1d8770744e13c200882309025098681384f140791,
     0xe8710b81d0781f1f0110882309025098270a029020170f43e0fc1b1041d10c44,
     0x1144605048124090602b1f47e1fc6b1705d05c070d01a118591685b170471e81,
     0x50743b0b8150681b0701d0781f0f0210882309025098270a0531505f334ce2b4,
     0x63300c130867178c3310c7430132a0a9058170544c2b8af048132c82b1e82108,
     0x8500b8430c84511847120490d85a2f8e51743d02c1d10085218433306c0e8200,
     0x385f1703f0e82b0b03d110450c047120491b01d0781f0c0c71b847044121802e,
     0x0bc231380e03c100441305014180612c8190581b070190201f0f821088230907,
     0x71a82313c1104813050150a84b1a026088731d0431d814124cc0280b0303d0f8,
     0x270a0290502b110161b42b0c81505817104190682b1141d0882305c1809c2304,
     0x8130502f1105005015058170601915c581643b1a0231484f09855158290a82b0,
     0x54161187901843128450401127c320cc150582404813050161b85b0f0150588b,
     0x1501d238611b46e248652f8bf3007b1a8290a8150c8290a84210c440701d0781,
     0xf08013178150581721c190683b2601d10c3f0f82d11c231381d30c8f2b0c631c,
     0x4f140571602717c1d0782b0c0310c84004c14054160f0350b02d0ac3d0f81305,
     0x45011835054240d8372f4b52d84704433338770f02f2180f4c0891c02b074130,
     0x50151384f1384f1401d0501505817060191604c1685b170741a82b0b01d16073,
     0x0b02d0b82f0c04d13c613888c0448e23c3d078160f83f1001007443110451184,
     0x71201d1a4090282e074950c44f140270a0290a82b1581317c150581305015058,
     0x170601d0a82b0701d1a04a1702105c0f13c502a0902a88d2381713c310c8330d,
     0x02c0d8370e0390e83b0f03d1280f2105b170131d01505814160190380f0f0110,
     0xe04f1d08f240530f06f0a8571602f1282f0b02d0b8231a8120c83305c1d0d809,
     0x0f8391685b0c0310c81204c140b8730e0810641a114490744b1304d1383002c4,
     0x511847098360504b1705d1785f0bc11048130501505813060201080f0701204c,
     0x14070120201f0641a0c0131401d15c17060290a810044121c02b0281c0300f0b,
     0x4110481305015058170380f040110482b0b42e0bc300a8731586904011140510,
     0x504f0b0170601904c1d13c470c0350d85b170520984f308690a82303450254eb,
     0x174100a82b0b00f040111304d0501a01c15058170380f0403b0c03d0f83f1842,
     0x60103d0f83d098131181903c100b8140b82f0c8310d0231701a06c1c0a82b0c0,
     0x2b0b02d1703f0b0460a41f0ac4d1380f0500d0380f03c1104813050150581b0d,
     0x8140d01d160350804b120441144611c3c098140a0290a82b0b02d1a86b1386d1,
     0xb8a7690851642d2fcad0e83b0380f0401115c41050431100e2682b04421088d2,
     0x1384f05c331f0230a82b0b02d0b8290a82b0b02d38ce93a8735d05c138272f85,
     0x114812074550980f1601d1104111821088490d04b0ac4f140651980d174691a8,
     0x6b0480e03c10028250302b094160202a130290a82b08c2d0b81115c580300d0f,
     0x01d0f807048130500b1d07515812128140c02b0b015038170600c09025098270,
     0xa0290a814054161601d0c4320c05d178100440d0b82f0c02b02c0b0300d0c031,
     0x10c0b0300d1b43507837048670241b1801d0780e03c100a81d0781d080210502,
     0x3090250f00b03006150290842b160590c00b114460380f04c090481d07817080,
     0x210c011048130500a1101b0701d0880b044120380f0ac4d0f84f11045238230f,
     0x0850683d02c1d2984f09821268471702b0b02d1301d19815028250a82f0c0190,
     0x402f0b0501c8070b0300900b09819068331401d0584f0501505817060190c812,
     0x118290a82b0b0210200919015168531501101c131b01d01c15024170380f0441,
     0xd0200910415058070602d0b80501c1305015134120301b0701d070070b805018,
     0x2b0380f040110602701c130500d10843194451184709861198ab4781d10c2b14,
     0x02d17417060190380b0b80d048071184705813050850740b0c4190681b0701d0,
     0x58070c0310200b05015018030100f0402b158150186505802018030400500801]

set_option maxRecDepth 60000 in
set_option maxHeartbeats 20000000 in
lemma table : scan 8509 0 1 smallData = true := by decide +kernel

theorem witnesses (n : ℕ) (hn : 0 < n) : Witness n := by
  rcases lt_or_ge n 8510 with lt | ge
  · have h : scan 8509 0 (0:ℕ).centralBinom smallData = true := by
      rw [Nat.centralBinom_zero]
      exact table
    exact scan_sound h hn (by omega)
  · obtain ⟨m, hm, hmn, hd⟩ := strict_rest ge
    exact ⟨m,hm,Or.inr (Or.inr (Or.inr hmn)),hd⟩

end SunModulus

namespace SunModulus

/-- Minimum among all positive witnesses for n. -/
def Least (n m : ℕ) : Prop :=
  0 < m ∧ m+n ∣ m.centralBinom + n.centralBinom ∧
    ∀ j : ℕ, 0 < j → j < m → ¬ j+n ∣ j.centralBinom + n.centralBinom

def leastTest (n m : ℕ) : Bool :=
  decide (0 < m ∧ (central m + central n) % (m+n) = 0) &&
  (List.range m).all (fun j => decide (0 < j → (central j + central n) % (j+n) ≠ 0))

lemma leastTest_iff (n m : ℕ) : leastTest n m = true ↔ Least n m := by
  unfold leastTest Least
  simp only [Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_range,
    central_eq,← Nat.dvd_iff_mod_eq_zero, ne_eq]
  tauto

/-- The two exceptions past 66 are genuine, with these exact minima. -/
theorem two_exceptions : Least 364 372 ∧ Least 408 420 := by
  rw [← leastTest_iff, ← leastTest_iff]
  decide +kernel

/-- This also answers the question about later fixed points in
the OEIS comment by Derek Orr. -/
theorem all_fixed (n : ℕ) (hn : 0 < n) :
    Least n n ↔ n ∈ [1,2,6,15,20,28,66] := by
  by_cases small : n ≤ 66
  · have r : ∀ k ∈ List.range 67, 0 < k →
        (leastTest k k = true ↔ k ∈ [1,2,6,15,20,28,66]) := by decide +kernel
    rw [← leastTest_iff]
    exact r n (List.mem_range.mpr (by omega)) hn
  have hnot : n ∉ [1,2,6,15,20,28,66] := by
    simp; omega
  refine iff_of_false (fun h => ?_) hnot
  by_cases h1 : n = 364
  · subst n
    exact two_exceptions.1.2.2 364 (by decide) (by decide) h.2.1
  by_cases h2 : n = 408
  · subst n
    exact two_exceptions.2.2.2 408 (by decide) (by decide) h.2.1
  obtain ⟨m, hm, hlt, hd⟩ := witnesses n hn
  exact h.2.2 m hm (by omega) hd

end SunModulus

theorem OMA.solution : type_of% @OMA.S_oeis_a248125.main := by
  constructor
  · intro n hn
    obtain ⟨m,hm,_,hd⟩ := SunModulus.witnesses n hn
    exact ⟨m,hm,hd⟩
  · intro n hn h1 h2
    obtain ⟨m,hm,hlt,hd⟩ := SunModulus.witnesses n (by omega)
    exact ⟨m,hm,by omega,hd⟩
