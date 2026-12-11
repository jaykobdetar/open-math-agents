import OMAStatements.S_oeis_a202054

/-!
For k = s b² with s squarefree the integral points are described exactly
by the generalized Pell equation q² + b² = s w² above the cutoff 2q > 11b.
At k = 34 this becomes the insoluble negative Pell equation.
-/

namespace OMA.S_oeis_a202054

private lemma integral {s : ℕ} (hs : Squarefree s) {a : ℚ} {n : ℤ}
    (h : (s : ℚ)*a^2 = n) : ∃ u : ℤ, (u : ℚ) = a := by
  have hs0 := hs.ne_zero
  let r := (s : ℚ)*a
  have hr : r^2 = ((s : ℤ)*n : ℤ) := by
    push_cast
    unfold r
    linear_combination (s : ℚ) * h
  have hd := congrArg Rat.den hr
  rw [Rat.den_pow, Rat.den_intCast, Nat.pow_eq_one] at hd
  have he := (Rat.den_eq_one_iff r).mp (hd.resolve_right (by decide))
  have hm : r.num^2 = (s : ℤ)*n := by
    apply Int.cast_injective (α := ℚ)
    rw [Int.cast_pow, he, hr]
  have hs' := Int.squarefree_natCast.mpr hs
  obtain ⟨u,hu⟩ := (hs'.dvd_pow_iff_dvd (by decide : 2 ≠ 0)).mp
    (show (s : ℤ) ∣ r.num^2 from ⟨n, hm⟩)
  rw [hu, Int.cast_mul, Int.cast_natCast] at he
  exact ⟨u, mul_left_cancel₀ (show (s : ℚ) ≠ 0 by exact_mod_cast hs0) he⟩

private lemma nonzero (t : ℚ) : t^2 + t - 1 ≠ 0 := by
  intro h
  have he : ((5 : ℕ) : ℤ) = (2*t+1)^2 := by
    push_cast
    linear_combination -4*h
  have hn : IsSquare (5 : ℕ) := Int.isSquare_natCast_iff.mp
    (Rat.isSquare_intCast_iff.mp ⟨2*t+1, by rw [he, sq]⟩)
  obtain ⟨a, ha⟩ := hn
  by_cases h2 : a ≤ 2 <;> nlinarith

def PellX (s b : ℕ) (q : ℤ) : ℤ :=
  s * ((q - 3*b)^2 - 5*(b : ℤ)^2)

/-- Characterization with rational t and arbitrary positive b. -/
theorem point_iff (s b : ℕ) (hs : Squarefree s) (hb : 0 < b) (x : ℤ) :
    IntegralPoint (s*b^2) x ↔
      ∃ q w : ℤ, 11*(b : ℤ) < 2*q ∧ q^2 + (b : ℤ)^2 = s*w^2 ∧ x = PellX s b q := by
  have hsp : 0 < s := Nat.pos_of_ne_zero hs.ne_zero
  have hsq : (0 : ℚ) < s := by positivity
  have hbq : (0 : ℚ) < b := by positivity
  constructor
  · rintro ⟨y, hpos, t, hx, hd⟩
    push_cast at hx hd
    have hsmall : 0 < 2*t-1 := by
      have h1 : (y : ℚ)^2 < (x : ℚ)^3 := by exact_mod_cast hpos
      exact pos_of_mul_pos_right (hd ▸ sub_pos.mpr h1) (by positivity)
    obtain ⟨u,hu⟩ := integral hs (a := b*(t+2)) (n := x+5*(s:ℤ)*b^2) (by
      push_cast
      rw [hx]
      ring)
    let q := u + 3*(b : ℤ)
    have hq : (q : ℚ) = b*(t+5) := by unfold q; push_cast; rw [hu]; ring
    let g := t^2 + t - 1
    have hg : g ≠ 0 := nonzero t
    have hy : (y : ℚ)^2 = ((s : ℚ)*b^2)^3 * g^2 * ((t+5)^2+1) := by
      rw [hx] at hd
      unfold g
      linear_combination -hd
    let v := (y : ℚ) / ((s : ℚ)^2 * b^2 * g)
    have hv : (s : ℚ)*v^2 = ((q^2+(b : ℤ)^2 : ℤ) : ℚ) := by
      unfold v
      push_cast
      rw [hq]
      field_simp
      linear_combination hy
    obtain ⟨w,hw⟩ := integral hs hv
    refine ⟨q, w, ?_, ?_, ?_⟩
    · suffices 11*(b : ℚ) < 2*q by exact_mod_cast this
      rw [hq]
      nlinarith
    · apply Int.cast_injective (α := ℚ)
      rw [← hv, Int.cast_mul, Int.cast_natCast, Int.cast_pow, hw]
    · apply Int.cast_injective (α := ℚ)
      unfold PellX
      push_cast
      rw [hx,hq]
      ring
  · rintro ⟨q,w,hq,hw,rfl⟩
    let y : ℤ := (s : ℤ)^2 * w * (q^2 - 9*q*b + 19*(b : ℤ)^2)
    have hd : (PellX s b q)^3 - y^2 = 27*(s : ℤ)^3*b^5*(2*q-11*b) := by
      unfold PellX y
      linear_combination (s : ℤ)^3 * (q^2 - 9*q*b + 19*(b : ℤ)^2)^2 * hw
    refine ⟨y, sub_pos.mp (hd.symm ▸
      (show 0 < 27*(s : ℤ)^3*b^5*(2*q-11*b) from mul_pos (by positivity) (sub_pos.mpr hq))),
      (q : ℚ)/b - 5, ?_, ?_⟩
    · unfold PellX
      push_cast
      field_simp
      ring
    · rw [← Int.cast_pow, ← Int.cast_pow, ← Int.cast_sub, hd]
      push_cast
      field_simp
      ring

/-- Multiplication by 35 - 6√34 strictly decreases the second
coordinate in absolute value, for any proposed solution. -/
private lemma no_negative_pell (q w : ℤ) (he : q^2 + 1 = 34*w^2) : False := by
  induction hw : w.natAbs using Nat.strong_induction_on generalizing q w with
  | h n ih =>
    let u := |q|
    let v := |w|
    have hu : 0 ≤ u := abs_nonneg _
    have hv : 0 ≤ v := abs_nonneg _
    have h : u^2 + 1 = 34*v^2 := by unfold u v; rwa [sq_abs, sq_abs]
    have hv1 : 1 ≤ v := by
      by_contra! hn
      have hz : v = 0 := by omega
      rw [hz] at h
      nlinarith
    have h1 : 0 < 35*v-6*u := by
      by_contra! hle
      nlinarith [mul_nonneg (show 0 ≤ 35*v+6*u by omega) (show 0 ≤ 6*u-35*v by omega)]
    have h2 : 35*v-6*u < v := by
      by_contra! hge
      nlinarith [mul_nonneg (show 0 ≤ 34*v-6*u by omega) (show 0 ≤ 34*v+6*u by omega)]
    have ht : (35*v-6*u).natAbs < n := by
      rw [← hw, ← Int.ofNat_lt, Int.natCast_natAbs, Int.natCast_natAbs, abs_of_pos h1]
      exact h2
    exact ih _ ht (35*u-204*v) (35*v-6*u) (by linear_combination h) rfl

private lemma sf34 : Squarefree (34 : ℕ) := by
  exact (Nat.squarefree_mul (by decide : Nat.Coprime 2 17)).mpr
    ⟨Nat.squarefree_two, (by norm_num : Nat.Prime 17).squarefree⟩

theorem no_34 (x : ℤ) : ¬ IntegralPoint 34 x := by
  intro hp
  obtain ⟨q,w,_,he,_⟩ := (point_iff 34 1 sf34 (by decide) x).mp (by simpa using hp)
  exact no_negative_pell q w (by simpa using he)

theorem listed34 : Listed 34 := by
  refine ⟨by decide, ?_, ?_⟩
  · rintro ⟨x,hx⟩
    by_cases h : x ≤ 5 <;> nlinarith
  · intro p hp hd
    change p ∣ 2*17 at hd
    rcases hp.dvd_mul.mp hd with h | h
    · right
      exact (Nat.prime_dvd_prime_iff_eq hp (by norm_num)).mp h
    · rw [(Nat.prime_dvd_prime_iff_eq hp (by norm_num)).mp h]
      decide

end OMA.S_oeis_a202054

open OMA.S_oeis_a202054 in
theorem OMA.disproof : ¬ (type_of% @OMA.S_oeis_a202054.main) := by
  intro h
  obtain ⟨x,hx⟩ := h 34 listed34
  exact no_34 x hx.1
