import OMAStatements.S_oeis_a201278

/-!
The x and d equations force a norm identity over the rationals.
Clearing denominators only changes valuations by even numbers.
-/

namespace OMA.S_oeis_a201278

private lemma clear_denominators {k : ℕ} {u v : ℚ} (h : (k : ℚ) = u^2 + v^2) :
    ∃ D : ℕ, D ≠ 0 ∧ ∃ a b : ℕ, k * D^2 = a^2 + b^2 := by
  refine ⟨u.den * v.den, mul_ne_zero u.den_ne_zero v.den_ne_zero,
    u.num.natAbs * v.den, v.num.natAbs * u.den, ?_⟩
  apply Nat.cast_injective (R := ℤ)
  push_cast
  rw [mul_pow, mul_pow, mul_pow, sq_abs, sq_abs]
  apply Int.cast_injective (α := ℚ)
  push_cast
  rw [h, ← Rat.mul_den_eq_num, ← Rat.mul_den_eq_num]
  ring

private lemma prime_condition {k : ℕ} (hk : Squarefree k)
    (u v : ℚ) (h : (k : ℚ) = u^2 + v^2) : Allowed k := by
  obtain ⟨D, hd, hrep⟩ := clear_denominators h
  intro p hp hpk
  have : Fact p.Prime := ⟨hp⟩
  have hm : p ∈ (k*D^2).primeFactors :=
    Nat.mem_primeFactors.mpr ⟨hp, dvd_mul_of_dvd_left hpk _, mul_ne_zero hk.ne_zero (pow_ne_zero _ hd)⟩
  have hf : padicValNat p k = 1 := by
    rw [← Nat.factorization_def k hp, Nat.factorization_eq_one_of_squarefree hk hp hpk]
  have h3 : p % 4 ≠ 3 := by
    intro he
    have hv := Nat.eq_sq_add_sq_iff.mp hrep p hm he
    rw [padicValNat.mul hk.ne_zero (pow_ne_zero _ hd), hf, padicValNat.pow] at hv
    obtain ⟨a, ha⟩ := hv
    omega
  have := hp.eq_two_or_odd
  omega

/-- No primitivity or approximation hypothesis is needed for this direction. -/
theorem parameter_allowed {x y k : ℕ} (hy : 0 < y)
    (h : QuadraticParameter x y k) : Allowed k := by
  obtain ⟨_, hsf, B, t, c, _, hc, hx, hd⟩ := h
  let g := t^2 + t - 1
  have he : (y : ℚ)^2 = B^3 * g^2 * ((t+5)^2 + 1) := by
    rw [hx] at hd
    unfold g
    linear_combination -hd
  let z := (k : ℚ) * c * B * g / y
  apply prime_condition hsf (z*(t+5)) z
  have hy' : (y : ℚ) ≠ 0 := by positivity
  unfold z
  field_simp
  rw [he, hc]
  ring

/- The converse shows that the prime restriction is sharp even on the
   primary extremal points. Keep the denominator b fixed and multiply by
   a positive Pell unit until x³ and y² are sufficiently close. -/

private lemma nonsquare {k : ℕ} (hk : 1 < k) (hs : Squarefree k) : ¬ IsSquare k := by
  rintro ⟨x, hx⟩
  have he : IsUnit x := hs x (show x*x ∣ k by rw [hx])
  rw [Nat.isUnit_iff.mp he] at hx
  omega

private lemma large_norm {k a b : ℕ} (hk : 1 < k) (hn : ¬ IsSquare k)
    (hab : k = a^2 + b^2) (N : ℕ) :
    ∃ u w : ℕ, N ≤ u ∧ 0 < w ∧ u^2 + b^2 = k*w^2 := by
  obtain ⟨e,hx,hy⟩ := Pell.Solution₁.exists_pos_of_not_isSquare
    (show (0 : ℤ) < k by omega) (mt Int.isSquare_natCast_iff.mp hn)
  let X := e.x.toNat
  let Y := e.y.toNat
  have hX : 1 < X := by unfold X; omega
  have hY : 0 < Y := by unfold Y; omega
  have hp : (X : ℤ)^2 - (k : ℤ)*Y^2 = 1 := by
    unfold X Y
    rw [Int.toNat_of_nonneg (by omega), Int.toNat_of_nonneg (by omega)]
    exact e.prop
  induction N with
  | zero => exact ⟨a, 1, by omega, by decide, by simpa using hab.symm⟩
  | succ N ih =>
    obtain ⟨u,w,hu,hw,huw⟩ := ih
    refine ⟨u*X+k*w*Y, u*Y+w*X, ?_, by positivity, ?_⟩
    · have := Nat.le_mul_of_pos_right u (show 0 < X by omega)
      have : 0 < k*w*Y := by positivity
      omega
    · apply Nat.cast_injective (R := ℤ)
      push_cast
      have hz : (u : ℤ)^2 + (b : ℤ)^2 = (k : ℤ)*w^2 := by exact_mod_cast huw
      linear_combination ((u : ℤ)^2 - k*(w : ℤ)^2) * hp + hz

private def ClosePoint (k x : ℕ) : Prop :=
  ∃ y : ℕ, y^2 < x^3 ∧ x^3 < y^2 + y ∧ QuadraticParameter x y k

private lemma construct {k b T w : ℕ} (hk : 1 < k) (hs : Squarefree k)
    (hb : 0 < b) (hw : 0 < w) (ht : b < T) (hbig : 54*k^3*b^5 < T)
    (hn : (T+5*b)^2 + b^2 = k*w^2) : ∃ x, ClosePoint k x := by
  let x := k * (T^2 + 4*b*T - b^2)
  let y := k * (T^2 + T*b - b^2) * (k*w)
  let d := 27*k^3*b^5*(2*T-b)
  have ha : b^2 ≤ T*b := by nlinarith
  have ha' : b^2 ≤ 4*b*T := by nlinarith
  have hx : (x : ℚ) = k * ((T : ℚ)^2 + 4*b*T - (b : ℚ)^2) := by
    unfold x
    rw [Nat.cast_mul, Nat.cast_sub (by omega)]
    push_cast
    rfl
  have hy : (y : ℚ) = k * ((T : ℚ)^2 + T*b - (b : ℚ)^2) * (k*w) := by
    unfold y
    push_cast [Nat.cast_sub (show b^2 ≤ T^2 + T*b by omega)]
    rfl
  have hd : (d : ℚ) = 27*(k : ℚ)^3*(b : ℚ)^5*(2*T-b) := by
    unfold d
    push_cast [Nat.cast_sub (show b ≤ 2*T by omega)]
    rfl
  have hq : (x : ℚ)^3 - (y : ℚ)^2 = d := by
    rw [hx, hy, hd]
    have hn' : ((T : ℚ)+5*b)^2 + (b : ℚ)^2 = (k : ℚ)*w^2 := by exact_mod_cast hn
    linear_combination (k : ℚ)^3 * ((T : ℚ)^2 + T*b - (b : ℚ)^2)^2 * hn'
  have he : x^3 = y^2 + d := by
    exact_mod_cast (sub_eq_iff_eq_add'.mp hq)
  have hdy : d < y := calc
    d ≤ 27*k^3*b^5*(2*T) := Nat.mul_le_mul_left _ (Nat.sub_le _ _)
    _ = 54*k^3*b^5*T := by ring
    _ < T^2 := by rw [sq T]; exact Nat.mul_lt_mul_of_pos_right hbig (by omega)
    _ ≤ T^2 + T*b - b^2 := by omega
    _ ≤ k * (T^2 + T*b - b^2) := Nat.le_mul_of_pos_left _ (by omega)
    _ ≤ y := Nat.le_mul_of_pos_right _ (by positivity)
  have hd0 : 0 < d := by
    have : 0 < 2*T - b := by omega
    unfold d
    positivity
  refine ⟨x,y, by omega, by omega, hk, hs, (k : ℚ)*b^2, (T : ℚ)/b, b,
    by positivity, rfl, ?_, ?_⟩
  · rw [hx]
    field_simp
  · rw [hq, hd]
    field_simp

private lemma exists_close {k : ℕ} (hk : 1 < k) (hs : Squarefree k) (h : Allowed k) :
    ∃ x, ClosePoint k x := by
  have hn := nonsquare hk hs
  have hrep : ∃ a b : ℕ, k = a^2 + b^2 := by
    apply Nat.eq_sq_add_sq_iff.mpr
    intro p hp hm
    obtain ⟨hp', hd, _⟩ := Nat.mem_primeFactors.mp hp
    have := h p hp' hd
    omega
  obtain ⟨a,b,hab⟩ := hrep
  have hb : 0 < b := by
    by_contra! he
    exact hn ⟨a, by simpa [show b = 0 by omega, sq] using hab⟩
  obtain ⟨u,w,hu,hw,huv⟩ := large_norm hk hn hab (54*k^3*b^5 + 6*b + 1)
  apply construct (T := u-5*b) hk hs hb hw (by omega) (by omega)
  rwa [Nat.sub_add_cancel (by omega)]

private lemma scale_down {k u v h : ℕ} (hh : 1 < h)
    (hc : (h^3*v)^2 < (h^2*u)^3) (he : (h^2*u)^3 < (h^3*v)^2 + h^3*v)
    (hp : QuadraticParameter (h^2*u) (h^3*v) k) : ClosePoint k u := by
  have hh0 : 0 < h := by omega
  rw [mul_pow, mul_pow, ← pow_mul, ← pow_mul] at hc he
  have hlt : v^2 < u^3 := Nat.lt_of_mul_lt_mul_left hc
  have hle : h^3*v ≤ h^6*v :=
    Nat.mul_le_mul_right _ (Nat.pow_le_pow_right hh0 (by decide))
  have hhi : u^3 < v^2 + v := by
    apply Nat.lt_of_mul_lt_mul_left (a := h^6)
    rw [mul_add]
    exact lt_of_lt_of_le he (Nat.add_le_add_left hle _)
  obtain ⟨hk,hs,B,t,c,hB,hc',hx,hd⟩ := hp
  refine ⟨v, hlt, hhi, hk, hs, B/(h:ℚ)^2, t, c/h, by positivity, ?_, ?_, ?_⟩
  · rw [hc', div_pow, mul_div_assoc]
  · push_cast at hx
    field_simp
    linear_combination hx
  · push_cast at hd
    field_simp
    linear_combination hd

/-- Exact characterization, including existence of a primary extremal point. -/
theorem parameter_iff {k : ℕ} (hk : 1 < k) (hs : Squarefree k) :
    (∃ x y, PrimaryExtremal x y ∧ QuadraticParameter x y k) ↔ Allowed k := by
  classical
  constructor
  · rintro ⟨x,y,h,hq⟩
    exact parameter_allowed h.2.1 hq
  intro h
  have hex := exists_close hk hs h
  let x := Nat.find hex
  obtain ⟨y, hlt, hhi, hp⟩ := Nat.find_spec hex
  have hx : 0 < x := by
    by_contra! hf
    have hz : Nat.find hex = 0 := Nat.eq_zero_of_le_zero hf
    simp [hz] at hlt
  have hy : 0 < y := by
    by_contra! hf
    simp [Nat.eq_zero_of_le_zero hf] at hhi
  refine ⟨x, y, ⟨hx, hy, hlt.ne', hlt.trans_le (Nat.le_add_right _ _), hhi, ?_⟩, hp⟩
  rintro n hn ⟨⟨u,hu⟩,⟨v,hv⟩⟩
  change Nat.find hex = n^2*u at hu
  have hu0 : 0 < u := Nat.pos_of_mul_pos_left (hu ▸ hx : 0 < n^2*u)
  have hu' : u < Nat.find hex := by
    rw [hu]
    exact lt_mul_of_one_lt_left hu0 (by nlinarith)
  apply Nat.find_min hex hu'
  rw [hu, hv] at hlt hhi hp
  exact scale_down hn hlt hhi hp

end OMA.S_oeis_a201278

theorem OMA.solution : type_of% @OMA.S_oeis_a201278.main := by
  intro x y k h hq
  exact (OMA.S_oeis_a201278.parameter_iff hq.1 hq.2.1).mp ⟨x,y,h,hq⟩
