import OMAStatements.S_mse_4912917

/-! Connect points by a staircase in two parabolic coordinates. The two
coordinates move on alternate intervals approaching the terminal time.
At rational abscissae the two families of arcs can meet a line at most
four times in total, by taking differences of slopes. -/

namespace ParabolicGrid

open Set Filter Topology
noncomputable section

/-- Every real number has an absolutely summable expansion over the rationals. -/
lemma expansion (x : ℝ) : ∃ q : ℕ → ℚ, HasSum (fun i => (q i : ℝ)) x := by
  obtain ⟨u, hu, hx, ht⟩ := exists_seq_strictMono_tendsto x
  choose r hr hr' using fun i : ℕ => exists_rat_btwn (hu (Nat.lt_succ_self i))
  have hlim : Tendsto (fun i => (r i : ℝ)) atTop (𝓝 x) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le ht tendsto_const_nhds
      (fun i => (hr i).le) (fun i => ((hr' i).trans (hx _)).le)
  let q : ℕ → ℚ
    | 0 => r 0
    | i+1 => r (i+1) - r i
  refine ⟨q, (hasSum_nat_add_iff' 1).mp ?_⟩
  apply (hasSum_iff_tendsto_nat_of_nonneg _ _).mpr
  · simpa only [q, Rat.cast_sub, Finset.sum_range_sub (fun i => (r i : ℝ)), Finset.sum_range_one] using (hlim.sub_const (r 0 : ℝ))
  · intro i
    simpa [q] using ((hr' i).trans (hr (i+1))).le

/-- At all times before 1, every ramp except possibly one is either 0 or 1. -/
def ramp (j : ℕ) (t : ℝ) := min 1 (max 0 (2 - 2^(j+1) * (1-t)))

lemma stair (x : ℝ) (f : ℕ → ℕ) (hf : ∀ i, i ≤ f i) :
    ∃ g : ℝ → ℝ, Continuous g ∧ g 0 = 0 ∧ g 1 = x ∧
      ∀ t : ℝ, t < 1 → ∀ n : ℕ, 2^n ≤ 1 / (1-t) → 1 / (1-t) < 2^(n+1) →
        (∀ i, f i ≠ n) → ∃ q : ℚ, g t = q := by
  obtain ⟨q, hq⟩ := expansion x
  let w (i : ℕ) (t : ℝ) := (q i : ℝ) * ramp (f i) t
  refine ⟨fun t => ∑' i, w i t, continuous_tsum (f := w) ?_ hq.summable.norm ?_, ?_, ?_, ?_⟩
  · intro i
    unfold w ramp
    fun_prop
  · intro i t
    change ‖(q i : ℝ) * ramp (f i) t‖ ≤ ‖(q i : ℝ)‖
    rw [norm_mul, Real.norm_eq_abs (ramp _ _), abs_of_nonneg (by unfold ramp; positivity)]
    exact mul_le_of_le_one_right (norm_nonneg _) (min_le_left _ _)
  · have hz (i : ℕ) : w i 0 = 0 := by
      have hp : (2 : ℝ) ≤ 2^(f i + 1) := by
        simpa using pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2)
          (show 1 ≤ f i + 1 by omega)
      simp [w, ramp, max_eq_left (sub_nonpos.mpr hp)]
    simp only [hz, tsum_zero]
  · simpa [w, ramp] using hq.tsum_eq
  · intro t ht n hl hr hn
    have ht' : 0 < 1-t := by linarith
    rw [le_div_iff₀ ht'] at hl
    rw [div_lt_iff₀ ht'] at hr
    have off (i : ℕ) (hi : n < f i) : w i t = 0 := by
      have hh := mul_le_mul_of_nonneg_right
        (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show n+1 ≤ f i from hi)) ht'.le
      have h : 2 - (2:ℝ)^(f i+1)*(1-t) ≤ 0 := by
        rw [pow_succ]; linarith
      simp [w, ramp, max_eq_left h]
    refine ⟨∑ i ∈ Finset.range n, if f i < n then q i else 0, ?_⟩
    dsimp only
    rw [tsum_eq_sum (s := Finset.range n) (fun i hi => off i (by
      have := hf i; have := hn i; simp at hi; omega)), Rat.cast_sum]
    apply Finset.sum_congr rfl
    intro i _
    split_ifs with hi
    · have hh := mul_le_mul_of_nonneg_right
        (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show f i + 1 ≤ n from hi)) ht'.le
      have h : (1:ℝ) ≤ 2 - 2^(f i+1)*(1-t) := by linarith
      simp [w, ramp, min_eq_left (h.trans (le_max_right _ _))]
    · simpa using off i (lt_of_le_of_ne (le_of_not_gt hi) (hn i).symm)

def D (x : ℝ) := ∃ r : ℚ, x = Real.sqrt 2 * (r : ℝ)

def S : Set (ℝ × ℝ) := {p |
  (Irrational p.1 ∧ Irrational p.2) ∨ D (p.2 - p.1^2) ∨ D (p.2 - (p.1^2 + p.1))}

def bend (u v : ℝ) : ℝ × ℝ :=
  let x := Real.sqrt 2 * (u-v)
  (x, x^2 + Real.sqrt 2 * u)

lemma onGrid (u v : ℝ) (h : (∃ r : ℚ, u = r) ∨ (∃ r : ℚ, v = r)) : bend u v ∈ S := by
  right
  rcases h with ⟨r,rfl⟩|⟨r,rfl⟩
  · left; exact ⟨r, by simp [bend]⟩
  · right; exact ⟨r, by dsimp [bend]; ring⟩

lemma connected : IsPathConnected S := by
  refine ⟨bend 0 0, onGrid _ _ (.inl ⟨0, by simp⟩), ?_⟩
  rintro ⟨x,y⟩ hp
  obtain ⟨u,hu,u0,u1,ur⟩ := stair ((y-x^2)/Real.sqrt 2) (fun i => 2*i) (by intro; omega)
  obtain ⟨v,hv,v0,v1,vr⟩ := stair ((y-(x^2+x))/Real.sqrt 2) (fun i => 2*i+1) (by intro; omega)
  have last : bend (u 1) (v 1) = (x,y) := by
    rw [u1, v1]
    have hs : Real.sqrt 2 ≠ 0 := by positivity
    have h : Real.sqrt 2 * ((y-x^2)/Real.sqrt 2 - (y-(x^2+x))/Real.sqrt 2) = x := by
      field_simp
      ring
    simp [bend, h, mul_div_cancel₀ _ hs]
  let g (t : unitInterval) := bend (u t) (v t)
  refine ⟨⟨⟨g, by unfold g bend; fun_prop⟩, ?_, last⟩, ?_⟩
  · change bend (u 0) (v 0) = _
    rw [u0, v0]
  · intro t
    change bend (u t) (v t) ∈ S
    rcases t.2.2.eq_or_lt with ht|ht
    · rwa [ht, last]
    have h : 1 ≤ 1 / (1 - (t:ℝ)) := by
      rw [le_div_iff₀ (by linarith : 0 < 1 - (t:ℝ))]
      linarith [t.2.1]
    obtain ⟨n,hl,hr⟩ := exists_nat_pow_near h (by norm_num : (1:ℝ)<2)
    apply onGrid
    by_cases he : n % 2 = 0
    · exact Or.inr (vr t ht n hl hr (by intro; omega))
    · exact Or.inl (ur t ht n hl hr (by intro; omega))

/-- Only zero is both rational and a rational multiple of √2. -/
lemma sparse (x : ℝ) : {r : ℚ | D ((r : ℝ)-x)}.Finite := by
  apply Set.Subsingleton.finite
  rintro r ⟨a, ha⟩ s ⟨b,hb⟩
  have h : Real.sqrt 2 * ((a-b : ℚ) : ℝ) = ((r-s : ℚ) : ℝ) := by
    push_cast
    linear_combination hb - ha
  by_cases he : a-b = 0
  · rw [he] at h
    simpa [sub_eq_zero] using h.symm
  · exact ((irrational_sqrt_two.mul_ratCast he).ne_rat _ h).elim

/-- On an affine line, the abscissae of two rational slices in the
same pencil determine the slope modulo the irrational offsets. -/
lemma secants (a b : ℝ) :
    {r : ℚ | D (a + b*r - (r:ℝ)^2)}.Finite := by
  by_cases h : ∃ r : ℚ, D (a + b*r - (r:ℝ)^2)
  · obtain ⟨r,c,hc⟩ := h
    refine ((sparse (b-r)).insert r).subset ?_
    rintro s ⟨d,hd⟩
    by_cases e : s = r
    · exact Or.inl e
    right
    refine ⟨(c-d)/(s-r), ?_⟩
    have hu : (s:ℝ)-r ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast e)
    push_cast
    field_simp
    linear_combination hc - hd
  · exact Set.finite_empty.subset fun r hr => (h ⟨r,hr⟩).elim

lemma slices (x a : ℝ) (ha : a ≠ 0) :
    {r : ℚ | ((r:ℝ)-x)/a ∈ Ioo (0:ℝ) 1}.Infinite := by
  have ho : IsOpen {z : ℝ | (z-x)/a ∈ Ioo (0:ℝ) 1} :=
    isOpen_Ioo.preimage (by fun_prop : Continuous (fun z : ℝ => (z-x)/a))
  have hm : (x+a/2-x)/a ∈ Ioo (0:ℝ) 1 := by
    rw [show (x+a/2-x)/a = 1/2 by field_simp; ring]
    norm_num
  obtain ⟨q,hq⟩ := Rat.denseRange_cast.exists_mem_open ho ⟨x+a/2,hm⟩
  exact infinite_of_mem_nhds q ((ho.preimage Rat.continuous_coe_real).mem_nhds hq)

lemma escape (x y a b : ℝ) (h : a ≠ 0 ∨ b ≠ 0) :
    ∃ t ∈ Ioo (0:ℝ) 1, (x+t*a, y+t*b) ∉ S := by
  by_contra! hc
  by_cases ha : a = 0
  · have hb := h.resolve_left (not_not.mpr ha)
    apply slices y b hb
    refine ((sparse (x^2)).union (sparse (x^2+x))).subset ?_
    intro r hr
    have hr' := hc _ hr
    rw [ha, mul_zero, add_zero, div_mul_cancel₀ _ hb, add_sub_cancel] at hr'
    exact hr'.resolve_left fun k => k.2 ⟨r,rfl⟩
  · apply slices x a ha
    let u := y-x*b/a
    let v := b/a
    refine ((secants u v).union (secants u (v-1))).subset ?_
    intro r hr
    have hr' := hc _ hr
    have he : y + ((r:ℝ)-x)/a*b = u+v*r := by unfold u v; ring
    rw [div_mul_cancel₀ _ ha, add_sub_cancel, he] at hr'
    rcases hr'.resolve_left (fun k => k.1 ⟨r,rfl⟩) with hl|hl
    · exact Or.inl hl
    · right
      change D (u + (v-1)*r - (r:ℝ)^2)
      rw [show u + (v-1)*r - (r:ℝ)^2 = u + v*r - ((r:ℝ)^2 + r) by ring]
      exact hl

end
end ParabolicGrid

theorem OMA.solution : type_of% @OMA.S_mse_4912917.main := by
  refine ⟨ParabolicGrid.S, fun _ hp => Or.inl hp, ParabolicGrid.connected, ?_⟩
  rintro ⟨x,y⟩ _ ⟨u,v⟩ _ h
  apply ParabolicGrid.escape u v (x-u) (y-v)
  simp [sub_ne_zero, Prod.mk.injEq] at *
  tauto
