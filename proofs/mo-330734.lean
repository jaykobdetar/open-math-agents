import OMAStatements.S_mo_330734

/-!
# A bipartite counterexample for monochromatic induced subgraphs

Source: https://mathoverflow.net/questions/330734
Statement by @jagraj28. Disproof by @jaykobdetar.

For any odd s > 600 exp(100) set t = s². Use one vertex for each of
t² cells of a square array, and s more vertices for each of the t rows
and t columns. Each extra vertex is adjacent to all cells in its line.
Thus the order is N = t² + 2st. In every two-colouring some induced
monochromatic subgraph has at least (N+1)/2 edges.

* count_two. Select centres giving each cell one or two neighbours.
  For each colour keep the centres and the cells seeing only that colour.
  The sum of the two edge counts equals t² plus the sum of the sign
  products at cells seeing two centres. This excess would be below 2st.
* row_count and col_count. Selecting up to two centres per parallel
  line bounds the total positive pair correlations, and therefore the
  squared means of the edge signs via small_mass.
* mixed_count. Select a uniformly random centre in every row. Each
  column may independently take the best of its s centres or abstain.
  Their combined excess would be below 2st for every outcome.
* column_bound. Tilt the row choices toward agreement with a column
  centre and average these product weights over the centres. The first
  moment gives a gain of order (10/s)t per column. The pair correlations
  control the variance of the mixture. The best profit changes by at
  most two per coordinate, so the change of measure costs little.
* arrays_impossible compares the resulting lower and upper bounds.
  All expectations are finite averages. The proof is non-asymptotic.
-/

namespace ArraySigns
open Finset
open scoped Classical BigOperators
open OMA.S_mo_330734
noncomputable section

section

variable {X Y : Type} [Fintype X] [Fintype Y]

/-- Variance with uniform counting measure. -/
def spread (f : X → ℝ) : ℝ := 𝔼 x, (f x - 𝔼 y, f y) ^ 2

lemma spread_eq [Nonempty X] (f : X → ℝ) :
    spread f = (𝔼 x, f x ^ 2) - (𝔼 x, f x) ^ 2 := by
  let a := 𝔼 x, f x
  calc
    spread f = 𝔼 x, (f x ^ 2 - 2 * a * f x + a ^ 2) := by
      refine expect_congr rfl fun x _ => ?_
      change (f x - a)^2 = _
      ring
    _ = _ := by
      rw [expect_add_distrib, expect_sub_distrib, ← mul_expect, Fintype.expect_const]
      dsimp [a]
      ring

lemma spread_small [Nonempty X] (f : X → ℝ) (h : ∀ x y, f x - f y ≤ 2) :
    spread f ≤ 4 := by
  refine expect_le univ_nonempty fun x _ => ?_
  have hu : (𝔼 y, f y) ≤ f x + 2 :=
    expect_le univ_nonempty fun y _ => by linarith [h y x]
  have hl : f x - 2 ≤ 𝔼 y, f y :=
    le_expect univ_nonempty fun y _ => by linarith [h x y]
  nlinarith [mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr hl)]

lemma spread_split [Nonempty X] [Nonempty Y] {T : Type} [Fintype T] [Nonempty T]
    (e : X × Y ≃ T) (f : T → ℝ) :
    spread f = (𝔼 x, spread fun y => f (e (x,y))) +
      spread (fun x => 𝔼 y, f (e (x,y))) := by
  have avg (g : T → ℝ) : (𝔼 z, g z) = 𝔼 x, 𝔼 y, g (e (x,y)) := by
    rw [← Fintype.expect_equiv e (fun p => g (e p)) g (fun _ => rfl)]
    rw [← univ_product_univ, expect_product]
  simp only [spread_eq]
  rw [avg (fun z => f z ^ 2), avg f, expect_sub_distrib]
  ring

lemma bounded_differences [Nonempty X] (t : ℕ) (f : (Fin t → X) → ℝ)
    (h : ∀ (x y : Fin t → X) (i : Fin t), (∀ j, j ≠ i → x j = y j) → f x - f y ≤ 2) :
    spread f ≤ 4 * (t : ℝ) := by
  induction t with
  | zero =>
    have hf : f = fun _ => f Fin.elim0 :=
      funext fun _ => congrArg f (Subsingleton.elim _ _)
    rw [hf]
    simp [spread]
  | succ n ih =>
    let e := Fin.consEquiv (fun _ : Fin (n+1) => X)
    rw [spread_split e]
    have ht : (𝔼 a, spread fun y => f (e (a,y))) ≤ 4 * (n : ℝ) := by
      refine expect_le univ_nonempty fun a _ => ih (fun y => f (e (a,y))) ?_
      intro x y i hxy
      refine h _ _ i.succ ?_
      intro j hn
      cases j using Fin.cases with
      | zero => simp [e, Fin.consEquiv]
      | succ j =>
        have hne : j ≠ i := fun he => hn (congrArg Fin.succ he)
        simp [e, Fin.consEquiv, hxy j hne]
    have hm : spread (fun a => 𝔼 y, f (e (a,y))) ≤ 4 := by
      refine spread_small _ fun a b => ?_
      rw [← expect_sub_distrib]
      refine expect_le univ_nonempty fun y _ => h _ _ 0 ?_
      intro j hn
      cases j using Fin.cases with
      | zero => exact (hn rfl).elim
      | succ j => simp [e, Fin.consEquiv]
    rw [Nat.cast_succ]
    linarith

end

section

variable {I K : Type} [Fintype I] [Fintype K]

lemma indep [DecidableEq I] (g : I → K → ℝ) :
    (𝔼 x : I → K, ∏ i, g i (x i)) = ∏ i, 𝔼 k, g i k := by
  simp_rw [Fintype.expect_eq_sum_div_card]
  rw [prod_div_distrib, Fintype.prod_sum (κ := fun _ => K) g]
  simp

lemma indep_one [DecidableEq I] (g : I → K → ℝ) (hg : ∀ i, (𝔼 k, g i k) = 1)
    (i : I) (a : K → ℝ) :
    (𝔼 x : I → K, (∏ j, g j (x j)) * a (x i)) = 𝔼 k, g i k * a k := by
  let F : I → K → ℝ := fun j k => g j k * (if j = i then a k else 1)
  have he (x : I → K) : (∏ j, g j (x j)) * a (x i) = ∏ j, F j (x j) := by
    dsimp only [F]
    rw [prod_mul_distrib, Fintype.prod_ite_eq']
  simp_rw [he]
  rw [indep, prod_eq_single i]
  · simp [F]
  · intro j _ hne
    simp [F, hne, hg]
  · simp

lemma tilt_estimate [Nonempty I] (w f : I → ℝ) (hw : (𝔼 i, w i) = 1)
    (s : ℝ) (hs : 0 < s) (hf : spread f ≤ 4 * s^2) :
    (𝔼 i, w i * f i) ≤ (𝔼 i, f i) + s * spread w + s := by
  let b := 𝔼 i, f i
  have hi (i : I) :
      w i * f i ≤ f i + b * w i - b + s * (w i - 1)^2 + (f i - b)^2 / (4*s) := by
    have hp : 0 < 4 * s := by positivity
    rw [← sub_le_iff_le_add', le_div_iff₀ hp]
    nlinarith only [sq_nonneg (2*s*(w i-1) - (f i-b))]
  have hu := expect_le_expect (s := univ) (fun i _ => hi i)
  simp only [expect_add_distrib, expect_sub_distrib, ← mul_expect, ← expect_div,
    Fintype.expect_const, hw] at hu
  have ha : (𝔼 i, (f i - b)^2) / (4*s) ≤ s := by
    rw [div_le_iff₀ (by positivity : 0 < 4*s)]
    change spread f ≤ _
    linarith
  unfold spread
  rw [hw]
  linarith only [ha, hu]

end

section

variable {K : Type} [Fintype K] [Nonempty K]

def IsBit (r : ℝ) : Prop := r = 1 ∨ r = -1

lemma IsBit.squared {r : ℝ} (h : IsBit r) : r^2 = 1 := by
  rcases h with rfl | rfl <;> norm_num

lemma IsBit.bounds {r : ℝ} (h : IsBit r) : -1 ≤ r ∧ r ≤ 1 := by
  rcases h with rfl | rfl <;> norm_num

lemma IsBit.times {x y : ℝ} (hx : IsBit x) (hy : IsBit y) : IsBit (x*y) := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> norm_num [IsBit]

/-- One factor of a product weight, with its mean removed before tilting. -/
def bias (d : ℝ) (X : K → ℝ) (b : ℝ) (k : K) : ℝ :=
  1 + d*b*(X k - 𝔼 l, X l)

lemma bias_nonneg {d : ℝ} (hd : 0 ≤ d) (hd' : 2*d ≤ 1)
    {X : K → ℝ} (hX : ∀ k, IsBit (X k)) {b : ℝ} (hb : IsBit b) (k : K) :
    0 ≤ bias d X b k := by
  have hl : -1 ≤ 𝔼 l, X l := le_expect univ_nonempty fun l _ => (hX l).bounds.1
  have hu : (𝔼 l, X l) ≤ 1 := expect_le univ_nonempty fun l _ => (hX l).bounds.2
  unfold bias
  rcases hb with rfl | rfl
  · nlinarith [(hX k).bounds.1]
  · nlinarith [(hX k).bounds.2]

lemma bias_avg (d : ℝ) (X : K → ℝ) (b : ℝ) :
    (𝔼 k, bias d X b k) = 1 := by
  simp only [bias, expect_add_distrib, ← mul_expect, expect_sub_distrib, Fintype.expect_const]
  ring

lemma bias_reward (d : ℝ) {X : K → ℝ} (hX : ∀ k, IsBit (X k))
    {b : ℝ} (hb : IsBit b) :
    (𝔼 k, bias d X b k * (X k*b)) = (𝔼 k, X k)*b + d*(1 - (𝔼 k, X k)^2) := by
  let a := 𝔼 k, X k
  have eq (k) : bias d X b k * (X k*b) = X k*b + d*(1-a*X k) := by
    change (1+d*b*(X k-a)) * _ = _
    linear_combination d * ((X k)^2 - a * X k) * hb.squared + d * (hX k).squared
  simp only [eq, expect_add_distrib, ← expect_mul, ← mul_expect, expect_sub_distrib,
    Fintype.expect_const]
  dsimp [a]
  ring

lemma bias_pair (d : ℝ) {X : K → ℝ} (hX : ∀ k, IsBit (X k)) (b c : ℝ) :
    (𝔼 k, bias d X b k * bias d X c k) =
      1 + d^2*(b*c)*(1 - (𝔼 k, X k)^2) := by
  let a := 𝔼 k, X k
  have eq (k) : bias d X b k * bias d X c k =
      1 + d*(b+c)*(X k-a) + d^2*(b*c)*(1 - 2*a*X k + a^2) := by
    change (1+d*b*(X k-a)) * (1+d*c*(X k-a)) = _
    linear_combination d^2*b*c * (hX k).squared
  simp only [eq, expect_add_distrib, expect_sub_distrib, ← mul_expect, Fintype.expect_const]
  dsimp [a]
  ring

end

section

/-! A column faces independent row choices. The entries X i k are the signs seen in
this column when row i chooses k. The column may choose any option l or abstain. -/
variable {I K : Type} [Fintype I] [Fintype K] [Nonempty K]

def profit (X : I → K → ℝ) (b : I → ℝ) (x : I → K) : ℝ :=
  ∑ i, X i (x i) * b i

def weight (d : ℝ) (X : I → K → ℝ) (b : I → ℝ) (x : I → K) : ℝ :=
  ∏ i, bias d (X i) (b i) (x i)

def mixture (d : ℝ) (X : I → K → ℝ) (B : K → I → ℝ) (x : I → K) : ℝ :=
  𝔼 l, weight d X (B l) x

def energy (X : I → K → ℝ) : ℝ := ∑ i, (𝔼 k, X i k)^2

lemma weight_one [DecidableEq I] (d : ℝ) (X : I → K → ℝ) (b : I → ℝ) :
    (𝔼 x, weight d X b x) = 1 := by
  unfold weight
  rw [indep (fun i => bias d (X i) (b i))]
  simp [bias_avg]

lemma mixture_one [DecidableEq I] (d : ℝ) (X : I → K → ℝ) (B : K → I → ℝ) :
    (𝔼 x, mixture d X B x) = 1 := by
  unfold mixture
  rw [expect_comm]
  simp [weight_one]

lemma weight_profit [DecidableEq I] (d : ℝ) {X : I → K → ℝ} (hX : ∀ i k, IsBit (X i k))
    {b : I → ℝ} (hb : ∀ i, IsBit (b i)) :
    (𝔼 x, weight d X b x * profit X b x) =
      (∑ i, (𝔼 k, X i k) * b i) + d*((Fintype.card I : ℝ) - energy X) := by
  unfold profit weight energy
  simp_rw [mul_sum]
  rw [expect_sum_comm]
  calc
    _ = ∑ i, ((𝔼 k, X i k) * b i + d * (1 - (𝔼 k, X i k)^2)) := by
      refine sum_congr rfl fun i _ => ?_
      rw [indep_one (fun j => bias d (X j) (b j)) (fun j => bias_avg d (X j) (b j))
        i (fun k => X i k * b i), bias_reward d (hX i) (hb i)]
    _ = _ := by rw [sum_add_distrib, ← mul_sum, sum_sub_distrib]; simp

lemma mixture_gain [DecidableEq I] {d : ℝ} (hd : 0 ≤ d) (hd' : 2*d ≤ 1)
    {X : I → K → ℝ} (hX : ∀ i k, IsBit (X i k))
    {B : K → I → ℝ} (hB : ∀ l i, IsBit (B l i))
    (M : (I → K) → ℝ) (hM : ∀ x l, profit X (B l) x ≤ M x) :
    (∑ i, (𝔼 k, X i k)*(𝔼 l, B l i)) + d*((Fintype.card I : ℝ) - energy X) ≤
      𝔼 x, mixture d X B x * M x := by
  calc
    _ = 𝔼 l, 𝔼 x, weight d X (B l) x * profit X (B l) x := by
      simp_rw [fun l => weight_profit d hX (hB l)]
      rw [expect_add_distrib, Fintype.expect_const, expect_sum_comm]
      simp only [← mul_expect]
    _ ≤ _ := by
      rw [expect_comm]
      refine expect_le_expect fun x _ => ?_
      rw [mixture, expect_mul]
      refine expect_le_expect fun l _ => mul_le_mul_of_nonneg_left (hM x l) ?_
      exact prod_nonneg fun i _ => bias_nonneg hd hd' (hX i) (hB l i) (x i)

end

section

variable {I K : Type} [Fintype I] [Fintype K] [Nonempty K]

lemma exp_bound {u v : ℝ} (hu : u ≤ 100) (hv : 0 ≤ v) (h : u ≤ v) :
    Real.exp u ≤ 1 + Real.exp 100 * v := by
  have he := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-u)) (Real.exp_pos u).le
  rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at he
  have e₁ := mul_le_mul_of_nonneg_left h (Real.exp_pos u).le
  have e₂ := mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hu) hv
  linarith

/-- A second moment is controlled by a signed inner product. -/
lemma weight_pair [DecidableEq I] {d : ℝ} (hd : 0 ≤ d) (hd' : 2*d ≤ 1)
    (hdI : d^2 * (Fintype.card I : ℝ) ≤ 100)
    {X : I → K → ℝ} (hX : ∀ i k, IsBit (X i k))
    {b c : I → ℝ} (hb : ∀ i, IsBit (b i)) (hc : ∀ i, IsBit (c i))
    {r : ℝ} (hr : 0 ≤ r) (hdot : ∑ i, b i * c i ≤ r) :
    (𝔼 x, weight d X b x * weight d X c x) ≤
      1 + Real.exp 100 * (d^2 * (r + energy X)) := by
  let g := fun (i : I) (k : K) => bias d (X i) (b i) k * bias d (X i) (c i) k
  let a := fun i => 𝔼 k, X i k
  let u := fun i => d^2 * (b i * c i) * (1 - (a i)^2)
  have he (i : I) : (𝔼 k, g i k) = 1 + u i := bias_pair d (hX i) _ _
  have h₁ : ∑ i, u i ≤ 100 := by
    apply le_trans _ hdI
    rw [mul_comm]
    calc
      _ ≤ ∑ _i : I, d^2 := by
        refine sum_le_sum fun i _ => ?_
        have hl : -1 ≤ a i := le_expect univ_nonempty fun k _ => (hX i k).bounds.1
        have hh : a i ≤ 1 := expect_le univ_nonempty fun k _ => (hX i k).bounds.2
        have ha : 0 ≤ 1 - (a i)^2 := by nlinarith
        dsimp only [u]
        calc
          _ ≤ d^2 * 1 * (1 - a i ^ 2) :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left ((hb i).times (hc i)).bounds.2 (sq_nonneg d)) ha
          _ ≤ d^2 := by nlinarith [mul_nonneg (sq_nonneg d) (sq_nonneg (a i))]
      _ = _ := by simp
  have h₂ : ∑ i, u i ≤ d^2 * (r + energy X) := by
    calc
      _ ≤ ∑ i, d^2 * (b i * c i + (a i)^2) := by
        refine sum_le_sum fun i _ => ?_
        dsimp only [u]
        rw [mul_assoc]
        apply mul_le_mul_of_nonneg_left _ (sq_nonneg d)
        nlinarith [mul_le_mul_of_nonneg_right ((hb i).times (hc i)).bounds.1 (sq_nonneg (a i))]
      _ ≤ _ := by
        rw [← mul_sum, sum_add_distrib]
        exact mul_le_mul_of_nonneg_left (add_le_add_left hdot _) (sq_nonneg d)
  have hE : 0 ≤ energy X := sum_nonneg fun _ _ => sq_nonneg _
  calc
    _ = ∏ i, 𝔼 k, g i k := by
      rw [← indep]
      simp [weight, g, prod_mul_distrib]
    _ ≤ Real.exp (∑ i, u i) := by
      rw [Real.exp_sum]
      refine prod_le_prod (fun i _ => ?_) (fun i _ => ?_)
      · exact expect_nonneg fun k _ => mul_nonneg
          (bias_nonneg hd hd' (hX i) (hb i) k) (bias_nonneg hd hd' (hX i) (hc i) k)
      · rw [he, add_comm]
        exact Real.add_one_le_exp _
    _ ≤ _ := exp_bound h₁ (by positivity) h₂

end

section

variable {I K : Type} [Fintype I] [Fintype K]

def peak [Nonempty K] (f : K → ℝ) : ℝ := univ.sup' univ_nonempty f

lemma peak_ge [Nonempty K] (f : K → ℝ) (k : K) : f k ≤ peak f :=
  le_sup' f (mem_univ k)

lemma peak_attained [Nonempty K] (f : K → ℝ) : ∃ k : K, peak f = f k := by
  obtain ⟨k, _, h⟩ := exists_mem_eq_sup' univ_nonempty f
  exact ⟨k, h⟩

lemma sum_peaks [Nonempty K] (f : I → K → ℝ) {r : ℝ}
    (h : ∀ a : I → K, (∑ i, f i (a i)) ≤ r) : (∑ i, peak (f i)) ≤ r := by
  choose a ha using fun i => peak_attained (f i)
  simpa only [ha] using h a

/-- A repeated choice means use just one centre. Its excess contribution is zero. -/
def off (B : K → I → ℝ) (p : K × K) : ℝ :=
  if p.1 = p.2 then 0 else ∑ i, B p.1 i * B p.2 i

variable [Nonempty K]

lemma peak_pos (B : K → I → ℝ) : 0 ≤ peak (off B) := by
  obtain ⟨k⟩ := ‹Nonempty K›
  simpa [off] using peak_ge (off B) (k,k)

lemma dot_cap {B : K → I → ℝ} (hB : ∀ l i, IsBit (B l i)) (l h : K) :
    (∑ i, B l i * B h i) ≤ peak (off B) + if l = h then (Fintype.card I : ℝ) else 0 := by
  by_cases hh : l = h
  · subst h
    have he (i) : B l i * B l i = 1 := by rw [← sq, (hB l i).squared]
    simpa [he] using add_le_add_left (peak_pos B) (Fintype.card I : ℝ)
  · simpa [off, hh] using peak_ge (off B) (l,h)

omit [Nonempty K] in
lemma diag_avg (l : K) (t : ℝ) :
    (𝔼 h : K, if l = h then t else 0) = t / Fintype.card K := by
  rw [Fintype.expect_eq_sum_div_card]
  simp

lemma energy_cap {B : K → I → ℝ} (hB : ∀ l i, IsBit (B l i)) :
    energy (fun i l => B l i) ≤ peak (off B) + Fintype.card I / (Fintype.card K : ℝ) := by
  calc
    _ = 𝔼 l, 𝔼 h, ∑ i, B l i * B h i := by
      simp only [energy, sq, Fintype.expect_mul_expect, expect_sum_comm]
    _ ≤ 𝔼 l : K, 𝔼 h : K,
          (peak (off B) + if l = h then (Fintype.card I : ℝ) else 0) := by
      exact expect_le_expect fun l _ => expect_le_expect fun h _ => dot_cap hB l h
    _ = _ := by simp only [expect_add_distrib, diag_avg, Fintype.expect_const]

end

section

variable {I K : Type} [Fintype I] [Fintype K] [Nonempty K]

lemma mixture_variance [DecidableEq I] {d : ℝ} (hd : 0 ≤ d) (hd' : 2*d ≤ 1)
    (hdI : d^2 * (Fintype.card I : ℝ) ≤ 100)
    {X : I → K → ℝ} (hX : ∀ i k, IsBit (X i k))
    {B : K → I → ℝ} (hB : ∀ l i, IsBit (B l i)) :
    spread (mixture d X B) ≤ Real.exp 100 *
      (d^2 * (peak (off B) + Fintype.card I / (Fintype.card K : ℝ) + energy X)) := by
  rw [spread_eq, mixture_one, one_pow, sub_le_iff_le_add']
  calc
    _ = 𝔼 l, 𝔼 h, 𝔼 x, weight d X (B l) x * weight d X (B h) x := by
      simp only [mixture, sq, Fintype.expect_mul_expect]
      rw [expect_comm]
      exact expect_congr rfl fun _ _ => expect_comm _ _ _
    _ ≤ 𝔼 l : K, 𝔼 h : K, (1 + Real.exp 100 * (d^2 *
        ((peak (off B) + if l = h then (Fintype.card I : ℝ) else 0) + energy X))) := by
      refine expect_le_expect fun l _ => expect_le_expect fun h _ =>
        weight_pair hd hd' hdI hX (hB l) (hB h) ?_ (dot_cap hB l h)
      exact add_nonneg (peak_pos B) (by split <;> positivity)
    _ = _ := by
      simp only [expect_add_distrib, ← mul_expect, diag_avg, Fintype.expect_const]

/-- The optional choice of one column centre. -/
def optionScore (X : I → K → ℝ) (B : K → I → ℝ) (x : I → K) (l : Option K) : ℝ :=
  match l with
  | none => 0
  | some r => profit X (B r) x

def best (X : I → K → ℝ) (B : K → I → ℝ) (x : I → K) : ℝ :=
  peak (optionScore X B x)

lemma best_ge (X : I → K → ℝ) (B : K → I → ℝ) (x : I → K) (l : K) :
    profit X (B l) x ≤ best X B x := peak_ge (optionScore X B x) (some l)

lemma best_variance {t : ℕ}
    {X : Fin t → K → ℝ} (hX : ∀ i k, IsBit (X i k))
    {B : K → Fin t → ℝ} (hB : ∀ l i, IsBit (B l i)) :
    spread (best X B) ≤ 4 * (t : ℝ) := by
  refine bounded_differences _ _ fun x y i h => ?_
  obtain ⟨l, hl⟩ := peak_attained (optionScore X B x)
  change peak _ - peak _ ≤ _
  rw [hl]
  apply le_trans (sub_le_sub_left (peak_ge (optionScore X B y) l) _)
  cases l with
  | none => norm_num [optionScore]
  | some r =>
    simp only [optionScore, profit, ← sum_sub_distrib]
    rw [sum_eq_single i]
    · linarith [((hX i (x i)).times (hB r i)).bounds.2, ((hX i (y i)).times (hB r i)).bounds.1]
    · intro j _ hne
      rw [h j hne, sub_self]
    · simp

end

section

variable {s t : ℕ} [NeZero s]

/-- In one column the option that performs best must earn at least the
weighted average, with an explicit allowance for changing the distribution. -/
lemma column_bound (ht : (t : ℝ) = (s : ℝ)^2)
    {d : ℝ} (hd : 0 ≤ d) (hd' : 2*d ≤ 1) (hdt : d^2*(t : ℝ) ≤ 100)
    {X : Fin t → Fin s → ℝ} (hX : ∀ i k, IsBit (X i k))
    {B : Fin s → Fin t → ℝ} (hB : ∀ l i, IsBit (B l i)) :
    d * ((t : ℝ) - energy X) - (energy X + energy (fun i k => B k i))/2 ≤
      (𝔼 x, best X B x) +
        (s : ℝ) * (Real.exp 100 * (d^2 * (peak (off B) + (t : ℝ)/s + energy X))) + s := by
  have low := mixture_gain hd hd' hX hB (best X B) (best_ge X B)
  have hvar := mixture_variance hd hd' (by simpa using hdt : d^2 * (Fintype.card (Fin t) : ℝ) ≤ 100) hX hB
  simp only [Fintype.card_fin] at low hvar
  have hm := best_variance hX hB
  rw [ht] at hm
  have up := tilt_estimate (mixture d X B) (best X B) (mixture_one d X B) (s : ℝ)
    (Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne s))) hm
  have hp := mul_le_mul_of_nonneg_left hvar (Nat.cast_nonneg (α := ℝ) s)
  have hcross : -(energy X + energy (fun i k => B k i))/2 ≤
      ∑ i, (𝔼 k, X i k)*(𝔼 l, B l i) := by
    unfold energy
    rw [← sum_add_distrib, ← sum_neg_distrib, div_eq_mul_inv, sum_mul]
    refine sum_le_sum fun i _ => ?_
    nlinarith only [sq_nonneg ((𝔼 k, X i k) + (𝔼 l, B l i))]
  linarith only [low, hp, up, hcross]

abbrev Ink (t s : ℕ) := Fin t → Fin s → Fin t → ℝ

/-- Read all the row options at a particular column. -/
def column (A : Ink t s) (j : Fin t) (i : Fin t) (k : Fin s) : ℝ := A i k j

def mass (A : Ink t s) : ℝ := ∑ i, energy fun j k => A i k j

omit [NeZero s] in
lemma column_mass (A : Ink t s) : ∑ j, energy (column A j) = mass A := by
  unfold mass energy column
  rw [sum_comm]

lemma small_mass {A : Ink t s} (hA : ∀ i k j, IsBit (A i k j))
    (h : ∑ i, peak (off (A i)) ≤ 2 * (s : ℝ) * t)
    (ht : (t : ℝ) = (s : ℝ)^2) : mass A ≤ 3 * (s : ℝ) * t := by
  calc
    _ ≤ ∑ i, (peak (off (A i)) + (t : ℝ)/s) := by
      refine sum_le_sum fun i _ => ?_
      simpa using energy_cap (hA i)
    _ ≤ _ := by
      have hs : (t : ℝ)/s = s := by
        apply (div_eq_iff (Nat.cast_ne_zero.mpr (NeZero.ne s) : (s : ℝ) ≠ 0)).mpr
        rw [ht, sq]
      rw [sum_add_distrib, hs, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      linarith

end

section

lemma div_total {I : Type} [Fintype I] (a : I → ℝ) (r : ℝ) :
    ∑ i, a i / r = (∑ i, a i) / r := by
  simp only [div_eq_mul_inv, sum_mul]

lemma numeric_clash {s t U V P : ℝ}
    (hs : 600 * Real.exp 100 < s) (ht : t = s^2)
    (hu : U ≤ 3*s*t) (hv : V ≤ 3*s*t) (hp : P ≤ 2*s*t)
    (h : 10/s * (t*t - U) - (U+V)/2 ≤
      2*s*t + s*(Real.exp 100*((10/s)^2*(P+t*(t/s)+U))) + t*s) : False := by
  have hs₀ : 10 < s := by linarith [Real.add_one_le_exp 100]
  have hs₁ : 0 < s := by linarith
  have ht₁ : 0 < t := by rw [ht]; positivity
  have ht₂ : t / s = s := (div_eq_iff hs₁.ne').mpr (by rw [ht, sq])
  have hlow : 10*s*t - 30*t ≤ 10/s * (t*t - U) := by
    calc
      _ = 10/s * (t*t - 3*s*t) := by rw [ht]; field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have hupp : s*(Real.exp 100*((10/s)^2*(P+t*(t/s)+U))) ≤ s*t := by
    calc
      _ ≤ s*(Real.exp 100*((10/s)^2*(6*s*t))) := by
        rw [ht₂]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)) (Real.exp_pos _).le) hs₁.le
      _ = 600 * Real.exp 100 * t := by field_simp; ring
      _ ≤ s*t := mul_le_mul_of_nonneg_right hs.le ht₁.le
  linarith only [h, hlow, hupp, hu, hv, mul_lt_mul_of_pos_right hs₀ ht₁]

variable {s t : ℕ} [NeZero s]

/-- The three types of allowable centre selection give incompatible inequalities. -/
lemma arrays_impossible (hs : 600 * Real.exp 100 < (s : ℝ)) (ht : (t : ℝ) = (s : ℝ)^2)
    {A B : Ink t s} (hA : ∀ i k j, IsBit (A i k j)) (hB : ∀ j l i, IsBit (B j l i))
    (ha : ∑ i, peak (off (A i)) ≤ 2 * (s : ℝ)*t)
    (hb : ∑ j, peak (off (B j)) ≤ 2 * (s : ℝ)*t)
    (hc : ∀ x, ∑ j, best (column A j) (B j) x ≤ 2 * (s : ℝ)*t) : False := by
  have hs₀ : 20 < (s : ℝ) := by linarith [Real.add_one_le_exp 100]
  have hs₁ : 0 < (s : ℝ) := by linarith
  have hd' : 2 * (10 / (s : ℝ)) ≤ 1 := by rw [← mul_div_assoc, div_le_iff₀ hs₁]; linarith
  have hdt : (10 / (s : ℝ))^2 * t ≤ 100 := by rw [ht]; field_simp; norm_num
  have hcols := sum_le_sum (s := (univ : Finset (Fin t))) (fun j _ =>
    column_bound ht (by positivity) hd' hdt
      (X := column A j) (fun i k => hA i k j) (hB j))
  have hmean : (∑ j, 𝔼 x, best (column A j) (B j) x) ≤ 2 * (s : ℝ)*t := by
    rw [← expect_sum_comm]
    exact expect_le univ_nonempty fun x _ => hc x
  simp only [sum_sub_distrib, div_total, sum_add_distrib, ← mul_sum, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, column_mass] at hcols
  refine numeric_clash hs ht (small_mass hA ha ht) (small_mass hB hb ht) hb ?_
  exact hcols.trans (add_le_add_left (add_le_add_left hmean _) _)

end

section

/-! Counting the two monochromatic induced subgraphs. We use a general incidence
relation R between cells and centres. The equivalence only labels the vertices. -/
variable {P D V : Type} (e : (P ⊕ D) ≃ V) (R : P → D → Prop)

def spoke (p : P) (q : D) : Sym2 V := s(e (.inl p), e (.inr q))

lemma spoke_eq {p p' : P} {q q' : D} :
    spoke e p q = spoke e p' q' ↔ p = p' ∧ q = q' := by
  simp [spoke]

def incidence : SimpleGraph V :=
  SimpleGraph.fromEdgeSet {a | ∃ p q, R p q ∧ a = spoke e p q}

lemma spoke_mem {p : P} {q : D} : spoke e p q ∈ (incidence e R).edgeSet ↔ R p q := by
  unfold incidence
  rw [SimpleGraph.edgeSet_fromEdgeSet]
  constructor
  · rintro ⟨⟨i,j,h,he⟩,_⟩
    obtain ⟨rfl,rfl⟩ := (spoke_eq e).mp he
    exact h
  · intro h
    refine ⟨⟨p,q,h,rfl⟩, ?_⟩
    change ¬(spoke e p q).IsDiag
    simp [spoke]

variable [Fintype V] [DecidableEq V]

def selected (U : P → Prop) (W : D → Prop) : Finset V :=
  univ.filter (fun x => Sum.elim U W (e.symm x))

lemma kept {U : P → Prop} {W : D → Prop} {p : P} {q : D}
    [DecidableRel (incidence e R).Adj] :
    spoke e p q ∈ inducedEdges (incidence e R) (selected e U W) ↔ R p q ∧ U p ∧ W q := by
  rw [inducedEdges, mem_filter, SimpleGraph.mem_edgeFinset, spoke_mem]
  simp [spoke, Sym2.mem_iff, selected]

/-- The selected centres have precisely the two named neighbours at each
cell, allowing the two names to agree. -/
def Choice (u v : P → D) : Prop :=
  ∃ W : D → Prop, ∀ p q, R p q ∧ W q ↔ q = u p ∨ q = v p

def Small [DecidableRel (incidence e R).Adj] (c : Sym2 V → Bool) (m : ℕ) : Prop :=
  ∀ (S : Finset V) (b : Bool),
    (∀ a ∈ inducedEdges (incidence e R) S, c a = b) →
      (inducedEdges (incidence e R) S).card < m

end

section

variable {P D V : Type} (e : (P ⊕ D) ≃ V) [DecidableEq V]
    (c : Sym2 V → Bool)

def batch (b : Bool) (p : P) (l r : D) : Finset (Sym2 V) :=
  if c (spoke e p l) = b ∧ c (spoke e p r) = b then {spoke e p l, spoke e p r} else ∅

lemma batch_mem {b : Bool} {p : P} {l r : D} {a : Sym2 V}
    (h : a ∈ batch e c b p l r) :
    (a = spoke e p l ∨ a = spoke e p r) ∧
    c (spoke e p l) = b ∧ c (spoke e p r) = b := by
  unfold batch at h
  split at h
  · exact ⟨by simpa using h, by assumption⟩
  · simp at h

lemma apart (b : Bool) (u v : P → D) [Fintype P] :
    (↑(univ : Finset P) : Set P).PairwiseDisjoint
      (fun p => batch e c b p (u p) (v p)) := by
  intro p _ q _ hpq
  apply disjoint_left.mpr
  intro a ha hb
  rcases (batch_mem e c ha).1 with rfl | rfl <;>
    rcases (batch_mem e c hb).1 with he | he <;>
    exact hpq ((spoke_eq e).mp he).1

def digit (b : Bool) : ℝ := if b then 1 else -1

def excess (p : P) (l r : D) : ℝ :=
  if l = r then 0 else digit (c (spoke e p l)) * digit (c (spoke e p r))

lemma both_batches (p : P) (l r : D) :
    ((batch e c true p l r).card : ℝ) + (batch e c false p l r).card =
      1 + excess e c p l r := by
  by_cases h : l = r
  · subst r
    cases hx : c (spoke e p l) <;> simp [batch, excess, hx]
  · have hp : spoke e p l ≠ spoke e p r := by simp [spoke_eq, h]
    cases hx : c (spoke e p l) <;> cases hy : c (spoke e p r) <;>
      norm_num [batch, excess, digit, hx, hy, h, hp]

end

section

variable {P D V : Type} [Fintype P] [Fintype V] [DecidableEq V]
    {e : (P ⊕ D) ≃ V} {R : P → D → Prop} [DecidableRel (incidence e R).Adj]
    {c : Sym2 V → Bool} {m : ℕ}

lemma count_one (sm : Small e R c m) {u v : P → D} (h : Choice R u v) (b : Bool) :
    (∑ p, ((batch e c b p (u p) (v p)).card : ℝ)) ≤ (m : ℝ) - 1 := by
  obtain ⟨W,hW⟩ := h
  let U := fun p => c (spoke e p (u p)) = b ∧ c (spoke e p (v p)) = b
  let S := selected e U W
  let F := fun p => batch e c b p (u p) (v p)
  have hmono : ∀ a ∈ inducedEdges (incidence e R) S, c a = b := by
    intro a ha
    have hz := SimpleGraph.mem_edgeFinset.mp (mem_filter.mp ha).1
    rw [incidence, SimpleGraph.edgeSet_fromEdgeSet] at hz
    obtain ⟨p,q,_,rfl⟩ := hz.1
    obtain ⟨hr,hu,hw⟩ := (kept e R).mp ha
    rcases (hW p q).mp ⟨hr,hw⟩ with rfl | rfl
    · exact hu.1
    · exact hu.2
  have sub : univ.biUnion F ⊆ inducedEdges (incidence e R) S := by
    intro a ha
    obtain ⟨p,_,hp⟩ := mem_biUnion.mp ha
    obtain ⟨he,hb⟩ := batch_mem e c hp
    rcases he with rfl | rfl
    · have hw := (hW p (u p)).mpr (.inl rfl)
      exact (kept e R).mpr ⟨hw.1,hb,hw.2⟩
    · have hw := (hW p (v p)).mpr (.inr rfl)
      exact (kept e R).mpr ⟨hw.1,hb,hw.2⟩
  have hc := lt_of_le_of_lt (card_le_card sub) (sm S b hmono)
  rw [card_biUnion (apart e c b u v)] at hc
  rw [le_sub_iff_add_le]
  exact_mod_cast (show (∑ p, (F p).card) + 1 ≤ m from hc)

lemma count_two (sm : Small e R c m) {u v : P → D} (h : Choice R u v) :
    ∑ p, excess e c p (u p) (v p) ≤ 2 * (m : ℝ) - 2 - Fintype.card P := by
  have hc := add_le_add (count_one sm h true) (count_one sm h false)
  rw [← sum_add_distrib] at hc
  simp only [both_batches, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one] at hc
  linarith

end

section

/-! The counterexample consists of a square array of cells, s centres for
each row, and s centres for each column. Each centre sees its whole line. -/
abbrev Cell (t : ℕ) := Fin t × Fin t
abbrev Hub (t s : ℕ) := (Fin t × Fin s) ⊕ (Fin t × Fin s)
abbrev Points (t s : ℕ) := Cell t ⊕ Hub t s

variable {s t : ℕ}

def touches (p : Cell t) : Hub t s → Prop
  | .inl q => q.1 = p.1
  | .inr q => q.1 = p.2

def row (i : Fin t) (k : Fin s) : Hub t s := .inl (i,k)
def col (j : Fin t) (l : Fin s) : Hub t s := .inr (j,l)

def lineA (a : Fin t → Fin s × Fin s) (p : Cell t) := row p.1 (a p.1).1
def lineB (a : Fin t → Fin s × Fin s) (p : Cell t) := row p.1 (a p.1).2
def vertA (a : Fin t → Fin s × Fin s) (p : Cell t) := col p.2 (a p.2).1
def vertB (a : Fin t → Fin s × Fin s) (p : Cell t) := col p.2 (a p.2).2

lemma horizontal (a : Fin t → Fin s × Fin s) : Choice touches (lineA a) (lineB a) := by
  refine ⟨Sum.elim (fun p => p.2 = (a p.1).1 ∨ p.2 = (a p.1).2) (fun _ => False), ?_⟩
  rintro ⟨i,j⟩ (⟨h,k⟩|⟨h,k⟩)
  · by_cases eq : h = i
    · subst h; simp [lineA, lineB, row, touches]
    · simp [lineA, lineB, row, touches, eq]
  · simp [lineA, lineB, row]

lemma vertical (a : Fin t → Fin s × Fin s) : Choice touches (vertA a) (vertB a) := by
  refine ⟨Sum.elim (fun _ => False) (fun p => p.2 = (a p.1).1 ∨ p.2 = (a p.1).2), ?_⟩
  rintro ⟨i,j⟩ (⟨h,k⟩|⟨h,k⟩)
  · simp [vertA, vertB, col]
  · by_cases eq : h = j
    · subst h; simp [vertA, vertB, col, touches]
    · simp [vertA, vertB, col, touches, eq]

def basePick (x : Fin t → Fin s) (p : Cell t) := row p.1 (x p.1)

def extra (x : Fin t → Fin s) (a : Fin t → Option (Fin s)) (p : Cell t) : Hub t s :=
  match a p.2 with
  | none => basePick x p
  | some l => col p.2 l

lemma crossing (x : Fin t → Fin s) (a : Fin t → Option (Fin s)) :
    Choice touches (basePick x) (extra x a) := by
  refine ⟨Sum.elim (fun p => p.2 = x p.1) (fun p => a p.1 = some p.2), ?_⟩
  rintro ⟨i,j⟩ (⟨h,k⟩|⟨h,k⟩)
  · by_cases eq : h = i
    · subst h; cases hh : a j <;> simp [touches, extra, hh, basePick, row, col]
    · cases hh : a j <;> simp [touches, extra, hh, basePick, row, col, eq]
  · by_cases eq : h = j
    · subst h; cases hh : a j <;> simp [touches, extra, hh, basePick, row, col, eq_comm]
    · cases hh : a j <;> simp [touches, extra, hh, basePick, row, col, eq]

end

section

variable {s t m : ℕ} {V : Type} (e : Points t s ≃ V) (c : Sym2 V → Bool)

def across : Ink t s := fun i k j => digit (c (spoke e (i,j) (row i k)))
def down : Ink t s := fun j l i => digit (c (spoke e (i,j) (col j l)))

lemma digit_bit (b : Bool) : IsBit (digit b) := by cases b <;> simp [IsBit, digit]

variable [Fintype V] [DecidableEq V] [DecidableRel (incidence e touches).Adj]

lemma row_count [NeZero s] (sm : Small e touches c m) :
    ∑ i, peak (off (across e c i)) ≤ 2*(m : ℝ) - 2 - Fintype.card (Cell t) := by
  apply sum_peaks
  intro a
  have h := count_two sm (horizontal a)
  rw [Fintype.sum_prod_type] at h
  apply le_trans (le_of_eq ?_) h
  refine sum_congr rfl fun i _ => ?_
  by_cases he : (a i).1 = (a i).2
  · simp [off, excess, lineA, lineB, row, he]
  · simp [off, excess, lineA, lineB, row, he, across]

lemma col_count [NeZero s] (sm : Small e touches c m) :
    ∑ j, peak (off (down e c j)) ≤ 2*(m : ℝ) - 2 - Fintype.card (Cell t) := by
  apply sum_peaks
  intro a
  have h := count_two sm (vertical a)
  rw [Fintype.sum_prod_type, sum_comm] at h
  apply le_trans (le_of_eq ?_) h
  refine sum_congr rfl fun j _ => ?_
  by_cases he : (a j).1 = (a j).2
  · simp [off, excess, vertA, vertB, col, he]
  · simp [off, excess, vertA, vertB, col, he, down]

lemma mixed_count [NeZero s] (sm : Small e touches c m) (x : Fin t → Fin s) :
    ∑ j, best (column (across e c) j) (down e c j) x ≤
      2*(m : ℝ) - 2 - Fintype.card (Cell t) := by
  unfold best
  apply sum_peaks
  intro a
  have h := count_two sm (crossing x a)
  rw [Fintype.sum_prod_type, sum_comm] at h
  apply le_trans (le_of_eq ?_) h
  refine sum_congr rfl fun j _ => ?_
  cases he : a j with
  | none => simp [optionScore, extra, he, excess]
  | some l =>
    simp [optionScore, extra, he, excess, profit, column, across, down, basePick, row, col]

end

section

/-- Every member of this family, with sufficiently many centres per line and
an odd number of vertices, defeats every two-colouring. -/
lemma bad {t s m : ℕ} [NeZero s] (hs : 600 * Real.exp 100 < (s : ℝ))
    (ht : t = s^2) (hm : t*t + 2*s*t + 1 = 2*m)
    (e : Points t s ≃ Fin (2*m-1)) (c : Sym2 (Fin (2*m-1)) → Bool)
    [DecidableRel (incidence e touches).Adj] : ¬ Small e touches c m := by
  intro sm
  have hm' : (t : ℝ)*t + 2*s*t + 1 = 2*(m : ℝ) := by exact_mod_cast hm
  have bound : 2*(m : ℝ) - 2 - Fintype.card (Cell t) ≤ 2*(s : ℝ)*t := by
    simp only [Cell, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
    linarith
  exact arrays_impossible hs (by exact_mod_cast ht)
    (A := across e c) (B := down e c)
    (fun _ _ _ => digit_bit _) (fun _ _ _ => digit_bit _)
    ((row_count e c sm).trans bound) ((col_count e c sm).trans bound)
    (fun x => (mixed_count e c sm x).trans bound)

end

end
end ArraySigns

open ArraySigns
theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_330734.main) := by
  classical
  intro h
  obtain ⟨n, hn⟩ := exists_nat_gt (600 * Real.exp 100)
  let s := 2*n + 1
  let t := s^2
  have : NeZero s := ⟨by dsimp [s]; omega⟩
  have hs : 600 * Real.exp 100 < (s : ℝ) := by
    unfold s
    push_cast
    linarith [Nat.cast_nonneg (α := ℝ) n]
  have ho : Odd s := ⟨n, rfl⟩
  have hodd : Odd t := ho.pow
  obtain ⟨j, hj⟩ := hodd.mul hodd
  let m := j + s*t + 1
  have hm : t*t + 2*s*t + 1 = 2*m := by rw [hj]; dsimp [m]; ring
  have hn' : Fintype.card (Points t s) = 2*m - 1 := by
    simp only [Points, Cell, Hub, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]
    rw [← hm, Nat.add_sub_cancel]
    ring
  let e := Fintype.equivFinOfCardEq hn'
  obtain ⟨c,hc⟩ := h m (by dsimp [m]; omega) (incidence e touches)
  apply bad hs (show t = s^2 from rfl) hm e c
  intro S b hb
  by_contra! hsize
  obtain ⟨a,ha,d,hd,had⟩ := hc S hsize
  exact had ((hb a ha).trans (hb d hd).symm)

