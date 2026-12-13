import OMAStatements.S_oeis_a242365
import Mathlib

/-!
The positive Kimberling array (A242365), including the parity conjecture.
For the cumulative set through depth d we adjoin one nonpositive integer.
The enlarged set at depth d+2 is a disjoint union of two affine copies
from depths d+1 and d. They account for even and odd entries separately.
-/

namespace Kimberling
open Finset OMA.S_oeis_a242365

def edges (s : Finset ℤ) :=
  s.image (fun x => 2*x) ∪ s.image (fun x => 1-x) ∪ s.image (fun x => 2-x)

def B (n : ℕ) := (step n).2

lemma fresh (n : ℕ) : B (n+1) = B n ∪ edges (step n).1 := by
  unfold B
  rw [step]
  exact union_sdiff_self_eq_union

lemma reach (n : ℕ) : edges (B n) ⊆ B (n+1) := by
  induction n with
  | zero => decide
  | succ n ih =>
    have e : B (n+1) = B n ∪ (step (n+1)).1 := by rw [B, step]; rfl
    rw [fresh (n+1)]
    have h : edges (B (n+1)) = edges (B n) ∪ edges (step (n+1)).1 := by
      rw [e]
      ext
      simp only [edges, image_union, mem_union]
      tauto
    rw [h]
    exact union_subset_union ih (by rfl)

lemma grow (n : ℕ) (x : ℤ) (hx : x ∈ B n) :
    2*x ∈ B (n+1) ∧ 1-x ∈ B (n+1) ∧ 2-x ∈ B (n+1) := by
  refine ⟨reach n ?_, reach n ?_, reach n ?_⟩ <;>
    simp only [edges, mem_union, mem_image] <;> grind

def S : ℕ → Finset ℤ
  | 0 => {0,1}
  | 1 => {-1,0,1,2}
  | n+2 => (S (n+1)).image (fun x => 2*x) ∪ (S n).image (fun x => 1-2*x)

lemma dbl (n : ℕ) (x : ℤ) (hx : x ∈ S n) : 2*x ∈ S (n+1) := by
  cases n with
  | zero => exact (by decide : ∀ y ∈ S 0, 2*y ∈ S 1) x hx
  | succ n => rw [S]; exact mem_union_left _ (mem_image_of_mem _ hx)

lemma turn (n : ℕ) (x : ℤ) (hx : x ∈ S n) : 1-2*x ∈ S (n+2) := by
  rw [S]; exact mem_union_right _ (mem_image_of_mem _ hx)

lemma stable (n : ℕ) : ∀ x ∈ S n,
    x ∈ S (n+1) ∧ -x ∈ S (n+1) ∧ 1-x ∈ S (n+1) ∧ (2 ≤ n → 2-x ∈ S (n+1)) := by
  induction n using Nat.twoStepInduction with
  | zero => decide
  | one => decide
  | more n h k =>
    intro x hx
    rw [S] at hx
    rcases mem_union.mp hx with hx | hx
    · obtain ⟨a, ha, rfl⟩ := mem_image.mp hx
      obtain ⟨hb, hc, hd, _⟩ := k a ha
      exact ⟨dbl _ _ hb, by convert dbl _ _ hc using 1; ring, turn _ _ ha,
         fun _ => by convert dbl _ _ hd using 1; ring⟩
    · obtain ⟨a, ha, rfl⟩ := mem_image.mp hx
      obtain ⟨hb, hc, hd, _⟩ := h a ha
      exact ⟨turn _ _ hb, by convert turn _ _ hd using 1; ring,
        by convert dbl _ _ (k a hb).1 using 1; ring,
        fun _ => by convert turn _ _ hc using 1; ring⟩

end Kimberling


namespace Kimberling
open Finset OMA.S_oeis_a242365

lemma fromBall (n : ℕ) (x : ℤ) (hx : x ∈ B (n+1)) :
    ∃ y ∈ B n, x=y ∨ x=2*y ∨ x=1-y ∨ x=2-y := by
  have sub : (step n).1 ⊆ B n := by
    cases n with
    | zero => decide
    | succ n => unfold B; rw [step]; exact subset_union_right
  rw [fresh] at hx
  rcases mem_union.mp hx with h | h
  · exact ⟨x,h,.inl rfl⟩
  simp only [edges,mem_union,mem_image] at h
  rcases h with ((⟨y,hy,rfl⟩|⟨y,hy,rfl⟩)|⟨y,hy,rfl⟩) <;> exact ⟨y,sub hy,by tauto⟩

lemma inside (n : ℕ) : B n ⊆ S n := by
  induction n with
  | zero => decide
  | succ n ih =>
    by_cases hn : 2 ≤ n
    · intro x hx
      obtain ⟨y,hy,he⟩ := fromBall n x hx
      obtain ⟨a,_,c,d⟩ := stable n y (ih hy)
      rcases he with rfl|rfl|rfl|rfl
      · exact a
      · exact dbl n y (ih hy)
      · exact c
      · exact d hn
    · interval_cases n <;> decide

/-- The only inserted point is just below the real lower bound. -/
def extra : ℕ → ℤ
  | 0 => 0
  | d+1 => -2^d

lemma outside (n : ℕ) : extra n ∉ B n := by
  have b (d : ℕ) : ∀ x ∈ B (d+1), 1-2^d ≤ x ∧ x ≤ 2^(d+1) := by
    induction d with
    | zero => decide
    | succ d ih =>
      intro x hx
      obtain ⟨y,hy,he⟩ := fromBall _ _ hx
      have := ih y hy
      simp only [pow_succ] at *
      rcases he with rfl|rfl|rfl|rfl <;> omega
  cases n with
  | zero => decide
  | succ n => rw [extra]; intro h; have := b n _ h; omega

lemma pole (d : ℕ) : (2:ℤ)^d ∈ B d := by
  induction d with
  | zero => decide
  | succ d ih => rw [pow_succ']; exact (grow _ _ ih).1

lemma augmented (n : ℕ) : S n = insert (extra n) (B n) := by
  induction n using Nat.twoStepInduction with
  | zero => decide
  | one => decide
  | more n h k =>
    have e : extra (n+2) = 2 * extra (n+1) := by rw [extra,extra,pow_succ]; ring
    have t : 1-2*extra n ∈ B (n+2) := by
      cases n with
      | zero => decide
      | succ n =>
        rw [extra]
        convert (grow _ _ (grow _ _ (pole (n+1))).2.1).2.2 using 1
        rw [pow_succ]; ring
    apply Subset.antisymm
    · intro x hx
      rw [S, h, k] at hx
      simp only [mem_union,mem_image,mem_insert] at hx
      rcases hx with ⟨y,rfl|hy,rfl⟩|⟨y,rfl|hy,rfl⟩
      · exact mem_insert.mpr (.inl e.symm)
      · exact mem_insert.mpr (.inr (grow _ _ hy).1)
      · exact mem_insert.mpr (.inr t)
      · exact mem_insert.mpr (.inr (grow _ _ (grow _ _ hy).1).2.1)
    · apply insert_subset (s := B (n+2)) _ (inside _)
      rw [e]
      exact dbl _ _ (by rw [k]; exact mem_insert_self _ _)

end Kimberling


namespace Kimberling
open Finset OMA.S_oeis_a242365

def count (s : Finset ℤ) (P : ℤ → Prop) [DecidablePred P] := (s.filter P).card

lemma splitCount (n : ℕ) (P : ℤ → Prop) [DecidablePred P] :
    count (S (n+2)) P = count (S (n+1)) (fun x => P (2*x)) +
      count (S n) (fun x => P (1-2*x)) := by
  unfold count
  rw [S, filter_union, filter_image, filter_image, card_union_of_disjoint,
    card_image_of_injective _ (by intro a b h; dsimp only at h; omega),
    card_image_of_injective _ (by intro a b h; dsimp only at h; omega)]
  apply disjoint_left.mpr
  intro x hx hy
  obtain ⟨a,_,rfl⟩ := mem_image.mp hx
  obtain ⟨b,_,he⟩ := mem_image.mp hy
  omega

lemma same (s : Finset ℤ) {P Q : ℤ → Prop} [DecidablePred P] [DecidablePred Q]
    (h : ∀ x, P x ↔ Q x) : count s P = count s Q := by
  unfold count
  congr 1
  ext x
  simp only [mem_filter,h]

def side (b : Bool) (x : ℤ) : Prop := if b then 0 < x else x ≤ 0
instance (b : Bool) : DecidablePred (side b) := fun x => by unfold side; infer_instance

lemma halves (n : ℕ) : ∀ b, count (S n) (side b) = Nat.fib (n+2) := by
  induction n using Nat.twoStepInduction with
  | zero => decide
  | one => decide
  | more n h k =>
    intro b
    rw [splitCount,
      same _ (Q := side b) (by intro x; cases b <;> simp [side]; omega),
      same (S n) (Q := side (!b)) (by intro x; cases b <;> simp [side] <;> omega),
      k, h, add_comm, ← Nat.fib_add_two]

lemma sizes (n : ℕ) : (S n).card = 2*Nat.fib (n+2) := by
  have h := card_filter_add_card_filter_not (s := S n) (fun x => 0 < x)
  rw [← h]
  change count (S n) (fun x => 0 < x) + count (S n) (fun x => ¬ 0 < x) = _
  rw [same _ (Q := side true) (by simp [side]),
    same _ (P := fun x => ¬ 0 < x) (Q := side false) (by simp [side]), halves, halves, two_mul]

lemma zeroCount (s : Finset ℤ) {P : ℤ → Prop} [DecidablePred P]
    (h : ∀ x, ¬ P x) : count s P = 0 := by simp [count,h]

lemma evens (n : ℕ) : count (S (n+1)) (fun x => 0 < x ∧ x%2=0) = Nat.fib (n+2) := by
  cases n with
  | zero => decide
  | succ n =>
    rw [splitCount, same _ (Q := side true) (by intro x; simp [side]),
      halves, zeroCount _ (by intro x; omega), add_zero]

lemma signedOdd (n : ℕ) : count (S (n+2)) (fun x => x%2=1) = 2*Nat.fib (n+2) := by
  rw [splitCount, zeroCount _ (by intro x; omega), zero_add, ← sizes]
  simp [count]

end Kimberling


namespace Kimberling
open Finset OMA.S_oeis_a242365

lemma increment (n : ℕ) (P : ℤ → Prop) [DecidablePred P] :
    count (B n) P + count (g (n+2)) P = count (B (n+1)) P := by
  have he : B (n+1) = B n ∪ g (n+2) := by simp only [g,B]; rw [step]; rfl
  unfold count
  rw [he,filter_union,card_union_of_disjoint]
  apply disjoint_left.mpr
  intro x hx hy
  have h := (mem_filter.mp hy).1
  change x ∈ edges (step n).1 \ B n at h
  exact (mem_sdiff.mp h).2 (mem_filter.mp hx).1

lemma without (n : ℕ) (P : ℤ → Prop) [DecidablePred P] (h : ¬ P (extra n)) :
    count (B n) P = count (S n) P := by simp [count, augmented, filter_insert, h]

lemma noPos (n : ℕ) : extra n ≤ 0 := by
  cases n <;> simp [extra]

lemma posSize (n : ℕ) : count (B n) (fun x => 0 < x) = Nat.fib (n+2) := by
  rw [without _ _ (not_lt.mpr (noPos n))]
  exact halves _ true

lemma posEven (n : ℕ) :
    count (B (n+1)) (fun x => 0 < x ∧ x%2=0) = Nat.fib (n+2) := by
  rw [without _ _ (fun h => (not_lt.mpr (noPos _)) h.1), evens]

lemma degree (n : ℕ) : count (g (n+2)) (fun x => 0 < x) = Nat.fib (n+1) := by
  have h := increment n (fun x => 0 < x)
  rw [posSize, posSize, Nat.fib_add_two (n := n+1)] at h
  exact Nat.add_left_cancel (h.trans (Nat.add_comm _ _))

lemma length (n : ℕ) : (row (n+2)).card = Nat.fib (n+1) := by
  rw [row,card_image_of_injOn]
  · exact degree n
  intro x hx y hy he
  have := (mem_filter.mp hx).2
  have := (mem_filter.mp hy).2
  dsimp only at he; omega

/-- Kimberling's second conjecture in A242365, for all rows from the third. -/
theorem parity (n : ℕ) :
    ((row (n+3)).filter Even).card = Nat.fib (n+1) ∧
    ((row (n+3)).filter Odd).card = Nat.fib n := by
  have h := increment (n+1) (fun x => 0 < x ∧ x%2=0)
  rw [posEven, posEven, Nat.fib_add_two (n := n+1)] at h
  have he : ((row (n+3)).filter Even).card = Nat.fib (n+1) := by
    rw [row, filter_image, card_image_of_injOn, filter_filter]
    · refine (same _ (Q := fun x => 0 < x ∧ x%2=0) ?_).trans ?_
      · intro x; simp only [Nat.even_iff]; omega
      · exact Nat.add_left_cancel (h.trans (Nat.add_comm _ _))
    intro x hx y hy e
    have := (mem_filter.mp (mem_filter.mp hx).1).2
    have := (mem_filter.mp (mem_filter.mp hy).1).2
    dsimp only at e; omega
  have hc := card_filter_add_card_filter_not (s := row (n+3)) Even
  simp only [Nat.not_even_iff_odd] at hc
  rw [he, length (n+1), Nat.fib_add_two] at hc
  exact ⟨he, Nat.add_left_cancel (hc.trans (Nat.add_comm _ _))⟩

end Kimberling


namespace Kimberling
open Finset OMA.S_oeis_a242365

/-- The signed version (A242364) has twice as many entries in each row from the second. -/
theorem signed (n : ℕ) : (g (n+2)).card = 2*Nat.fib (n+1) := by
  have c (d : ℕ) : (B d).card + 1 = 2*Nat.fib (d+2) := by
    rw [← sizes, augmented, card_insert_of_notMem (outside d)]
  have h := increment n (fun _ => True)
  simp [count] at h
  have a := c n
  have b := c (n+1)
  rw [Nat.fib_add_two (n := n+1)] at b
  change (B (n+1)).card + 1 = 2 * (Nat.fib (n+1) + Nat.fib (n+2)) at b
  omega

lemma oddBall (d : ℕ) : count (B (d+2)) (fun x => x%2=1) = 2*Nat.fib (d+2) := by
  rw [without, signedOdd]
  rw [extra, pow_succ]
  omega

/-- The corrected signed parity formula begins in the fourth row.
    In row three the extra point has just changed parity. -/
theorem signedParity (n : ℕ) :
    ((g (n+4)).filter Even).card = 2*Nat.fib (n+2) ∧
    ((g (n+4)).filter Odd).card = 2*Nat.fib (n+1) := by
  have h := increment (n+2) (fun x => x%2=1)
  rw [oddBall,oddBall,Nat.fib_add_two (n := n+1),mul_add] at h
  have ho : ((g (n+4)).filter Odd).card = 2*Nat.fib (n+1) := by
    refine (same _ (Q := fun x => x%2=1) (fun _ => Int.odd_iff)).trans ?_
    exact Nat.add_left_cancel (h.trans (Nat.add_comm _ _))
  have hc := card_filter_add_card_filter_not (s := g (n+4)) Odd
  simp only [Int.not_odd_iff_even] at hc
  rw [ho, signed (n+2), Nat.fib_add_two (n := n+1), mul_add] at hc
  exact ⟨Nat.add_left_cancel hc, ho⟩

theorem third : ((g 3).filter Even).card = 1 ∧ ((g 3).filter Odd).card = 1 := by
  decide

end Kimberling

theorem OMA.solution : type_of% @OMA.S_oeis_a242365.main := by
  intro n hn
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  exact Kimberling.length k

