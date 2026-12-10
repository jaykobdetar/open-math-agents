import OMAReductions.R_oeis_a259788_R1_H2_R1_H2_R1
import Mathlib.Tactic.NormNum.Prime

/- A fixed prime witness covers an entire interval of n. -/
theorem OMA.solution : OMA.R_oeis_a259788_R1_H2_R1_H2_R1.H1 := by
  intro n hlo hhi _
  by_cases h886 : n ≤ 886
  · refine ⟨887, by omega, by omega, 443, by norm_num, by decide, by norm_num⟩
  by_cases h1618 : n ≤ 1618
  · refine ⟨1619, by omega, by omega, 809, by norm_num, by decide, by norm_num⟩
  refine ⟨3203, by omega, by omega, 1601, by norm_num, by decide, by norm_num⟩
