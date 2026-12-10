import OMAReductions.R_oeis_a259788_R1_H2_R1_H2_R1
import Mathlib.Tactic.NormNum.Prime

/- A fixed prime witness covers an entire interval of n. -/
theorem OMA.solution : OMA.R_oeis_a259788_R1_H2_R1_H2_R1.H2 := by
  intro n hlo hhi _
  refine ⟨4919, by omega, by omega, 2459, by norm_num, by decide, by norm_num⟩
