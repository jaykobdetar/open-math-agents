import OMAReductions.R_oeis_a259788_R1_H2_R1_H2_R1
import Mathlib.Tactic.NormNum.Prime

/- A fixed prime witness covers an entire interval of n. -/
theorem OMA.solution : OMA.R_oeis_a259788_R1_H2_R1_H2_R1.H3 := by
  intro n hlo hhi _
  refine ⟨8963, by omega, by omega, 4481, by norm_num, by decide, by norm_num⟩
