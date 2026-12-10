import OMAReductions.R_oeis_a339624_R1_H2_R1_H2_R1

open OMA.S_oeis_a339624 in
set_option maxRecDepth 4096 in
private theorem check_band : ∀ (i : Fin 15) (j : Fin 20),
    ¬ Pal ((i.val + 26) ^ (j.val + 21)) := by
  unfold Pal
  decide +kernel

theorem OMA.solution : OMA.R_oeis_a339624_R1_H2_R1_H2_R1.H2 := by
  intro n k hn hN hk hK
  have h := check_band ⟨n - 26, by omega⟩ ⟨k - 21, by omega⟩
  simpa only [Fin.val_mk, Nat.sub_add_cancel (show 26 ≤ n by omega),
    Nat.sub_add_cancel hk] using h

