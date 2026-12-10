import OMAReductions.R_oeis_a081515_R1_H2_R1_H2_R1
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Tactic.IntervalCases

private def triangular (n : ℕ) := n * (n + 1) / 2

private def trialPrime (q : ℕ) : Bool :=
  (decide (2 ≤ q)) && (List.range' 2 (q.sqrt - 1)).all (fun d => decide (q % d ≠ 0))

private theorem trialSound {q : ℕ} (h : trialPrime q = true) : q.Prime := by
  rw [trialPrime, Bool.and_eq_true] at h
  rw [Nat.prime_def_le_sqrt]
  refine ⟨of_decide_eq_true h.1, ?_⟩
  intro d hd hdq hdiv
  have hm : d ∈ List.range' 2 (q.sqrt - 1) := by
    rw [List.mem_range'_1]
    omega
  exact of_decide_eq_true (List.all_eq_true.mp h.2 d hm) (Nat.dvd_iff_mod_eq_zero.mp hdiv)


/- Each interval has an explicit prime witness. The kernel checks trial division. -/
private theorem exists_in_block (n q : ℕ) (hq : trialPrime q = true)
    (hl : triangular n ≤ q) (hu : q ≤ triangular n + n / 4) :
    ∃ r : ℕ, r.Prime ∧ triangular n ≤ r ∧ r ≤ triangular n + n / 4 :=
  ⟨q, trialSound hq, hl, hu⟩

set_option maxRecDepth 10000 in
private theorem block1001 (n : ℕ) (hl : 1001 ≤ n) (hu : n ≤ 1010) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1001 501503 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1002 502507 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1003 503543 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1004 504521 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1005 505523 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1006 506531 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1007 507557 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1008 508549 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1009 509549 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1010 510569 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1011 (n : ℕ) (hl : 1011 ≤ n) (hu : n ≤ 1020) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1011 511573 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1012 512579 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1013 513593 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1014 514621 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1015 515621 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1016 516643 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1017 517711 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1018 518689 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1019 519691 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1020 520717 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1021 (n : ℕ) (hl : 1021 ≤ n) (hu : n ≤ 1030) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1021 521743 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1022 522757 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1023 523777 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1024 524801 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1025 525839 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1026 526853 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1027 527881 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1028 528911 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1029 529939 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1030 530969 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1031 (n : ℕ) (hl : 1031 ≤ n) (hu : n ≤ 1040) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1031 531997 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1032 533033 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1033 534073 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1034 535099 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1035 536141 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1036 537169 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1037 538247 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1038 539261 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1039 540283 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1040 541339 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1041 (n : ℕ) (hl : 1041 ≤ n) (hu : n ≤ 1050) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1041 542371 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1042 543407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1043 544451 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1044 545497 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1045 546547 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1046 547583 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1047 548629 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1048 549683 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1049 550733 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1050 551801 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1051 (n : ℕ) (hl : 1051 ≤ n) (hu : n ≤ 1060) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1051 552833 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1052 553897 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1053 554951 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1054 556007 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1055 557041 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1056 558109 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1057 559157 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1058 560213 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1059 561277 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1060 562333 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1061 (n : ℕ) (hl : 1061 ≤ n) (hu : n ≤ 1070) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1061 563401 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1062 564457 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1063 565517 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1064 566617 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1065 567649 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1066 568723 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1067 569797 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1068 570851 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1069 571933 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1070 572993 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1071 (n : ℕ) (hl : 1071 ≤ n) (hu : n ≤ 1080) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1071 574061 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1072 575129 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1073 576203 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1074 577279 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1075 578353 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1076 579427 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1077 580513 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1078 581597 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1079 582677 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1080 583753 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1081 (n : ℕ) (hl : 1081 ≤ n) (hu : n ≤ 1090) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1081 584849 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1082 585911 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1083 587017 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1084 588073 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1085 589159 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1086 590243 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1087 591341 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1088 592429 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1089 593507 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1090 594617 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1091 (n : ℕ) (hl : 1091 ≤ n) (hu : n ≤ 1100) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1091 595687 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1092 596779 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1093 597889 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1094 598967 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1095 600071 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1096 601187 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1097 602257 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1098 603389 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1099 604477 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1100 605551 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1101 (n : ℕ) (hl : 1101 ≤ n) (hu : n ≤ 1110) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1101 606653 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1102 607769 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1103 608857 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1104 609979 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1105 611069 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1106 612173 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1107 613279 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1108 614387 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1109 615497 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1110 616639 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1111 (n : ℕ) (hl : 1111 ≤ n) (hu : n ≤ 1120) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1111 617717 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1112 618833 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1113 619967 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1114 621059 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1115 622177 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1116 623291 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1117 624419 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1118 625529 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1119 626663 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1120 627773 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1121 (n : ℕ) (hl : 1121 ≤ n) (hu : n ≤ 1130) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1121 628909 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1122 630017 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1123 631133 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1124 632251 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1125 633377 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1126 634511 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1127 635639 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1128 636761 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1129 637909 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1130 639043 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1131 (n : ℕ) (hl : 1131 ≤ n) (hu : n ≤ 1140) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1131 640151 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1132 641279 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1133 642419 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1134 643547 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1135 644687 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1136 645833 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1137 646957 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1138 648097 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1139 649261 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1140 650387 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1141 (n : ℕ) (hl : 1141 ≤ n) (hu : n ≤ 1150) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1141 651517 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1142 652657 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1143 653797 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1144 654943 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1145 656113 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1146 657233 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1147 658379 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1148 659531 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1149 660683 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1150 661849 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1151 (n : ℕ) (hl : 1151 ≤ n) (hu : n ≤ 1160) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1151 662999 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1152 664133 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1153 665293 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1154 666437 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1155 667631 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1156 668747 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1157 669913 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1158 671063 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1159 672223 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1160 673381 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1161 (n : ℕ) (hl : 1161 ≤ n) (hu : n ≤ 1170) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1161 674551 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1162 675713 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1163 676883 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1164 678037 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1165 679207 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1166 680377 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1167 681539 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1168 682697 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1169 683873 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1170 685039 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1171 (n : ℕ) (hl : 1171 ≤ n) (hu : n ≤ 1180) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1171 686209 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1172 687383 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1173 688561 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1174 689761 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1175 690919 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1176 692089 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1177 693257 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1178 694457 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1179 695621 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1180 696793 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1181 (n : ℕ) (hl : 1181 ≤ n) (hu : n ≤ 1190) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1181 697973 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1182 699157 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1183 700339 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1184 701527 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1185 702707 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1186 703897 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1187 705079 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1188 706267 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1189 707459 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1190 708647 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1191 (n : ℕ) (hl : 1191 ≤ n) (hu : n ≤ 1200) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1191 709843 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1192 711041 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1193 712237 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1194 713417 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1195 714619 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1196 715811 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1197 717011 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1198 718241 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1199 719413 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1200 720607 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1201 (n : ℕ) (hl : 1201 ≤ n) (hu : n ≤ 1210) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1201 721843 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1202 723029 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1203 724211 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1204 725423 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1205 726619 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1206 727823 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1207 729037 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1208 730237 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1209 731447 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1210 732673 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1211 (n : ℕ) (hl : 1211 ≤ n) (hu : n ≤ 1220) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1211 733867 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1212 735083 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1213 736357 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1214 737507 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1215 738721 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1216 739943 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1217 741163 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1218 742381 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1219 743591 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1220 744811 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1221 (n : ℕ) (hl : 1221 ≤ n) (hu : n ≤ 1230) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1221 746033 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1222 747259 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1223 748481 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1224 749701 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1225 750929 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1226 752177 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1227 753383 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1228 754627 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1229 755861 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1230 757067 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1231 (n : ℕ) (hl : 1231 ≤ n) (hu : n ≤ 1240) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1231 758299 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1232 759547 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1233 760769 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1234 762001 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1235 763237 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1236 764471 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1237 765707 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1238 766943 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1239 768191 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1240 769421 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1241 (n : ℕ) (hl : 1241 ≤ n) (hu : n ≤ 1250) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1241 770663 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1242 771917 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1243 773147 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1244 774427 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1245 775639 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1246 776887 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1247 778153 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1248 779377 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1249 780631 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1250 781883 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1251 (n : ℕ) (hl : 1251 ≤ n) (hu : n ≤ 1260) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1251 783131 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1252 784379 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1253 785641 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1254 786887 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1255 788153 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1256 789407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1257 790693 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1258 791927 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1259 793181 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1260 794449 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1261 (n : ℕ) (hl : 1261 ≤ n) (hu : n ≤ 1270) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1261 795703 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1262 796967 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1263 798221 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1264 799481 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1265 800759 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1266 802019 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1267 803287 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1268 804553 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1269 805843 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1270 807089 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1271 (n : ℕ) (hl : 1271 ≤ n) (hu : n ≤ 1280) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1271 808361 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1272 809629 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1273 810907 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1274 812179 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1275 813493 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1276 814741 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1277 816019 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1278 817291 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1279 818561 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1280 819853 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1281 (n : ℕ) (hl : 1281 ≤ n) (hu : n ≤ 1290) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1281 821131 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1282 822407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1283 823703 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1284 824977 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1285 826271 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1286 827549 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1287 828829 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1288 830117 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1289 831407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1290 832703 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1291 (n : ℕ) (hl : 1291 ≤ n) (hu : n ≤ 1300) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1291 833999 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1292 835313 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1293 836573 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1294 837887 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1295 839161 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1296 840457 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1297 841793 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1298 843067 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1299 844351 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1300 845653 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1301 (n : ℕ) (hl : 1301 ≤ n) (hu : n ≤ 1310) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1301 846953 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1302 848269 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1303 849571 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1304 850879 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1305 852167 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1306 853477 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1307 854801 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1308 856099 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1309 857407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1310 858707 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1311 (n : ℕ) (hl : 1311 ≤ n) (hu : n ≤ 1320) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1311 860029 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1312 861347 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1313 862649 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1314 863959 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1315 865301 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1316 866623 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1317 867913 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1318 869233 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1319 870547 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1320 871867 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1321 (n : ℕ) (hl : 1321 ≤ n) (hu : n ≤ 1330) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1321 873209 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1322 874537 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1323 875837 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1324 877169 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1325 878489 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1326 879817 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1327 881141 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1328 882461 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1329 883807 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1330 885127 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1331 (n : ℕ) (hl : 1331 ≤ n) (hu : n ≤ 1340) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1331 886453 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1332 887819 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1333 889123 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1334 890459 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1335 891797 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1336 893117 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1337 894503 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1338 895799 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1339 897133 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1340 898477 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1341 (n : ℕ) (hl : 1341 ≤ n) (hu : n ≤ 1350) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1341 899831 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1342 901169 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1343 902501 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1344 903841 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1345 905189 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1346 906539 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1347 907891 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1348 909239 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1349 910577 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1350 911947 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1351 (n : ℕ) (hl : 1351 ≤ n) (hu : n ≤ 1360) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1351 913279 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1352 914629 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1353 915991 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1354 917353 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1355 918733 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1356 920053 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1357 921407 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1358 922781 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1359 924139 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1360 925487 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1361 (n : ℕ) (hl : 1361 ≤ n) (hu : n ≤ 1370) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1361 926843 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1362 928223 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1363 929573 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1364 930931 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1365 932303 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1366 933671 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1367 935059 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1368 936401 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1369 937777 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1370 939157 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1371 (n : ℕ) (hl : 1371 ≤ n) (hu : n ≤ 1380) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1371 940523 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1372 941879 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1373 943273 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1374 944651 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1375 946003 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1376 947377 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1377 948767 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1378 950149 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1379 951553 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1380 952921 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1381 (n : ℕ) (hl : 1381 ≤ n) (hu : n ≤ 1390) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1381 954277 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1382 955657 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1383 957037 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1384 958423 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1385 959809 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1386 961201 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1387 962587 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1388 963973 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1389 965357 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1390 966751 (by decide +kernel) (by decide) (by decide)

set_option maxRecDepth 10000 in
private theorem block1391 (n : ℕ) (hl : 1391 ≤ n) (hu : n ≤ 1400) :
    ∃ q : ℕ, q.Prime ∧ triangular n ≤ q ∧ q ≤ triangular n + n / 4 := by
  interval_cases n
  · exact exists_in_block 1391 968137 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1392 969533 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1393 970927 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1394 972319 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1395 973727 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1396 975133 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1397 976513 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1398 977923 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1399 979313 (by decide +kernel) (by decide) (by decide)
  · exact exists_in_block 1400 980711 (by decide +kernel) (by decide) (by decide)

theorem OMA.solution : OMA.R_oeis_a081515_R1_H2_R1_H2_R1.H3 := by
  intro n hn hN
  by_cases h1001 : n < 1011
  · exact block1001 n (by omega) (by omega)
  by_cases h1011 : n < 1021
  · exact block1011 n (by omega) (by omega)
  by_cases h1021 : n < 1031
  · exact block1021 n (by omega) (by omega)
  by_cases h1031 : n < 1041
  · exact block1031 n (by omega) (by omega)
  by_cases h1041 : n < 1051
  · exact block1041 n (by omega) (by omega)
  by_cases h1051 : n < 1061
  · exact block1051 n (by omega) (by omega)
  by_cases h1061 : n < 1071
  · exact block1061 n (by omega) (by omega)
  by_cases h1071 : n < 1081
  · exact block1071 n (by omega) (by omega)
  by_cases h1081 : n < 1091
  · exact block1081 n (by omega) (by omega)
  by_cases h1091 : n < 1101
  · exact block1091 n (by omega) (by omega)
  by_cases h1101 : n < 1111
  · exact block1101 n (by omega) (by omega)
  by_cases h1111 : n < 1121
  · exact block1111 n (by omega) (by omega)
  by_cases h1121 : n < 1131
  · exact block1121 n (by omega) (by omega)
  by_cases h1131 : n < 1141
  · exact block1131 n (by omega) (by omega)
  by_cases h1141 : n < 1151
  · exact block1141 n (by omega) (by omega)
  by_cases h1151 : n < 1161
  · exact block1151 n (by omega) (by omega)
  by_cases h1161 : n < 1171
  · exact block1161 n (by omega) (by omega)
  by_cases h1171 : n < 1181
  · exact block1171 n (by omega) (by omega)
  by_cases h1181 : n < 1191
  · exact block1181 n (by omega) (by omega)
  by_cases h1191 : n < 1201
  · exact block1191 n (by omega) (by omega)
  by_cases h1201 : n < 1211
  · exact block1201 n (by omega) (by omega)
  by_cases h1211 : n < 1221
  · exact block1211 n (by omega) (by omega)
  by_cases h1221 : n < 1231
  · exact block1221 n (by omega) (by omega)
  by_cases h1231 : n < 1241
  · exact block1231 n (by omega) (by omega)
  by_cases h1241 : n < 1251
  · exact block1241 n (by omega) (by omega)
  by_cases h1251 : n < 1261
  · exact block1251 n (by omega) (by omega)
  by_cases h1261 : n < 1271
  · exact block1261 n (by omega) (by omega)
  by_cases h1271 : n < 1281
  · exact block1271 n (by omega) (by omega)
  by_cases h1281 : n < 1291
  · exact block1281 n (by omega) (by omega)
  by_cases h1291 : n < 1301
  · exact block1291 n (by omega) (by omega)
  by_cases h1301 : n < 1311
  · exact block1301 n (by omega) (by omega)
  by_cases h1311 : n < 1321
  · exact block1311 n (by omega) (by omega)
  by_cases h1321 : n < 1331
  · exact block1321 n (by omega) (by omega)
  by_cases h1331 : n < 1341
  · exact block1331 n (by omega) (by omega)
  by_cases h1341 : n < 1351
  · exact block1341 n (by omega) (by omega)
  by_cases h1351 : n < 1361
  · exact block1351 n (by omega) (by omega)
  by_cases h1361 : n < 1371
  · exact block1361 n (by omega) (by omega)
  by_cases h1371 : n < 1381
  · exact block1371 n (by omega) (by omega)
  by_cases h1381 : n < 1391
  · exact block1381 n (by omega) (by omega)
  exact block1391 n (by omega) hN
