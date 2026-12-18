# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Reply owed: none (E-0143 result goes in the next reply with the reading).
- Running: drr1 derivation (K3 re-rounding residual + scale-move, Codex author, ~40 min); K2 value-split re-gates (both gate threads, ~15 min). GPUs idle by D-138.
- Next: K1 (C-0172 OP-Eq8) First test brief: step 0 CPU width-change check (stop < 20% heads differ), then one matched seed set {OP-Eq8, clean} x {s0, s1} + clean-KV PW-aware rival, <= 8 GPU-h (DEC-1218-ah); drr1 -> fresh Claude proof review; K2 re-gate -> table; then K1 KV (C-0170).
- 16K gradient (G-83): measured (E-0138 C -18.75), closed as a rule; E-0138 p4: 2K vs 4K reverses few exchanges (3/164, ~0.2% of 4-8 bit pairs, near ties) -> reading: next = derivation of clean-path vs codec-path gap -> into srp1.
- E-0140 p1: backward-free state prices RETIRED (JSD +7e-3 vs 2K backward, z 8.5).
- Method in use: none adopted. Best D1 dev evidence (MATH p12 dev, paired SE; K3 KV): state DP with Eq. 8 gradient costs, menu {2,3,4,6,8}, beats the GGA+PW rule at 7-9 MB (9.09 MB head +3.7±1.2; 7 MB group +16..+19); joint KV+state one-currency DP ties incumbents (p62: 72 -1.4, 82 +1.8, 93 +1.1, 8 seeds).
- State model (G-81): srp1 closed (same choice as Eq. 8); stb1 CLOSED negative (E-0143 p1/p2 + cause note: no norm/feature bound certifies; G-0173; DEC-1218-ag). No live state candidate -> scout batch oMK7. Eq. 8 stays baseline.
- 04:3x: E-0142 p1 DONE: fp32 vs carried 7 MB DB7 state from 4K: 65.2 vs 35.3 (+29.9 [+22.6,+37.1]); cap 31.8 vs 63.2%; layer 22 head 16 (2 bit) state norm 3,824x the fp32 rebuild (untested cause). E-0139 p2 DONE: cross terms flip 1/275 same-layer signs, but price must be per-head layer-output error (nsm1 L right on 22/35). Codex readings running. D-137 (user 04:4x): no new GPU experiments; modeling + latest-research gaps -> frontier refresh scouts/261217-1904-frontier running; state candidate -> Derivation route (DEC-1218-l).
- nsm1: review_3 valid, predictive not ready (A7 cross terms, A1 emitted read top open) -> no First test rests on it; E-0139 p2 checks A7. Directives hand-merged to D-139/140/141 (3.0 KB, check ok).
- E-0138: p2 cost tables done (E_h2048, F4_h4096); plans + decode cancelled until the same-layer sign is identifiable (E-0139 p2).
- Ruled out: stride 1 (G-44/G-51); costs from a 2-bit base (G-57 user; p64/p66/p67 collapsed: head plans -22..-42 vs gradient); head groups in state costs / plans (G-62 user; HG kept only as a data point); direct divergence at a 2-bit base (p67: cascade size); gradient costs as OUR method (DEC-1217-d, PI after G-52).
- Facts: group JSD costs work (p65 ties p62 at 82/93, -3.3 at 72); head JSD from an unquantized model has a per-layer floor from bf16 re-rounding, width signal on top small (layer 12 w2 +0.22±0.06e-5); unit sums over-predict whole JSD (0.61-0.76); state ceiling 8 bit + PW = fp32 (p60); GGA+PW paper protocol reproduced (p59).
- Math: cak1 VALID (C = unit costs + cross terms + rho; ranking certified for KV 3-4 / state 6-8 bit; A5 holds for group ranking p57; A3 holds for ranking p61). Open: eps_safe, KV side of A5, KV:state scale.
- Derivations: cak1 valid - open (ranked by decision): eps_safe (low-bit state ranking scope), KV side of A5, KV:state scale. lht1 (long-horizon state cost) under proof review_1.
- User rules: G-38 differs/same on every comparison; G-42 causes deprioritised; G-51 no stride 1; G-57 no 2-bit base.
- Armed wait: watch.py --until 19:2x (ok list in CLAUDE-session).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d. To raise with the user: CHARTER Component structure draft.

## Queue (last progress)
- [12-18 04:0x] R: G-79/G-80/G-81 STATE model first (then KV) mixed-precision models beating the best published modeling -> done when both designs are gated and the reply compares them.
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.
