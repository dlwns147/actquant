# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-17 13:5x KST (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Method in use: none adopted. Best D1 dev evidence (MATH p12 dev, paired SE; K3 KV): state DP with Eq. 8 gradient costs, menu {2,3,4,6,8}, beats the GGA+PW rule at 7-9 MB (9.09 MB pooled head +3.7±1.2, group +2.8±1.3; 7 MB group +16..+19); joint KV+state one-currency DP ties incumbents (p62: 72 -1.4, 82 +1.8, 93 +1.1, 8 seeds).
- Reply owed: none (last: PW explained; p69 fp32 smoke removes the floor).
- Running: p69 7 MB: HG7 (fp32 head costs rescaled per group+width to p65 group costs: stride 16, K3, bf16, 8 heads jointly - bundle) 53.5 vs gradient head DP 46.7 +6.9±2.2, vs gradient group DP +10.0±2.3 (s6-9); H7 (unit costs only) -8.8 / -8.8; at 9.09 MB H ties gradient (-0.8, +2.5), HG -5.6 / -1.9. Replication HG7 + DB7 seeds 14-17 and HG7s10 on gs15 (ETA ~19:45). p70 (KV units in the same fp32 currency + joint DP 72/82/93) smoke running.
- Next: if HG7 replicates, the method = fp32 unit costs + operating-point group correction, chosen by budget (H above ~9 MB, HG at 7 MB): test the switch rule at 8 / 12 MB, then the joint plan (p70).
- Ruled out: stride 1 (G-44/G-51 user); costs from a 2-bit base (G-57 user; p64/p66/p67 collapsed: head plans -22..-42 vs gradient); longer / more windows for 2-bit-base gains (p67, no signal); direct divergence at a 2-bit base (p67: cascade size); gradient costs as OUR method (DEC-1217-d, PI after G-52).
- Facts: group JSD costs work (p65 ties p62 at 82/93, -3.3 at 72); head JSD from an unquantized model has a per-layer floor from bf16 re-rounding (p68: w16 cast = w8; 2e-4 layer 0 .. 3e-5 layer 23), width signal on top small (layer 12 w2 +0.22±0.06e-5); unit sums over-predict whole JSD (0.61-0.76); state ceiling 8 bit + PW = fp32 (p60); GGA+PW paper protocol reproduced (p59).
- Math: cak1 VALID (C = unit costs + cross terms + rho; ranking certified for KV 3-4 / state 6-8 bit; A5 holds for group ranking p57; A3 holds for ranking p61). Open: eps_safe, KV side of A5, KV:state scale.
- User rules: G-38 differs/same on every comparison; G-42 causes deprioritised; G-51 no stride 1; G-57 no 2-bit base.
- Armed wait: watch.py --until 14:00 (ok list in CLAUDE-session).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d. To raise with the user: CHARTER Component structure draft.

## Queue (last progress)
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.
- 12-17 00-06h: cak1 derivation valid; p52-p62 state menu, GGA reproduction, state ceiling, one-currency DP.
- 12-16 p33-p51: corpus not score explains state gap; one-score joint wins at 82 MB only.
