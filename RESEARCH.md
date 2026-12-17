# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-17 13:5x KST (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Method in use: none adopted. Best D1 dev evidence (MATH p12 dev, paired SE; K3 KV): state DP with Eq. 8 gradient costs, menu {2,3,4,6,8}, beats the GGA+PW rule at 7-9 MB (9.09 MB pooled head +3.7±1.2, group +2.8±1.3; 7 MB group +16..+19); joint KV+state one-currency DP ties incumbents (p62: 72 -1.4, 82 +1.8, 93 +1.1, 8 seeds).
- Reply owed: none (last 18:5x: GPU use, p72 launched on saved MATH generations per G-63).
- Running: p71 done: failure = long-decode wandering (wrong answers 94-96% cap hits; cap rate H7 0.60 > DB7 0.51 > HG7 0.44 = accuracy order); WikiText whole JSD cannot order the plans (s16 HG7 < H7 < DB7). p72 (teacher-forced JSD on saved MATH generations, by position), p73 (why HG7 wins: hybrid plans HX1017 / HX0 accuracy + factor separation), p74 (deployment-exact PW replay path for costs; smoke waiting for GPU 7). p70 stopped (G-65). Data point only: HG7 beats gradient head DP in 3 seed sets (+6.9/+8.1/+8.3).
- Next: STATE ONLY until a state method is settled (G-65): from p71/p72/p73, a head-level cost that orders H7 < DB7 < HG7 at 4.45 bits; rebuild head DP; accuracy vs gradient head DP at 4.45 / 5.78 bits. No KV+state work before that.
- Ruled out: stride 1 (G-44/G-51 user); costs from a 2-bit base (G-57 user; p64/p66/p67 collapsed: head plans -22..-42 vs gradient); head groups in state costs / plans (G-62 user; HG kept only as a data point); longer / more windows for 2-bit-base gains (p67, no signal); direct divergence at a 2-bit base (p67: cascade size); gradient costs as OUR method (DEC-1217-d, PI after G-52); WikiText whole-plan JSD as the low-bit selector (p71 partial).
- Facts: group JSD costs work (p65 ties p62 at 82/93, -3.3 at 72); head JSD from an unquantized model has a per-layer floor from bf16 re-rounding (p68: w16 cast = w8; 2e-4 layer 0 .. 3e-5 layer 23), width signal on top small (layer 12 w2 +0.22±0.06e-5); unit sums over-predict whole JSD (0.61-0.76); state ceiling 8 bit + PW = fp32 (p60); GGA+PW paper protocol reproduced (p59).
- Math: cak1 VALID (C = unit costs + cross terms + rho; ranking certified for KV 3-4 / state 6-8 bit; A5 holds for group ranking p57; A3 holds for ranking p61). Open: eps_safe, KV side of A5, KV:state scale.
- User rules: G-38 differs/same on every comparison; G-42 causes deprioritised; G-51 no stride 1; G-57 no 2-bit base.
- Armed wait: watch.py --until 19:2x (ok list in CLAUDE-session).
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
