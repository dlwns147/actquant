# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Method in use: none adopted. Best D1 dev evidence (MATH p12 dev, paired SE; K3 KV): state DP with Eq. 8 gradient costs, menu {2,3,4,6,8}, beats the GGA+PW rule at 7-9 MB (9.09 MB head +3.7±1.2; 7 MB group +16..+19); joint KV+state one-currency DP ties incumbents (p62: 72 -1.4, 82 +1.8, 93 +1.1, 8 seeds).
- Reply owed: G-79/G-80 (short term: state model and KV model, each beating the best published modeling on its axis; joint later): Codex first answer done, follow-up new_1 (per axis) running; PI pi.md (PI: joint split law; PI-2: KV softmax-read model, state replay-corrected price) -> when Codex ends: candidates.py --add pi.md, value gate both, reply comparing.
- Site 12-18 02:20: login node died; its calls restarted here (E-0140 p1, E-0138 p3, nsm1, ChTN answer_K2). Local gs15 state of 12-11..17 in git stash.
- 03:40: K1 closed (E-0141 REJECT, C-0167 killed, G-0172). Running: E-0142 p1 (K2 FF vs QQ at 4K, GPUs 1/7; KILL-traj if ub < +5) -> Codex reading; E-0139 p2 (nsm1 A7 cross-term check, GPU 3) -> reading, then decide E-0138 plans/decode and E-0140 p2 (DEC-1218-j).
- 03:50 count: 2 untested questions in flight (E-0142, E-0140) vs 8 lanes (4 idle) -> one larger batch; new input E-0141 close + nsm1 review_3; areas by Codex (process/decisions_calls/1218-areas2) -> then scout_batch.sh. PI's lean: KV side + joint split (last two batches state-only).
- nsm1: review_3 valid, predictive not ready (A7 cross terms, A1 emitted read top open) -> no First test rests on it; E-0139 p2 checks A7. Directives Active 3.2 KB (dtidy failed twice; rest is D-126).
- Running: E-0140 p1 (restarted 02:40); on end: Codex reading, then E-0140 p2 only on a disputed exchange (needs E-0139 p2). E-0139 p1: replay price 0.4-0.7% of one-step; band 6-11 top set 28-33% changed.
- E-0138: p2 cost tables done (E_h2048, F4_h4096); plans + decode cancelled until the same-layer sign is identifiable (E-0139 p2).
- E-0138 p1 RETIRE: long-horizon prices B -8.75 / C -18.75 vs 2K Eq. 8 A 46.67 (MATH dev); prices reproducible -> plans bad.
- Next: 2K Eq. 8 stays the state price; then the outside start (D3 throughput, DEC-1217-h).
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
