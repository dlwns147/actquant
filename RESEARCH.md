# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Method in use: none adopted. Best D1 dev evidence (MATH p12 dev, paired SE; K3 KV): state DP with Eq. 8 gradient costs, menu {2,3,4,6,8}, beats the GGA+PW rule at 7-9 MB (9.09 MB pooled head +3.7±1.2, group +2.8±1.3; 7 MB group +16..+19); joint KV+state one-currency DP ties incumbents (p62: 72 -1.4, 82 +1.8, 93 +1.1, 8 seeds).
- Reply owed: none (02:0x: E-0138 p1 reading -> p3 offline layer-scale analysis (DEC-1218-d), p2 decode held; G-78 -> derivation nsm1 (Codex author, deferred) (DEC-1218-e); ChTN value gates running).
- Site 12-18 02:20: login node died; its calls were lost and restarted here: E-0140 p1 executor (exec_p1, gs15 GPUs), E-0138 p3 executor (CPU), derivation nsm1 author (Codex, deferred), ChTN answer_K2 (fresh Claude). Local gs15 state of 12-11..17 in git stash.
- Idle GPUs 3, 6: cluster briefs (E-0128 p76, E-0140 p1) said 'never GPUs 3, 6' with no recorded reason; kept free until the 03:24 hourly check decides (fill from Queue or record the reason).
- Calls 02:5x: nsm1 derivation DONE -> proof review_1 (Claude) running; ChTN answers done -> value gates (Codex + Claude) running.
- Running: E-0140 p1 (restarted 02:40); E-0139 p1 DONE (replay vs one-step: global rho 0.95 but band 6-11 top set 28-33% changed; replay price = 0.4-0.7% of one-step: re-rounding a gridded state barely injects error) -> note 1218-overwrite done: survival after full PW turnover is reachable at 3 bit (constructed pair); the 130-270x gap is NOT evidence for it (coherent reference rounding alone explains any gap); cheapest check = one coupled-prefix test at a disputed exchange -> queued with E-0140 p2 (same disputed exchange), no other GPU; when E-0140 p1 ends: Codex reading, then E-0140 p2 (K2 probes, regate_1_*.md designs) only on a disputed exchange.
- Running: E-0138 p2 runs p2_E_h2048 (gpu1) / p2_F4_h4096 (gpu5) (executor ended; on their end relaunch p2 executor for plans + decode per its Next) + E-0139 p1 (K2 step 0, pid 31794); when each ends: Codex Result reading, apply its decided rule.
- E-0138 p1 DONE: RETIRE (A 46.67 / B 37.92 (-8.75, z -4.3) / C 27.92 (-18.75, z -7.2); worse also on < 4K items; D dropped: split-half rho ~0). Prices reproducible (C split-half 0.992) -> the PLANS are bad; price path = W16 teacher forcing, no codec (differs from deployed). Codex reading process/readings/E-0138-p1 running (cause analysis before anything else).
- Next: E-0138 GO -> confirmatory prereg on untouched items (B vs C); RETIRE -> 2K Eq. 8 stays; then the outside start (D3 throughput, DEC-1217-h).
- Ruled out: stride 1 (G-44/G-51 user); costs from a 2-bit base (G-57 user; p64/p66/p67 collapsed: head plans -22..-42 vs gradient); head groups in state costs / plans (G-62 user; HG kept only as a data point); longer / more windows for 2-bit-base gains (p67, no signal); direct divergence at a 2-bit base (p67: cascade size); gradient costs as OUR method (DEC-1217-d, PI after G-52); WikiText whole-plan JSD as the low-bit selector (p71 partial).
- Facts: group JSD costs work (p65 ties p62 at 82/93, -3.3 at 72); head JSD from an unquantized model has a per-layer floor from bf16 re-rounding (p68: w16 cast = w8; 2e-4 layer 0 .. 3e-5 layer 23), width signal on top small (layer 12 w2 +0.22±0.06e-5); unit sums over-predict whole JSD (0.61-0.76); state ceiling 8 bit + PW = fp32 (p60); GGA+PW paper protocol reproduced (p59).
- Math: cak1 VALID (C = unit costs + cross terms + rho; ranking certified for KV 3-4 / state 6-8 bit; A5 holds for group ranking p57; A3 holds for ranking p61). Open: eps_safe, KV side of A5, KV:state scale.
- Derivations: cak1 valid - open (ranked by decision): eps_safe (low-bit state ranking scope), KV side of A5, KV:state scale. lht1 (long-horizon state cost) under proof review_1.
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
