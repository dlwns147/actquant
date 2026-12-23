# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: NOT MET. At 7 MB on MATH + ZebraLogic: RSR (read-shaped rounding) 89.6 % vs HX1017 + quad 83.8, GGA+PW 25.4, exact 92.4 (634 items); STEP, PACE, LeapQuant not run on them. KV cost model not met.
- Investigations: E-0192 main (root cause, widths fixed); E-0191 and E-0190 no new runs, to close; E-0187, E-0179, E-0180, E-0186, E-0188 waiting.
- E-0192 (12-24): a low-bit write moves the state less than intended (weak update). Curing only that, widths fixed, 200 prompts x 2 seeds (exact 43.8 closed / 20.0 right): W5S 30.8 / 11.2 -> 45.0 / 21.2 (+14.2 [9.8, 19.0], +10.0 [5.8, 14.4]): W5S's CAUSE STANDS. HX1017 47.2 / 21.2 -> 50.8 / 25.9; closing gap 16.5 -> 5.8 (CAUSE of about two thirds), right gap 10.0 -> 4.7 (change not shown).
- E-0191: plans differ in LEAVING the reasoning, not in finding the answer; W5S's damage is made at every write (70 %) and sits just before the close; DB7 damages its own text early (0.56 of its gap by 6,144); from identical exact text it also closes less than HX1017 (-18.4 [-26.3, -10.4]), against exact not shown (-5.6 [-14.9, 3.6]). Failed explanations: counter, memory length, common random part, broken state, cue odds, KL.
- Mechanisms (12-24, records): 3-4 bit: one token's change is 5-20 times smaller than the grid step, loss per head predicted without constants (rank r 0.92-1.00). 2 bit: 4 % of old content lost per write = clipping of the 6-8 % largest entries (scale fitted for nearest rounding, grid dithered).
- HX1017's surplus over exact: exact + only its lost old content, no noise, closes 49.8, right 25.6 (+6.0 [2.5, 9.8], +5.6 [1.3, 10.0]), like the cured codec (50.8 / 25.9): 2-bit forgetting in ITS heads helps finishing, its weak updates offset it (44.5). The same loss in DB7's heads does nothing (44.0): which heads forget matters.
- Balance (W5S, same exact texts, same write constants, closed within 1,024): write restored with decay left weak 67.9, decay restored too 42.3 (+25.5 [17.3, 33.7]); deployed 26.5, exact 50.5: a lost write lowers leaving, a lost decay raises it (opposite sign to bf16, 2612.29580; unexplained).
- DB7: lost old content is NOT its cause (withdrawn). Its weak update alone costs 5.2 [2.0, 8.8] in the noise-free model, but curing it in the codec gains nothing (33.2): another harm, the residual of the write, already holds it down (cured codec 10.8 below the noise-free a-only law, post hoc).
- Running: step 6 (which heads carry DB7's residual harm: two-bit heads or the others made near exact; a probe, bytes not equal), LUa (only LHU's own a).
- Next: those by their rules (score5.py, score2c.py); then residual geometry against fluctuating drift in the class found; why forgetting helps in HX1017's heads (age-resolved reads on records); MATH / ZebraLogic against published remedies.
- Published, not ours: stalled updates -> does not stop (2612.29580), lost updates and rounding direction (2610.15709), pre-encode correction (DAMP 2608.27513), scale runaway (2610.15139, 2611.01864).
- Scope: long output only, cap 16,384; Gemini off; gs15 off, Slurm; no allocation swap without a written causal reason; no file deletion of records (HELD).
- Waiting for the user: target = behave like exact or best accuracy at the cap; HG7's JSD cost (CHARTER 3).
- Older Now: process/notes/now_before_1224-0025.md, now_before_1223-1705.md.

## Queue (last progress)
- [12-19 18:3x] G-91 better than the gradient: K4 and the width law retired; next = idea cycle 1219-1822-G_80-S1.
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 known; E-0155 p2 undecided; next from the joint plan.
- [12-18 23:5x] R: G-80/G-81 KV cost model: note kvft1 (Codex) = no test now: no candidate differs from the strongest full K/V rival with a clear margin (E-0151 already has DEFECT key score wrong, gradient right on K4V2 vs K3V3). Blocker: a new account of finite K/V error during long decoding -> an area of the next G-90 batch.
- [12-17 09:5x] 72 MB joint loss: interaction term (G-56, P68HG).
- [12-17 07:2x, blocked until a D1 method beats the incumbent on dev] method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
