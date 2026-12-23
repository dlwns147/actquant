# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 at 7 MB: RSR (read-shaped rounding, E-0190) 89.6 % vs HX1017 + quad 83.8 and GGA+PW 25.4 (3 bit 18.1) on the same 634 items; exact 92.4. Unchecked by the closing check; STEP, PACE and LeapQuant not yet run on these items, so NOT MET as written. KV cost model: NOT MET. Older (E-0177): 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7.
- Investigations: E-0191 (open, MAIN LINE): why do equal-byte state plans differ: stop probability (h) or what is written instead (r)? ANSWERS: (1) the gap is in r, not h (12.2 [8.8, 15.9] vs 1.2). (2) Re-check cue mass is a real but minor cause: 4.0 [1.4, 6.8] of 11.2. (3) Equal forced KL, opposite push: cue odds DB7 +0.24, HX1017 -0.25 from exact; DB7's from layers 11/12/14; renewed at every write, stored error fades in ~1,000 tokens, KV history adds nothing. (4) Held-out plans: HG7 as predicted, W5S and W5E NOT (no cue shift, still unfinished), so cue odds are not a width price. OPEN: one mechanism covering DB7 and W5S (steps 3, 4 in plan.md).
- E-0190 (open, finishing): RSR = each element's rounding picked so its error cancels in future-read directions, equal bytes per request + one 3.5 MB table: 89.6, +5.8 [3.5, 8.2] over HX + quad, 2/3 of the gap to exact. Widths, all with RSR: HX1017 89.6, HG7 (JSD cost with KV 3 bit, no accuracy used) 85.5, DB7 82.0, W5S 80.3. HX protects layers 10-17, whose cost shows only when 8 heads are rounded together with KV 3 bit. HG7 adoption is the user's call (CHARTER 3). Letter-case line ended: finished-wrong Zebra answers are mostly chance slips while writing the answer; exact layer-0 state during the answer removes most (+9.2 [1.3, 18.4], diagnosis only).
- E-0190 KV: KV2 costs 3.6-5.4 points on 634 items, 14-20 on MATH; interaction FP16 state vs HX1017 not shown, but the PLAN gap moves with the KV width: HX - DB7 7.6 at KV3, 18.6 at KV2 (+11.0 [7.1, 15.0]; Zebra +13.6, MATH -8.3 [-15.5, -1.1], opposite signs). So accuracy costs are not additive across plans; HX still wins at both widths, so no different optimum is shown. E-0191's account must predict these signs. MATH: HX1017 + RSR beats exact by +10.2 [4.5, 16.5] by stopping earlier.
- Lost items (exact right, arm wrong) that never finish: GGA+PW 409/426, DB7+RSR 52/70, HX1017+RSR 20/31, HG7+RSR 21/57 (E-0190/code/share190.py). Long REASONING only; no task where the long output itself is the product was run. Adding one: to be discussed with Codex.
- E-0187 (open): the lengthening comes from error that keeps arriving; stopping it rescues 4,096 tokens later. E-0189 (closed): GGA+PW loses by its 32 forced FP16 heads (25.4 vs 64.5), not the missing 3-bit width. E-0188, E-0186 wait on E-0190.
- Running: E-0191 step 4c (rs_*) and step 5 (fadd0, fadd1: free generation, exact state x per-head gain of HX1017 or DB7; gm_*: matrix gain for the trim arms). DONE: step 4b (no single part carries both plans; all systematic parts push to closing and away from re-checks, HX1017 most; leftover push of the opposite sign in all 4 plans, held-out windows passed). DONE: step 3 (W5S text drift 0.27 [0.08, 0.73], DB7 not shown; unfinished texts would not be closed by the exact state either), step 4a (every plan shrinks about 90 % of heads per write; DB7 most in layers 10-14; HG7 has a runaway 3-bit head, layer 22 head 16).
- Next: (1) E-0191: score step 4b by the frozen rule; then Codex on the runaway 3-bit head (test: 2 bit, 3 bit, 3 bit dithered); (2) a width rule only from the known mediator, against slowest-head protection (2612.29580); (3) KV key rounding, rival NOVA-KV 2608.04074; (4) Plane, LeapQuant, STEP, PACE at 7 MB, RSR step speed, second model; then the joint DP. P2 / PW HELD.
- Candidate problems: (a) read / KL measures over a short window misorder methods (BDR 0.93 early, 1.56 late); (b) quad with the GGA+PW plan stops before printing the required grid (150 of 228 finished-wrong); (c) state built during the prompt prefill still carries deployed rounding in every arm, exact included.
- Results (checked): E-0185 future-read residual = 87-97 % of forced KL at 3.2 % of energy; exact-state headroom +8.3 [4.0, 12.6]; Weyl dither diverges (E-0180). Published already, no 'first' claims: scale runaway (2610.15139, 2611.01864), reinforcing write errors (2611.01864).
- Lesson: forced KL halved without shorter reasoning (E-0187): no KL- or read-error-screened adoption without free generation.
- Scope: long output only (MATH, ZebraLogic, cap 16,384); Gemini off; no heuristic layer lists; gs15 off, Slurm.
- Ruled out: stride 1, 2-bit-base costs, head groups, gradient costs as ours, KV first, JSD as required score, shorter caps, full error feedback (12.6 MB).
- Older Now text: process/notes/now_before_1222-2355.md, now_before_1221-0610.md.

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
