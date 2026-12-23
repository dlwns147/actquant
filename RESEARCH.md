# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 at 7 MB: RSR (read-shaped rounding, E-0190) 89.6 % vs HX1017 + quad 83.8 and GGA+PW 25.4 (3 bit 18.1) on the same 634 items; exact 92.4. Unchecked by the closing check; STEP, PACE and LeapQuant not yet run on these items, so NOT MET as written. KV cost model: NOT MET. Older (E-0177): 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7.
- Investigations: E-0190 (open, main line) can state error be shaped at equal bytes, and which widths does it need? RSR = pick each element's rounding so its error cancels in the directions future reads use; same bytes per request, one shared 3.5 MB table. WIN: +5.8 [3.5, 8.2] over HX + quad, 2/3 of the gap to exact. BDR rule (2610.15709) on our codec is worse.
- E-0190 widths: HX1017+RSR 89.6 vs benchmark-free DB7+RSR 82.0 (+7.6 [5.1, 10.1]). Cost attempt 1 (absolute output change) LOST, 32.5 vs 75.3 on 166 items; attempt 2 (divided by residual norm) FAILED its frozen between-layer test, 3 of 10. Its plan W5S has the lowest forced KL but scored 80.3 (NO). Width-cost work CLOSED: DB7+RSR is the benchmark-free plan, HX1017+RSR the reference. Off benchmark (200 prompts, 2 seeds) HX1017 finishes 14.5 [10.5, 18.8] points more often than DB7; Account (from E-0128 p65-p76 + 8 plans): it protects the heads of layers 10-17 that change the next token most when 8 heads are rounded together with KV at 3 bit. Test HOLDS: HG7, built that way WITHOUT accuracy, finishes like HX1017 (55.2 vs 53.0 unfinished; DB7 67.5). Its cost is a JSD (CHARTER 3): adoption is the user's call.
- E-0190 KV: S7+KV3 89.6, FP16+KV3 90.2, FP16+KV2 86.6, S7+KV2 84.2: KV2 costs 3.6-5.4 points, interaction -1.7 [-4.7, 1.4] (separate costs, provisional). MATH replicate (2 new seeds): FP16 vs exact -1.7 [-8.0, 4.5], not confirmed as different; HX1017+RSR beats exact +10.2 [4.5, 16.5] by stopping 2,182 tokens earlier, so exact is no ceiling at this cap; Zebra opposite. KV2 costs 14-20 points on MATH (new seeds); interaction -6.2 [-15.3, 2.8], not shown.
- E-0187 (open): the lengthening comes from error that keeps arriving; stopping it rescues 4,096 tokens later. E-0189 (closed): GGA+PW loses by its 32 forced FP16 heads (25.4 vs 64.5), not the missing 3-bit width. E-0188, E-0186 wait on E-0190.
- Running: r65 + r66 (HG7 + RSR on the 634 items, once).
- Next: (1) HG7 verdict, MATH interaction; (2) blind Codex: why layers 10-17, then the joint plan with state costs measured under the deployed KV width; (3) KV2 loss confirmed -> read-shaped rounding of KV keys, new investigation, rival NOVA-KV 2608.04074; (4) Plane, LeapQuant, STEP, PACE at 7 MB, RSR step speed, second model; then the joint DP. P2 / PW HELD.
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
