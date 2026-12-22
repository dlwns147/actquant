# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 at 7 MB: RSR (read-shaped rounding, E-0190) 89.6 % vs HX1017 + quad 83.8 and GGA+PW 25.4 (3 bit 18.1) on the same 634 items; exact 92.4. Unchecked by the closing check; STEP, PACE and LeapQuant not yet run on these items, so NOT MET as written. KV cost model: NOT MET. Older (E-0177): 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7.
- E-0190 (open, main line): RSR = choose each element's rounding so a write's error cancels in the directions future reads use (read covariance carried through erase and decay); same bytes per request, one 3.5 MB table shared by all requests. Stage 2 WIN: +5.8 [3.5, 8.2] accuracy vs HX (MATH +15.9 [6.8, 25.0], Zebra +4.2 [2.0, 6.6]), 2/3 of the gap to exact, tokens equal to exact. Stage 1: 1,258 tokens shorter than HX, 1,025 than the sign-broken control at equal state error. BDR rule (2610.15709) on our codec: 1,827 longer than HX, its error grows after ~1,000 tokens.
- E-0187 (open): exact state 92.4 vs HX 83.8 vs Q9 82.0 accuracy, exact ~20 % shorter. Zebra, same text (6b/6c): the lengthening comes from error that keeps arriving (+1,422 [1,091, 1,743]); stopping it still rescues 4,096 tokens later (+630 [458, 798], closed 75 -> 95 %). 6d: writing only the increment is worse, dropped.
- E-0189 (closed, c1 consistent, recomputed): 634 items, 7 MB: GGA+PW published 25.4 %, with 3 bit 18.1, with 3 bit + quad 33.6; Eq. 8 DP without the 32 forced FP16 heads 64.5 / 67.5 (3 bit); HX1017 + quad 83.8; exact 92.4. The forced FP16 heads lose, not the missing 3-bit width. E-0188 and E-0186 wait on E-0190.
- Running: E-0190 stage 3 last job (r27; DB7 widths with quad and quad + RSR, 634 items), scorer ready (code/score190s3.py); stage 4 (r30-r32): FP16 state (25 MB) with KV 2 / 3 bit; the RSR + KV 2 bit cell starts after stage 3 is scored.
- Next (agreed with Codex, process/consults/1223-0300/agreed.md): (1) HXR - DBR < 3 points -> DB7 + RSR is the state plan, > 3 -> width cost under RSR; (2) {KV2, KV3} x {FP16 state, S7+RSR}: FP16 + KV2 is smaller than S7 + KV3 beyond ~8,800 tokens, must be beaten; needs a real FP16 path first (our exact arm is FP32, 50 MB, HX prefill); (3) one challenger; (4) Plane (2612.02307), then the joint DP. Beside: table size, encoder time, LeapQuant / STEP / PACE, second model. P2 / PW HELD.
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
