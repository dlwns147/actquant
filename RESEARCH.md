# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 state cost model beats published state methods at equal memory: NOT MET; KV cost model: NOT MET. Best checked (E-0177, Eq. 8 DP): 7 MB vs GGA+PW MATH +22.7 (+39.0 with quad; mixes the 3-bit menu, 32 forced FP16 heads and quad: credit no factor before E-0189); 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7.
- E-0190 (open, main line): choose each element's rounding so a write's error cancels in the directions future reads use (read covariance carried through erase and decay); no extra bytes. Stage 0 offline PASS: read error 0.647 [0.612, 0.684] of HX, sign-broken control 1.091, plain query covariance 1.121. ~40 % is smaller single-write error, ~60 % cancellation between writes. vs BDR rule (2610.15709) 0.693. Stage 1 CONTINUE (Zebra, 80 x 3, same prefix): RSR closes 1,258 [970, 1,556] tokens sooner than HX and 1,025 [760, 1,308] sooner than the sign-broken control at equal state error; 88 % of the cost of later writes removed; exploratory accuracy there 86.2 -> 97.9 %. Not yet the full accuracy test.
- E-0187 (open): exact state 92.4 vs HX 83.8 vs Q9 82.0 accuracy, exact ~20 % shorter. Zebra, same text (6b/6c): the lengthening comes from error that keeps arriving (+1,422 [1,091, 1,743]); stopping it still rescues 4,096 tokens later (+630 [458, 798], closed 75 -> 95 %). 6d: writing only the increment is worse, dropped.
- E-0189 (open): GGA+PW with a 3-bit menu, factors separated. E-0188 (write-time correction, sidecar loses at equal bytes) and E-0186 (read subspace in other models, small n) wait on E-0190.
- Running: E-0190 stage 2 (RSR accuracy, 634 items: s2_a, s2_b, s2_c = all chunks), long forced replay (forced); E-0189 chunk 06 (last).
- Next: score stage 2 with score190s2.py; read the forced replay (why BDR, read error 0.93, lengthens by 1,827 tokens); E-0189 read + score. Baseline to add: LeapQuant. P2 / PW HELD.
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
