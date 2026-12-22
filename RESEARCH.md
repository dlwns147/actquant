# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-21 23:50 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 state cost model beats published state methods at equal memory: NOT MET; KV cost model: NOT MET. Best checked (E-0177, Eq. 8 DP): 7 MB vs GGA+PW MATH +22.7 (+39.0 with quad); 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7.
- Investigations: E-0187 (deferred commit Q9: forced KL halved, but fresh accuracy vs HX1017+quad INCONCLUSIVE -1.7 [-4.1, +0.6]; every Q9 loss is a cap hit, Q9-only caps 37 vs 16; step 4: LOCAL by the frozen rule, HX closes more readily than exact, and Q9 closes less readily than exact where a real chance exists (15 texts, -0.59 [-0.99, -0.22], Codex read a1); early closing explains at most ~1/3 of lost items; exact-state arm on the same 634: acc 92.4 vs HX 83.8 vs Q9 82.0, caps 7.4/14.5/17.8 %, exact reasons ~20 % shorter: state error lengthens reasoning, Q9 does not fix it; 2-bit replay gate failed, open); E-0188 (write-time correction: QERA gain lives in the dense correction, bounded rank 2-4 keeps 0.12-0.40, dead; funded all-head SC8c worse than HX1017 (-0.010 KL), SELECTIVE; next direction via ideas round); E-0186 (read subspace also in Mamba-2 4B, n=4, and in Qwen3.5-9B under the deployed-style 3-bit codec: X/F 0.85 [0.79, 0.91], n=4 fresh; past-read basis harmful there; RTN 8-bit X/F 0.96 [0.94, 0.98], n=4, where the past-read basis helps: open puzzle; Nemotron-Nano-9B-v2 (Mamba-2) RTN 8-bit X/F 0.94 [0.87, 0.97], n=4); E-0185 done; E-0182/0183/0181/0179 parked.
- E-0187 6b / 6c (Zebra, same text): HX lengthens through error that keeps arriving (+1,422 [1,091, 1,743]); stopping it still rescues 4,096 tokens later (+630 [458, 798], closed 75 -> 95 %). 6d M0 (24 histories): re-rounding and increment error cancel 62-85 %, not separable; writing only the increment on a held grid is worse in every width (nearest 1.57 x, stochastic > 1,000 x read error): dropped. Running: E-0189 main (03-06 queued on L40S).
- Note (E-0189): the E-0177 win over GGA+PW at 7 MB (+22.7 MATH) mixes the 3-bit menu, the 32 forced FP16 heads and (+39.0) quad; do not credit one factor before E-0189 is scored.
- E-0190 (open): choose each element's rounding so that a write's error cancels in the directions future reads use (read covariance carried through erase and decay); no extra bytes. Stage 0 offline PASS: read error 0.647 [0.612, 0.684] of HX, sign-broken control 1.091, plain query covariance 1.121. Read error only. Building: stage 1 (6b length test), BDR (2610.15709) offline control.
- Next: E-0190 stage 1, then 634-item accuracy; E-0189 read + score. Baseline to add: LeapQuant. P2 / PW HELD.
- Found 12-22: E-0187 6b (frozen): from the same text at the solved grid, HX goes on +939 tokens longer than exact, all of it from errors of the writes AFTER that point (+1,422); the stored error there shortens (-485), KV history 0. 6a (exploratory): the extra Zebra text repeats cells already right. E-0186 C (n = 4): write errors add up in the read (1.7x at 3 bit), few heads. PRIOR WORK: the scale runaway (2610.15139, 2611.01864) and reinforcing RTN write errors (2611.01864 Prop 3) are published; ours is only head concentration, size in the read, and the link to generation length / accuracy. No 'first' claims.
- Lesson: forced-window KL halved without shorter reasoning or fewer caps (E-0187 r32, r44); no KL-screened allocation until a score tracks free-generation length / caps.
- Results (checked): E-0185 future-read residual = 87-97 % of forced KL at 3.2 % of energy, not circular (r54); exact-state headroom +8.3 [4.0, 12.6]. Weyl dither diverges (E-0180). quad is ours, narrow claim.
- Scope: long output only (MATH, ZebraLogic, cap 16,384); Gemini off; no heuristic layer lists; replies in Korean; gs14 first, gs15 off, Slurm logs node-local.
- Ruled out: stride 1, 2-bit-base costs, head groups, gradient costs as ours, KV first, JSD as required score, shorter caps, full error feedback (12.6 MB).
- Older Now text: process/notes/now_before_1221-0610.md.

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
