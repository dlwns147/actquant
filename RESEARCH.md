# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal: G-80 at 7 MB NOT MET as written: RSR (read-shaped rounding) 89.6 % vs HX1017 + quad 83.8, GGA+PW 25.4 (exact 92.4), same 634 items; STEP, PACE, LeapQuant not run on them. KV cost model NOT MET. Older: E-0177 (9.1, 10.9 MB).
- MAIN LINE E-0191: why do equal-byte state plans differ? KNOWN: the gap is what is written, not the stop decision. Gain-only (shrink of a write into the exact state) reproduces the gaps among HX1017, HG7, DB7, W5S but NOT W5E (46.2 vs forecast 38.2; step 5b FAILED), so it is not a general cause. One write (10b): 2-bit heads lose OLD content ~4 % per token, slow heads lose ~1/4 of each new write AND of the decay (published: 2610.15709, 2612.29580). FAILED: shrink as memory length (7), common random part (4c), broken-state trap (6), cue odds, forced KL. OPEN: does the linear law (a, b, c) in the exact state give all five plans, W5E included; which heads (step 8, f8). Consult 1223-1815.
- Next (user 12-23 19:00: find the ROOT cause with Codex): go backwards from the unfinished answer (consult 1223-1905): step 14 handover curve = where in the text finishing is lost, then which sentence, which stored information, which heads. Beside: step 11 (linear law, all five plans) by its frozen rule; step 13 (is the loss task-specific); step 12 or a deployed law compensation after step 11. One-pass kernel linq191 (speed).
- E-0190 (no runs left): widths with RSR: HX1017 89.6, HG7 85.5 (JSD cost, user's call, CHARTER 3), DB7 82.0, W5S 80.3. HX - DB7 7.6 at KV3, 18.6 at KV2: costs not additive. MATH: HX1017 + RSR beats exact +10.2 [4.5, 16.5] by stopping earlier.
- E-0187: lengthening comes from error that keeps arriving. E-0189: GGA+PW loses by 32 forced FP16 heads.
- Later: KV key rounding (rival NOVA-KV 2608.04074), Plane, LeapQuant, STEP, PACE at 7 MB, RSR speed, second model, joint DP, a task whose long output is the product. P2 / PW HELD.
- Published, no 'first': scale runaway (2610.15139, 2611.01864), reinforcing write errors (2611.01864).
- Scope: long output only (MATH, ZebraLogic, cap 16,384); Gemini off; no heuristic layer lists; gs15 off, Slurm. No KL- or read-error-screened adoption without free generation. Disk quota: 5 GB free.
- Ruled out: stride 1, 2-bit-base costs, head groups, gradient costs as ours, KV first, JSD as required score, shorter caps, full error feedback.
- Older Now text: process/notes/now_before_1223-1705.md, now_before_1222-2355.md, now_before_1221-0610.md.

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
