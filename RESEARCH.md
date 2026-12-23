# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-22 23:55 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal: G-80 at 7 MB NOT MET as written: RSR (read-shaped rounding) 89.6 % vs HX1017 + quad 83.8, GGA+PW 25.4 (exact 92.4), same 634 items; STEP, PACE, LeapQuant not run on them. KV cost model NOT MET. Older: E-0177 (9.1, 10.9 MB).
- Goal status: not met (line above). Investigations: E-0191 main (below); E-0190 no runs left, to close; E-0187, E-0179, E-0180, E-0186, E-0188 waiting. Running (12-23 22:35): step 15 (st0b-2b), step 18 (px_*), law check of the compensated codec (c17l1_*). Results: experiments/E-0191/results/.
- MAIN LINE E-0191: why do equal-byte state plans differ? KNOWN (12-23 22:35): (1) the plans differ in LEAVING, not in finding: they state the result equally often (0.6-0.7 per 1,000 tokens), but the chance to leave per 512 tokens is about 3 times lower in DB7, W5E, W5S than exact (log odds -0.87, -1.07, -1.13), HX1017 / HG7 like exact, at every number of statements so far (exploratory, haz191.py; a 'counter of confirmations' is NOT supported). In 12 of 12 read texts the answer was there and both plans went on re-checking. (2) DB7's text loses its advantage early (0.56 of the gap by 6,144); W5S's text to 6,144 is intact (step 14); step 16 the later W5S loss may be the deadline. (3) W5S unfinished -> also fewer RIGHT answers: HX1017 on the same open texts +11.8 right [8.1, 15.9]. (4) Loss of a head per write is not task-specific (step 13). (5) The linear law gives the order but is 14 points too harsh on W5S / W5E (step 11); common update speed carries none of HX - DB7 (step 12). FAILED: counter, shrink as memory length, common random part, broken-state trap, cue odds, KL.
- Step 15 READ: W5S after 6,144: LATER WRITES 70 % of the finishing gap, carried state 30 %; its text is intact. So the damage is made at every write.
- **12-23 23:30 CAUSE FOUND FOR W5S (widths fixed):** compensating the systematic loss of a write (old content lost, weak update) takes W5S from 30.8 to 42.8 % closed (exact 43.8) and right 11.2 -> 19.7 (exact 20.0); forced deficit before the close -2.59 -> -0.46 nats. Pending: same for HX1017 (gap closes?), which part (oa / ou), step 20 (wording). DB7's route not explained. Off-benchmark prompts only; next = MATH / ZebraLogic, against DAMP-type correction.
- Next (user 12-23: no allocation swaps unless a causal question needs one; root cause): at FIXED widths, which part of the write error (old content lost / weak update / noise) stops leaving: 17c (law compensated, WX and HX) and step 18 (same text read to the close). Step 17 withdrawn. Prior: lost updates 2610.15709, calibrated pre-encode correction DAMP 2608.27513: not ours. Waiting for the user: kinds of files that may be deleted (kit_todo).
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
