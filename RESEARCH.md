# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8, credited to the allocator: against the GGA+PW rule 7 MB +14..+19 MATH (older items); 9.1 MB MATH +3.7+-1.2 (dev) and +1.5 n.s. (new items), Zebra +3.5 [0.03, 7.05]; 10.1 MB the rule is nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1).
- Plan: G-80: 1219-1144-G_80 (by referee, DEC-1219-x): S1 cause of the packed-step mismatch + fresh items -> S2 qualify the 7 MB path (else the 5.79 b one) -> S3 contest GGA+PW, DB7, HX1017, a/b/c/d -> S4 STEP / PACE at their rates. Missing link: a benchmark-free price that picks other widths than Eq. 8 and C_w and wins on accuracy.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8.
- Running: Codex reading of E-0163 p2 + E-0164 p1 (process/readings/E-0163-p2; ends ~15:00; why: picks contest S3, S4 or a replan). No GPU run.
- reading E-0163-p2 (PI, written before Codex's): shows: RC=0 gives 0 unexplained on seven plans; the one chunk-transition code (y 1.13 u from |y| = 2) is reproduced by fp32 reciprocal products and lies inside the frozen 8 u bound, the classifier's sign test missed it, so 7 MB parity holds; 5.79 b arms 0 unexplained; fp16 pivot heads unclassified in both sets; cost 20-36 GPU-h (7 MB), 8-17 (5.79 b); <= 5.2k / 3.5k tok/s. Next: fix the sign test, classify the pivots, then S3.
- Next: compare readings -> S3 contest prereg (or S4 / replan); 6,000 tok/s is a target the PI wrote on 12-14, not the user's words: settle with Codex. K4 stage A behind S3. KV: no test ready.
- Done today: E-0156 (p123_summary.md): STEP+PW and PACE-4/8 lose 7-20 points to the DP, fp32 state better only at 7 MB (+31 / +67). E-0157 / 0158: norm drift in 5 heads, caused by scale feedback, harm not shown. E-0159: 7 plans at one peak, 6.2-6.5k tok/s warm. E-0161: the old scored path carries the mismatch (subtraction noise, 51 fast-decay heads), packed equals float64 (DEC-1219-y). E-0162: seven arms fit 41-62 GPU-h on unused MATH items. E-0160: STEP / PACE codecs repaired. E-0163 p1: seven plans equal the reference but one code in three plans, cause known (DEC-1219-z). Reply owed: none.
- Closed 12-19: lup1, fpt1, ops1, tbr1 (known); E-0144 p2, E-0154 unresolved. 21 plans confirm only >= 0.91.
- Watch `--ok`: /data-store1 90 % (nothing deleted); p65_chain logs (rc=0).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d, PI decision), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.

## Queue (last progress)
- [12-19 06:0x] G-91 candidate K4 (kept response to a past write; both gates moderate after the split): First test stage A, 3 GPU-h, no accuracy, design in scouts/261219-0458-IP4E/regate_K4_claude.md; starts if E-0157 fails (the plan's alternative).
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
