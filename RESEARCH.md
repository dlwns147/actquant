# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH dev: 9.09 MB +3.7+-1.2; 7 MB group +16..+19), credited to the allocator; on the new E-0156 items (9.1 MB) MATH +1.5 n.s., Zebra +3.5 [0.03, 7.05], and at 10.1 MB the rule is nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1) (DEC-1219-e).
- Plan: G-80: 1219-0945-G_80 (by referee, DEC-1219-u): S1 qualify the packed 7 MB path (E-0159) + repair STEP / PACE (E-0160) -> S2 contest at 6,998,368 B: GGA+PW rule, DB7, HX1017, a/b/c/d -> S3 published methods at their own rates. Missing link: a benchmark-free price that picks other widths than Eq. 8 and C_w and wins on accuracy.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8.
- Running: E-0159 p1 (gs15 GPU 0-4, 12 GPU-h; why: are the 7 MB plans' bytes real and is the contest affordable) ; E-0160 p1 done 10:38, read (DEC-1219-v): STEP path now bit-equal to the repository's GPU codec at each rounding (per token 2.5 x the repository's own torch/GPU spread), PACE prompt schedule and INT8 writes faithful; fp32 scales = 6.9375 b/value, fp16 scales (6.4375) change every head-state = another method. Packed store and measured peak still open (148 of 1.18 M PACE groups have zero points outside 4 bits), so S1 is not finished; E-0156's STEP / PACE rows stay exploratory. E-0156 seeds 0-3 all done (results/p123_summary.md), minus the Eq. 8 DP, MATH / Zebra: 5.79 b: GGA+PW -1.5 / -3.5, STEP+PW -12.5 / -19.6; 6.44 b: GGA+PW +2.1 / +2.9 (n.s.), PACE-4/8 -10.0 / -7.3; 7 MB: STEP price -32.9 / -22.9, PACE price -32.7 / -22.9, menu without 3 bit -4.2 / -2.5 (n.s.); fp32 +1..2 at >= 5.79 b but +30.6 / +67.1 at 7 MB.
- Next: E-0159 p1 report -> Codex reading -> S1's last call (low-rate repair, else packed STEP / PACE); GPUs 5-7 idle until then -> S2 prereg / lock if the 7 MB path passes. K4 stage A queued behind S2. KV: no test ready.
- Done today: E-0157 p1 drift reproduces on forced text (L22 H16 +1.66 log/1K tokens; same under HX1017 at 55.8 %), 5 heads large, all 2 bit; screened plans exist (36 heads differ from DB7, 99 from the C_w control; Eq. 8 cost 3.1 x). E-0158 p1 (G-92): scale feedback causes it in those heads; harm not shown. Reply owed: none.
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
