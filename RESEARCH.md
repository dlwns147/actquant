# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8, credited to the allocator: against the GGA+PW rule 7 MB +27.8 MATH / +37.7 Zebra (E-0168, unused items); 9.1 MB MATH +1.5 n.s. (new items), Zebra +3.5 [0.03, 7.05]; 10.1 MB the rule is nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1).
- Plan: G-80: 1219-1822-G_80 (Codex's; DEC-1219-ak): S1 idea cycle at 6,998,368 B state, K3 KV, plan orders frozen first -> replan. Missing link: a benchmark-free price that picks other widths than Eq. 8 and C_w and wins on accuracy.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8.
- Scored 23:18, E-0168 (7 MB, 930 MATH / 546 Zebra unused items x 2 seeds, reference execution; PI and Codex agree, DEC-1219-ar): MATH / Zebra DB7 53.2 / 66.8, GGA+PW 25.4 / 29.1, A1 51.3 / 65.5, B1 54.6 / 68.6, sham 55.8 / 67.8; RULER 91.2-91.3 all. No winner: A1 below its sham (-4.5, resolved), B1 +1.4 [-1.2, +4.0]. DB7 minus GGA+PW +27.8+-1.3 / +37.7+-1.7 (allocator, not a cost model).
- Reply owed: none. G-97: codec may change if hardware-friendly.
- Running: E-0169 (gs15): choose among eight locked plans by how often free continuation ends its reasoning (Codex): control selector done; main selector running, ends ~03:30. Carry codec (Claude) dropped 00:28 by its frozen gate: 44.6 % < 50 % (DEC-1220-a). Fresh manifests ready; <= 64 GPU-h.
- Running: E-0170 p1 (prep): subtractive dither for 2-bit heads (Gemini's idea, repaired): state error -22 to -30 % in replay, zero bytes (-14 % without the 20 worst heads); live path, speed, lock; then scored beside E-0169 (DEC-1220-e).
- Next: lock + scoring (up to 6 arms), reading, then `replan` (round 2 is the last). KV: no test ready.
- Done 12-19: E-0156: STEP+PW, PACE-4/8 lose 7-20 points to the DP; norm drift in 5 heads, bounding it does not help (E-0168).
- Closed 12-19: lup1, fpt1, ops1, tbr1 (known); E-0144 p2, E-0154 unresolved. 21 plans confirm only >= 0.91.
- Watch `--ok`: /data-store1 90 % (nothing deleted).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d, PI decision), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
- Reading E-0168-p4: Codex reading landed 04:01 (process/readings/E-0168-p4/reading.md): winner none, agrees with the 23:18 scoring; next = a first-passage derivation (stop after a correct answer vs path change), folded into the replan after E-0169/E-0170 scoring.
- Running now 04:5x: E-0170 scoring 12/14 lines done (2 RULER lines left, ends ~05:20, not 11:30); E-0169 scoring 6/35 done, workers raised from 3 to 5 GPUs (0,2 freed by E-0170), eta ~07:30; bottleneck = one 16K-token tail per line (rate falls 830 -> 530 tok/s as the batch drains) and engine ~4k tok/s vs the 6k target.
- Idle Slurm lanes 04:2x: kept idle on purpose until the E-0169/E-0170 readings and the replan: no gated, plan-named work exists for them (no filler); waits run with --ok "idle shared" and --ok "storage quota".
- Running now 05:0x: user G-99 deferred long-input tasks: E-0169 RULER lines skipped, E-0170 RULER runs stopped; E-0170 MATH/ZebraLogic all 12 lines done (reading can start once E-0169 DB7 rows exist); E-0169 now on all 8 gs15 GPUs, 30 MATH/ZebraLogic lines, eta ~06:45; RULER guards read as not measured.
- Next E-0170 finalize: all runs ended 05:11; its primary contrast (quad - DB7) needs E-0169's DB7 MATH/ZebraLogic rows (eta ~06:45) -> run the locked analysis and the Codex reading for E-0169 and E-0170 together then.
- Kit: updated def8f84 -> 3535a09 at the user's request (06:2x): research review by three blind reviewers, gap search command, plan goal_line; kit_todo item (running gap search on own prompts) does not apply: none running.
- Idle lanes 06:3x: gs15 GPUs 0,1,2,3,6 and Slurm idle until the E-0169/E-0170 reading and replan (3 E-0169 ZebraLogic lines still running on 4,5,7); no plan-named work exists (no filler).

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
