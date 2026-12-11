status: done   # exec_11: T24c added (3 decision tiers); tables in results/final/tables.md; verdict.json updated


## exec_11 (2026-12-11, T24c tier block; CPU only)
Note: the brief's template text says E-0086; this is E-0094. prereg.md / prereg.lock untouched. Code: `code/final94y.py` (copy of final94x.py; adds T24c, the exec_10 deployment-peak columns, 3-tier C-0161 with the branch-(iii)-only status). Run once more than needed: a first run of the unpatched copy rewrote the exec_8 outputs identically before the patch; the final run overwrote them. Stdout: `results/final/exec11_stdout.txt`.
Inputs: all 5 T24c arm files have 300 rows (checked: coverage table, 17 of 17 cells, common ids 300). T24c arm 6 is infeasible (exec_9): not applicable, not missing. Rivals at T24c: A over arms 1, 2, 3 (m = 3); A2 over arms 1, 2, 3, 5 (m = 4); B arm 4 vs 5 (95%); arm 5 in B / A2 only. Bootstrap as exec_8 (10,000, seed 94094). Tier = 14.1005 GiB, cap x1.01 = 14.242.

### T24c accuracy / termination (n = 300; acc %, finished %, cap_open_think %)
| arm | acc | finished | cap_open_think | tokens mean/p50/p90 (finished) |
|---|---|---|---|---|
| 1 uniform | 0.0 | 0.0 | 100.0 | n/a (300 of 300 outputs at the 16,384 cap) |
| 2 knap | 84.0 | 89.3 | 9.3 | 5059 / 3682 / 10822 |
| 3 grid | 86.3 | 91.0 | 8.3 | 5180 / 3904 / 11370 |
| 4 knap_long | 88.0 | 95.7 | 4.3 | 4963 / 3543 / 10203 |
| 5 knap_short | 86.3 | 91.3 | 8.7 | 4781 / 3664 / 9906 |
(fp16 90.3 / 96.0 / 3.0.)

### Rules at T24c (points; Bonferroni bounds)
- A (m 3): 4 - 2 = +4.0 [0.0, +8.0]; 4 - 3 = +1.7 [-2.0, +5.7]; 4 - 1 = +88.0 [+83.3, +92.0]. Point +4.0 is below 5 and the lower bound is 0.0 (not > 0): not REPLACE; upper +8.0 >= 2: not LOSS. **Rule A: UNRESOLVED.** (Unadjusted 95% for 4 - 2: +4.0 [+0.7, +7.3].)
- A2 (m 4): 4 - 2 [0.0, +8.3], 4 - 3 [-2.3, +5.7], 4 - 5 +1.7 [-2.0, +5.7]: does not beat the family. B: +1.7 [-1.3, +4.7]: unresolved. No identical picks.
- C vs knap (items): knap_long net +4.0 pts (+12 items): cap->correct 15, correct->cap 3, wrong<->correct both finished +4 / -4, (15 - 3) / 12 = 1.00: termination. grid +2.3 (10 / 6, share 0.57), knap_short +2.3 (9 / 5, 0.57), uniform -84 (0 / 252).
- By level (acc %, cap-hit %), knap_long vs knap: L1 96 (4) vs 93 (4); L2 93 (0) vs 93 (0); L3 94 (0) vs 92 (2); L4 85 (5) vs 81 (14); L5 79 (11) vs 69 (26). By subject (acc, cap): Algebra 97 (1) vs 96 (4); Counting 96 (0) vs 78 (17); Geometry 81 (12) vs 73 (23); Intermediate Algebra 79 (11) vs 72 (21); Number Theory 86 (3) vs 86 (3); Prealgebra 92 (2) vs 92 (6); Precalculus 80 (3) vs 77 (9). knap_long cap-hit is lower in 6 of 7 subjects and equal in 1; the gain sits in L4 / L5 and in Counting, Geometry, Intermediate Algebra (n 23 / 26 / 57).
- Disagreements arm 4 vs 2: 26 (knap_long only correct 19, knap only 7); 5 shown with tails in `results/examples.md` (T24c section).

### C-0161 (rule A over all decision tiers)
Per tier: T1 UNRESOLVED, T24a UNRESOLVED, T24c UNRESOLVED. **C-0161 over T1 + T24a + T24c: held** (no REPLACE, no LOSS at any tier). Branch-(iii)-only status (T1 + T24a): held. Unchanged by T24c.

### Memory at T24c (modeled, Q-038 function; exec_10 deployment peak engine94dep)
| arm | modeled GiB | over tier % | fits x1.01 (modeled) | deployment peak alloc GiB | slack to cap | fits (alloc) |
|---|---|---|---|---|---|---|
| uniform | 14.234 | +0.95 | yes | 14.534 | -0.292 | no |
| knap | 14.226 | +0.89 | yes | 14.506 | -0.264 | no |
| grid | 14.234 | +0.95 | yes | 14.515 | -0.273 | no |
| knap_long | 14.226 | +0.89 | yes | 14.511 | -0.270 | no |
| knap_short | 14.222 | +0.86 | yes | 14.506 | -0.264 | no |
All five exceed the cap by 0.26-0.29 GiB at the deployment peak (exec_10); claims stay "modeled budget". All tables also carry the T1 / T24a deployment columns (tables.md section 6).

### Caveats
- fp16 ran at B 16, the other arms at B 24; one run per arm; shared per-item sampler seed.

### Files changed
`code/final94y.py` (new), `results/final/{tables.md,tiers.json,exec11_stdout.txt}`, `results/examples.md`, `results/per_unit.jsonl`, `results/outputs.jsonl`, `verdict.json` (exec_8 block kept under `prereg_rules.branch_iii_block_exec8`; T24c and 3-tier C-0161 added), `report.md`. Nothing outside experiments/E-0094.

### Cleanup
Nothing deleted; no temp files left (a score.py probe wrote nothing).

## exec_8 (2026-12-10, finalize branch (iii): T1 + T24a, n = 300)
Note: the brief's template text says E-0086; this is E-0094. prereg.md / prereg.lock untouched. Nothing outside experiments/E-0094 changed.
Inputs: 12 of 12 registered cells have 300 items (fp16, T1 x 5 arms, T24a x 6 arms); lane E-0094-x6m4 ended rc 0 (waited for T1_grid). T24c is not in branch (iii): all its cells are missing, by registration.
Scorer: `mathscore.score_ids` (E-0074, same as finalize85 / run94 / E-0089), applied by run94 per row; no new matcher. Code: `code/final94x.py` (run once). Bootstrap: paired over items, 10,000 resamples, seed 94094, Bonferroni two-sided level 0.05/m with m = number of comparisons of the rule in the tier (A: 3 at T1, 4 at T24a; A2: 4 / 5; B: 1, plain 95%).
Full tables (per tier x arm, by level, by subject, rules, transitions, memory): `results/final/tables.md`; cases with tails: `results/examples.md` (5 per tier, seeded random among items where arms 4 and 2 disagree); `results/per_unit.jsonl`, `results/outputs.jsonl`, `results/final/tiers.json`, `verdict.json`.

### Accuracy / termination (n = 300; acc %, finished %, cap_open_think %)
| arm | T1 | T24a |
|---|---|---|
| fp16 | 90.3 / 96.0 / 3.0 | same |
| 1 uniform | 0.0 / 0.0 / 100.0 | 89.7 / 95.0 / 4.7 |
| 2 knap | 72.0 / 81.0 / 18.3 | 89.7 / 94.3 / 5.7 |
| 3 grid | 70.0 / 79.7 / 19.3 | 88.3 / 93.3 / 5.0 |
| 4 knap_long | 77.0 / 87.0 / 11.3 | 89.0 / 94.3 / 4.3 |
| 5 knap_short | 72.0 / 79.0 / 19.7 | 89.7 / 94.7 / 4.7 |
| 6 prog | - | 90.3 / 95.7 / 4.3 |
T1 uniform (W2, K8 / V8, pruned) emits 300 / 300 outputs of exactly 16,384 tokens with no answer (repetition; mean logprob -0.014, entropy 0.063): a collapsed cell, not a rival that finishes.

### Rules (points; lower / upper bounds after Bonferroni)
| tier | comparison | diff | lower | upper |
|---|---|---|---|---|
| T1 | A: 4 - 2 (m 3) | +5.0 | -0.7 | +11.0 |
| T1 | A: 4 - 3 | +7.0 | +1.7 | +12.7 |
| T1 | A: 4 - 1 | +77.0 | +71.0 | +82.7 |
| T1 | A2: 4 - 5 (m 4) | +5.0 | -1.0 | +10.7 |
| T1 | B: 4 - 5 (95%) | +5.0 | +0.3 | +9.7 |
| T24a | A: 4 - 2 (m 4) | -0.7 | -4.0 | +2.7 |
| T24a | A: 4 - 1 / 3 / 6 | -0.7 / +0.7 / -1.3 | -4.0 / -2.7 / -4.7 | +2.7 / +4.0 / +2.0 |
| T24a | B: 4 - 5 (95%) | -0.7 | -3.3 | +2.0 |
- Rule A: T1 UNRESOLVED (point +5.0 reaches the threshold, lower bound -0.7 is not > 0); T24a UNRESOLVED (upper +2.7 is not < +2). A2: not beating the family at either tier (T1: lower bounds vs 2 and 5 are < 0; T24a: all < 0). B: T1 "full-trace recipe better" (+5.0, lower +0.3 >= 0 but the point is >= 3); T24a unresolved.
- Picks: knap_long differs from every other arm's pick at both tiers (checked on the pick files), so no ties.
- C-0161 per rule A: **held** (no REPLACE, no LOSS at either decision tier). The machine rows in the prereg (`score.py`): win T1 met (+5.0 pts), win T24a not met (-0.7), kill T24a met at the point estimate (-0.7 < 0, CI [-3.3, +2.0]); score.py verdict "kill". The prereg states the interval rules govern the machine rows.
- Rule C vs knap (items): T1 knap_long cap->correct 23, correct->cap 10, wrong<->correct among both-finished +11 / -9, net +15 items; (23 - 10) / 15 = 0.87 >= 0.5 (termination). T1 grid -2 net, knap_short 0 net, uniform -216 net. T24a knap_long: cap->correct 6, correct->cap 7, net -2 items (no gain to attribute); prog +2 net (cap->correct 7, correct->cap 5).

### By level / subject / tokens (full tables in tables.md)
- T1 knap_long vs knap by level (acc %, cap %): L1 93 / 85, L2 86 / 84, L3 88 / 81, L4 77 / 67, L5 56 / 56; cap-hit falls at L3-L5 (6 / 15 / 29 vs 8 / 26 / 36); L5 accuracy equal. By subject: Geometry 65 vs 50, Precalculus 69 vs 54, Prealgebra 90 vs 82, Counting 70 vs 74, Algebra 90 vs 89.
- T24a: all arms within 88.3-90.3 overall; the level-5 row is 75-83, with prog 83 and grid 75. Differences are 1-4 items per cell, no breakdown cell shows a consistent gap for arm 4.
- Tokens (mean / p50 / p90, finished): T1 knap 5280 / 4359 / 10165, knap_long 5400 / 4065 / 11330; T24a knap 4912 / 3674 / 10189, knap_long 4840 / 3528 / 9884; fp16 4645 / 3429 / 9413.
- Signals: in the idx 142 T1 case knap_long loops on one sentence to the cap (margin median 12.62, entropy 0.046) while knap finishes at 13,082 tokens (margin 3.12, entropy 0.468); see examples.md for 5 cases per tier with tails.

### Memory (modeled, Q-038 function; claims are about this budget, not a measured end-to-end peak)
| tier | arm | modeled GiB | over tier % | fits x1.01 | measured peak GiB (engine, resident weights) |
|---|---|---|---|---|---|
| T1 (6.173) | uniform / knap / grid / knap_long / knap_short | 6.234 / 6.219 / 6.219 / 6.220 / 6.219 | +0.98 / +0.75 / +0.75 / +0.76 / +0.75 | all | 48.95 / 20.43 / 21.2 / 21.2 / 20.28 |
| T24a (18.456) | uniform / knap / grid / knap_long / knap_short / prog | 18.622 / 18.614 / 18.271 / 18.622 / 18.622 / 18.612 | +0.90 / +0.86 / -1.00 / +0.90 / +0.90 / +0.85 | all | 32.94 / 30.78 / 30.32 / 31.46 / 31.57 / 18.59 |
Arm 6 modeled value is the exec_7 s = 11,776 figure (`results/probes/prog_mem_11776.json`); its measured peak is from a different engine (engine93pg). T24a grid is 1.00 % under the tier, the others 0.85-0.90 % over.

### Missing / caveats
- T24c: not run (branch (iii)). fp16 ran at B 16 on engine93x 'fp'; the other arms at B 24 on engine93sw (arm 6 on engine93pg).
- Per-item sampler seed shared across arms; one run per arm (no repeat seeds).

### Cleanup
Created `code/final94x.py` and the result files listed above; no temp files. Nothing deleted.

## exec_7 (2026-12-10, arm 6 progressive KV4 -> KV2 at T24a on engine93pg)
Nothing outside experiments/E-0094 changed; prereg.md / prereg.lock untouched. (The brief's template text says E-0086; this is E-0094.)

### 1. s per Q-039 (measured on engine93pg, B 24, p 832, L 16,384; `results/probes/prog_s.json`, `prog_mem_<s>.json`, one process per s)
- Charge = same function as the other arms (`picks94.deployed`: CONST + W4 formula bytes + c + B x KV bytes) with the KV term of arm 6's own schedule, 24 x max(KV4(p+s), KV2(p+L)) per row bytes, plus extra.
- extra = measured non-weight peak (peak_alloc - memory_allocated before eng.alloc, as tier94) - 24 x formula KV - c (c = 1.165 GiB, the Q-038 fit). It holds the pg fixed buffers beyond c, the arena padding and the switch spike.
- T24a = 18.456 GiB, cap 1.01x = 18.640 GiB. W4 + CONST + c = 6.930 GiB.

| s | non-weight peak (GB) | 24 x KV formula (GB) | extra (GiB) | deployed (GiB) | slack to cap (GiB) | fits |
|---|---|---|---|---|---|---|
| 11,776 | 13.794 | 11.852 | 0.645 | 18.612 (+0.85 % over T24a) | +0.028 | yes |
| 11,904 | 13.920 | 11.972 | 0.649 | 18.729 (+1.48 %) | -0.089 | no |

- **s = 11,776** (generated tokens at KV4; the cache is re-quantized to KV2 when row generated count reaches 11,776), measured peak at B 24 = 13.794 GB non-weight, slack 0.028 GiB (0.15 % of the cap). s = 0 is not needed: the cell is feasible.
- Note: a first single-process probe of 11,648 / 11,776 / 11,904 (`prog_mem_multi.json`) had a growing base from leftovers of the freed engines (6.17 -> 6.27 GB); the s values above are the clean one-process-per-s runs. The 11,648 row of the multi file (extra 0.640 GiB) agrees.

### 2. Runner and smoke
- `code/run94pg.py` (copy of run94.py; engine93pg.Engine(model, s, 832, cap); extra args --s, --memonly, --slist), `code/lane94p.sh` (modes mem / smoke1 / smoke8 / run, GPU lock). Pick `results/picks/T24a_prog.json` = W4 uniform, KV4 g128, no pruning (same AWQ W4 route as the other arms).
- Smoke (details in `results/smoke/smoke.md` "exec_7"): 4 items, cap 600, s = 300 (switch inside the run): B 1 vs B 8 gen_ids identical 4 / 4, 600 tokens each (all cap_open_think at this short cap).
- Code hash is not recomputed (no code/ hash step for a full run is requested in this call); run94pg.py unchanged since the smoke.

### 3. Launched
| run id | GPU | cmd | state |
|---|---|---|---|
| E-0094-x7prog | 6 | `bash code/lane94p.sh 6 run 11776` (n 300, B 24, cap 16384; rows to `results/math/T24a_prog.jsonl`; arms.jsonl record at the end) | running, pid 703880; early rate 970 tok/s at short context |
Relaunch the same command to continue (finished item ids are skipped). Cap 5 GPU-h; expected under 3.

### 4. Not done / missing
- Results of arm 6 (the run is in progress); no accuracy or output analysis yet.
- Calls: exec_7 added `code/run94pg.py`, `code/lane94p.sh`, `results/picks/T24a_prog.json`, `results/probes/prog_*.json`, `results/smoke/prog/`, `results/logs/E-0094-x7*.log`; edited `jobs.jsonl`, `results/smoke/smoke.md`, `report.md`.
- Cleanup: GPU lock dir is removed by the lane at its end; no temp files outside results/. Left on purpose: smoke rows (cited in smoke.md).


# Report E-0094

## exec_6 (2026-12-10 ~20:40-21:05 UTC): run94.py written and smoked; branch (iii) launched on arms 0-5
GPU-h cap 34 (prereg <= 40). prereg.md / prereg.lock untouched. Nothing outside experiments/E-0094 changed.

### 1. Q-038 deviations (recorded; all PI-approved in decision Q-038)
1. Overhead fit: free-slope fit non_weight = c + 1,114,112 x kvlayout B/token (c = 1.165 GiB) instead of Q-036's fixed 32 x L slope. Tiers T1 6.173, T24a 18.456, T24c 14.101 GiB (cap 1.01x); T1 moved +0.79 GiB from the p1 value.
2. Branch (iii) (T24a + T1, n 300) is the run branch: gate 33.2 GPU-h (36.3 with re-pricing) at the sp3 rate; engine93sw is +10-17 % faster, same branch. T24c is not run.
3. Arm 6 (progressive KV) is unbuilt (E-0093 step 15). It is NOT run here; its T24a cell stays missing (prereg: an unmeasured rival blocks REPLACE and A2, not LOSS).
4. Runner choices not fixed by the prereg: items = the first 300 of HuggingFaceH4/MATH-500 (positions 0-299, idx = position); sampler seed base 89000 (E-0089's), per-item rng [89000, idx] shared by all arms; physical batch 24 for every arm, T1 included (review_3: batch is a speed choice, engine batch-invariant; the T1 memory claim stays the logical-B 1 formula); fp16 at B 16 (bf16 KV 17K x 16 rows) on engine93x mode 'fp' (not the packed engine); fp16 and T1/T24a picks run on the same item set.

### 2. Runner and smoke
- `code/run94.py`: one arm per process, engine93sw (`E-0093/code/engine93sw.py`, read-only), pick from `results/picks/<tier>_<arm>.json`. Rows per item to `results/math/<arm>.jsonl`: answer, correct, ftype (correct / wrong_answer / no_boxed / stop_open_think / cap_open_think / cap_after_think), closed_think, hit_cap (= unfinished), n_tokens, gen_ids, margin / logprob / entropy summaries, level, subject. Resume by item id. Per arm to `results/math/arms.jsonl`: measured peak (max_memory_allocated incl. packed weights, not the registered hybrid number), kvlayout B/token, kv_packed, formula_gib of the pick.
- Smoke (`results/smoke/smoke.md` "exec_6"): 4 items, B 1 vs B 8 on a pruned mixed pick: **gen_ids identical 4 / 4**; scorer known-answer cases all as expected. Code hash f44fa0ad2fc05ca43b051f35df131476941c351ed35dc7de48aa3fa3936511b0 (taken before the lane scripts; code/ unchanged after).

### 3. Launched (`code/launch94m.sh`, lanes `code/lane94m.sh`, n 300, cap 16384, resume-safe: relaunch the same lane to continue)
| run id | GPU | arms in order |
|---|---|---|
| E-0094-x6m1 | 1 | T24a_knap, T24a_knap_long, T1_knap_long |
| E-0094-x6m2 | 2 | T24a_grid, T24a_knap_short, T1_knap_short |
| E-0094-x6m3 | 3 | T24a_uniform, T1_knap  (slot for T24a_prog / arm 6 goes after these when it exists) |
| E-0094-x6m4 | 4 | T1_uniform, T1_grid |
| E-0094-x6m0 | 0 | fp16 (arm 0, B 16) |
- 11 arms = fp16 + 5 x T1 + 5 x T24a. Early rates (first 2 min, short contexts): 470 (fp16), 580-630 (T24a), 930 (T24a_uniform), 1,100 (T1_uniform) tok/s; the gate assumed 397-464 at long context.
- Expected end: ~1.5-2 h per arm, so lanes 1 and 2 (3 arms) about 5-6 h, lane 3 / 4 about 3-4 h, fp16 about 2-3 h (from 21:00 UTC); GPU-h about 17-20 for the 11 arms, inside the 34 cap. If a lane ends non-zero, relaunch `bash code/lane94m.sh <gpu> <remaining arms>` (finished items are skipped).
- GPUs 5-7 are E-0091's and were not touched.

### 4. How the next call builds the tables
1. Check `jobs.jsonl` end lines for E-0094-x6m0..4 (rc 0) and `wc -l results/math/*.jsonl` = 300 per arm (11 files).
2. Per tier and arm: accuracy, unfinished (hit_cap) rate split cap_open_think / cap_after_think, tokens, by level and subject; paired bootstrap on the common 300 ids for rules A (arm 4 vs 2, vs 1 and 3), B (4 vs 5), C (cap->correct / correct->cap transitions vs arm 2); write `results/per_unit.jsonl` (metric acc, group `<tier>/<arm>`, unit id, `by` level / subject) and run `scripts/score.py`. Margin / entropy summaries are already in the rows; gen_ids allow re-scoring.
3. T24a arm 6 and the whole T24c tier are missing cells (named, not run): A2 is UNRESOLVED at T24a; REPLACE is blocked at T24a while arm 6 is unmeasured.
4. Slot for arm 6: when E-0093 step 15 provides it, run `T24a_prog` with a pick file results/picks/T24a_prog.json (the same arch as the progressive schedule; run94 needs the progressive engine, not engine93sw).

### Jobs (this call)
E-0094-x6smoke (rc 0), E-0094-x6m0 .. x6m4 (running).
### Calls / files (this call)
- New: `code/run94.py`, `code/smoke94.sh`, `code/lane94m.sh`, `code/launch94m.sh`; edited `results/smoke/smoke.md` (appended), `jobs.jsonl`, `report.md`. Outputs: `results/smoke/run94/`, `results/math/`, `results/logs/E-0094-x6*.log`.
- Cleanup: no temp files created outside results/; the smoke fp16 rows were deleted; GPU lock dirs are removed by each lane at its end.


## exec_5 (2026-12-10 ~18:00-19:00 UTC): picks written, gate computed, MATH-500 not launched
GPU-h this call: about 0.35 (grid J, GPU 0, E-0094-x5grid, 56 pairs). prereg.md / prereg.lock untouched. Nothing outside experiments/E-0094 changed.

### 1. Step 1: lanes
- results/scores: 36 `.done`; results/jmarg: 36 `.done`. All scorer lanes ended rc 0 (x4score2, x4score6, x5score1/3/4/5/7 end lines in jobs.jsonl; x4tiermarg rc 0).
- Measured time (sum of the per-layer seconds in the `.done` files): **scorer 12.81 GPU-h** (exec_2/4 estimates were 10 and 4.5; the layer-0 rate
  did not hold, because several workers shared the GPUs' time), **j94 marginals 2.55 GPU-h**.

### 2. Step 2: overhead per Q-036 (code/picks94.py `overheads`, edited)
- Probe rows (6: 3 configs x B 1 / 24) give non_weight = 24.35 GB (cheapest, W4+KV2; kvlayout 20,736 B/token) and 44.89 GB (W4+KV4; 39,168 B/token), equal at B 1 and 24.
- **Q-036's form (slope fixed at 32 x L x kvlayout bytes/token, L = 17,216) does not fit**: its per-config c would be 12.04 GiB (KV2) and 21.71 GiB (KV4),
  a 9.7 GiB spread, so there is no single c. The engine's slope is not 32 x 17,216 but 64 x 17,408 = 2 x 32 x Tmax (1,114,112 B per kvlayout byte/token; the factor 2 is
  not explained here; the probe measures max_memory_allocated, so it may include a transient copy while the buffers are built).
- **What I used (deviation, decision needed if you disagree): free-slope fit** non_weight = c + 1,114,112 x kvlayout bytes/token over the 6 rows:
  **c = 1,250,426,880 B = 1.165 GiB**, residual max 3.8e-6 B (2 distinct x values, so the fit is exact). Memory = W formula + const + c + B x 17,216 x kvlayout bytes/token, logical B (1 or 24).
- Tiers under this formula (GiB; cap = 1.01 x tier, D-056): T1 6.173 (cap 6.235), T24a 18.456 (18.640), T24c 14.101 (14.242). Frozen p1 values were 5.387 / 18.49 / 14.13, so T1 moved by +0.79 GiB; T24a, T24c by -0.03.
- Per pick, the engine padded peak is `base (30.4 GB dense bf16 W) + c + slope x kvlayout bytes/token`, from the fit, NOT measured per pick (table in section 3).

### 3. Step 3: picks (results/picks/: `<tier>_<arm>.json`, `picks.json`, `table.md`, `grid_pairs.json`, `grid_J.json`)
- Arm 3 grid: 56 distinct (W point, KV point) pairs over the 3 tiers, J measured by `j94 --mode arch` on GPU 0 (E-0094-x5grid, rc 0, about 20 s each). Per tier the lowest J that fits.
- Arm 6 (progressive KV) is not built: no picks for T24a / T24c arm 6.
- T1 knap / grid for E-0091: `results/picks/T1_knap.json`, `T1_grid.json` (same arch format as the other picks).
- All 15 picks fit their cap (over tier between -1.00 % and +0.99 %). T24a grid is the one pick below the tier (-1.00 %), because the grid's feasible pairs are a discrete set.

| tier | arm | formula GiB | vs tier % | engine padded peak GiB (fit) | W 2/3/4 of 252 | J (grid) / objective (knap) |
|---|---|---|---|---|---|---|
| T1 | uniform | 6.2338 | +0.99 | 89.17 | 252/0/0 (W2, K8 p16, V8 p48) | rule |
| T1 | knap | 6.2195 | +0.75 | 47.10 | 54/122/76 | 0.0271 |
| T1 | grid | 6.2194 | +0.75 | 48.42 | 56/126/70 | J 0.0471 |
| T1 | knap_long | 6.2196 | +0.76 | 48.44 | 73/114/65 | 0.0973 |
| T1 | knap_short | 6.2192 | +0.75 | 47.21 | 64/124/64 | 0.1341 |
| T24a | uniform | 18.6217 | +0.90 | 61.08 | 0/0/252 (W4, K3 p16, V3 g32 p16) | rule |
| T24a | knap | 18.6139 | +0.86 | 61.13 | 0/14/238 | 0.000133 |
| T24a | grid | 18.2706 | -1.00 | 60.21 | 0/14/238 | J 0.00796 |
| T24a | knap_long | 18.6222 | +0.90 | 61.82 | 17/48/187 | 0.0146 |
| T24a | knap_short | 18.6222 | +0.90 | 61.66 | 15/41/196 | 0.0258 |
| T24c | uniform | 14.2339 | +0.95 | 53.61 | 252/0/0 (W2, K3 p48, V2 g32) | rule |
| T24c | knap | 14.2258 | +0.89 | 49.32 | 0/15/237 | 0.00183 |
| T24c | grid | 14.2338 | +0.95 | 49.49 | 1/24/227 | J 0.0121 |
| T24c | knap_long | 14.2262 | +0.89 | 50.02 | 19/49/184 | 0.0260 |
| T24c | knap_short | 14.2222 | +0.86 | 49.82 | 16/41/195 | 0.0376 |

(The K / V bit, group and prune mix of every pick is in `results/picks/table.md`.)
- Facts from the table: at T24a and T24c the knap picks (arm 2) are 0 / 14-15 W3 and the rest W4 or W3, with no W2 at all; the two score arms (4, 5) spend 15-19 linears on W2 and 41-49 on W3.
  At T1 every learned arm mixes W2 / W3 / W4 (54-73 W2). The uniform picks differ strongly (W2 with 8-bit K / V at T1). All peaks fit one 96 GB GPU (the largest, T1 uniform, 89.2 GiB).
- The engine padded peak is 47-62 GiB for every non-uniform pick at both batch sizes, because the engine allocates 32 rows at any B (exec_4 §4).
- Score-arm objective values (arms 4 / 5) are mean dNLL sums over the 36-layer scorer; they are not comparable with arm 2's J sums (different units).

### 4. Step 4: budget gate (`code/gate94.py`, results/gate/gate_exec5_<rate>.json), measured inputs
Inputs: calibration 0.22 GPU-h, scoring 12.81 (measured), re-pricing 3.1 (marginals 2.55 + grid 0.31 + layers 0-1 / ref about 0.2, an estimate), 8,000 tokens per item, 18 distinct evaluations in (i)/(ii) (arm 6 counted although unbuilt).

| branch | rate 396.9 (sp3, measured) total / +reprice | rate 436.6 (sw +10 %) | rate 464.4 (sw +17 %) |
|---|---|---|---|
| (i) 3 tiers n 500 | 63.4 / 66.5 | 58.8 / 61.9 | 56.1 / 59.2 |
| (ii) 3 tiers n 300 | 43.3 / 46.4 | 40.5 / 43.6 | 38.9 / 42.0 |
| (iii) T24a + T1 n 300 | **33.2** / 36.3 | 31.4 / 34.5 | 30.3 / 33.4 |
| (iv) T24a n 300 | 24.8 / 27.9 | 23.7 / 26.8 | 23.1 / 26.2 |

- **Gate: passes at (iii) (T24a + T1, n 300, 12 evaluations, 20.2 GPU-h of generation, total 33.2 / 36.3 with re-pricing), at the measured sp3 rate.** (ii) fails (43.3) except at the sw +17 % upper
  figure and only without the re-pricing term. So the registered rule picks (iii), which is also the first branch that fits with re-pricing at every rate.
- Engine: engine93sp3 for the gate (396.9 tok/s measured at B 24, ctx 16K, knap5.155 picks, E-0093 s12). engine93sw (+10-17 %, packed W GEMM) is only measured on E-0093's configs;
  its kernel serves b 2 / 3 / 4 but is untested on these picks (pruned K / V mixes), so I did not rely on it. It would not change the branch.
- **Not launched.** (1) No MATH-500 runner for engine93sp3 exists for E-0094: run89 is on engine85 (old), run91k is E-0091's non-thinking runner on E-0091's items. A thinking-16K MATH-500 runner (per-item seeds as run89, resume by item id, B 24 for every arm, items 300 of 500, arm to pick file) has to be written and smoked, and per rule 8 a new runner is checked before launch.
  (2) Arm 6 does not exist, yet the prereg's rival list for T24a freezes it. (3) The 30 GPU-h cap of this call is fine for (iii) (20.2 h).
  What would unblock: PI approves branch (iii) and the picks, a runner call writes `run94.py` from run91k.py + run89.py (smoke on 2 items per arm), and PI decides about arm 6 (build, or drop at T24a with the prereg's "unmeasured rival" clause).

### Calls / files (this call)
- New: `code/lane94k.sh`, `code/summ94.py`. Edited: `code/picks94.py` (`overheads`: free-slope KV-independent c; `fit` written into picks.json).
- Outputs: `results/picks/`, `results/gate/gate_exec5_{396.9,436.6,464.4}.json`, `results/logs/E-0094-x5grid.log`, `jobs.jsonl`.
- Cleanup: deleted the picks94 self-test output in the session scratchpad. No process or GPU lock is left.


## exec_4 (2026-12-10 17:28-17:45 UTC): Q-035 guard PASS; scorer, tier probe and J marginals launched
GPU-h this call, until it ended: about 0.4 (GPU 2 and GPU 6 from 17:33). Running lanes add about 4.5 (scorer) + 2.5-3 (marginals) GPU-h after
this call ends. The 16 GPU-h cap holds if the rates below hold. prereg.md / prereg.lock untouched. Nothing outside experiments/E-0094 changed.
Code hash: 18bb9f103ed0aaa84a318c018067c896e70b951d2f4084ba8a99049f6fd5cb89.

### 1. Q-034 check recorded as a deviation (decision Q-035)
- Result: 47 / 48 within 0.001 nats/token. The one miss is trace 44 (n 83), V L33 b4 g128 p16, at +0.00101 (exec_3 §1). Q-035: proceed,
  with the ranking guard below instead of a new threshold.

### 2. Q-035 ranking guard: **PASS** (no GPU; `code/guard94.py` → `results/smoke/guard/{guard.json,guard.md}`)
- Data: the existing check rows at m 4,096. That is 8 traces × 6 components, exec_2's check_b plus exec_3's check_c. Scorer dNLL =
  `dnll_parallel`; decode dNLL = `dnll_decode`.
- Rule (Q-035): within each trace, take every pair of components whose decode dNLLs differ by > 0.002 nats/token. The scorer must
  order each such pair the same way decode does.
- **Pairs tested: 4 of 120. All 4 agree.** All 4 are on trace 23 (n 48), and each pairs V L13 b2 g64 p48 with another component:

| trace | a | b | decode diff | scorer diff |
|---|---|---|---|---|
| 23 | K L22 b3 g128 p16 | V L13 b2 g64 p48 | −0.00236 | −0.00140 |
| 23 | K L4 b2 g32 p32 | V L13 b2 g64 p48 | −0.00218 | −0.00101 |
| 23 | V L13 b2 g64 p48 | V L33 b4 g128 p16 | +0.00285 | +0.00193 |
| 23 | V L13 b2 g64 p48 | W L30 self_attn.q_proj w3 | +0.00255 | +0.00110 |

- On the other 7 traces, no pair differs by more than 0.002 in decode. Per trace, the decode dNLL span is 0.0012-0.0029, and the largest
  pair gap over all traces is 0.00285. So on those 7 traces the guard tests nothing.
- **Error next to signal (Q-035):**
  - Check error: |q_offset| has median 0.00029 and max 0.00101 (48 rows).
  - Median |component dNLL|: scorer 0.00029, decode 0.00113.
  - So the check error's median equals the median |scorer dNLL| (ratio ≈ 1.0), and it is about 0.25 of the median decode dNLL.
- Not required by Q-035, reported as facts:
  - Over all 120 pairs, the sign agrees in 91 (76%).
  - The full 6-component ranking is identical in 0 of 8 traces.
  - Per-trace scorer dNLL ranges include negative values on 7 of 8 traces, e.g. trace 30: −0.00081 … +0.00022.

### 3. Step 2: production scorer, launched
- `code/lane94f.sh <rid> score <gpu>`: it gates on guard.json PASS, then runs `score94b.py` (unchanged since exec_2's smoke).
  Claim files cover layers 0:36, and output goes to `results/scores/L<l>.jsonl` plus `.done`.
- **E-0094-x4score2 (GPU 2): running since 17:33.** fp16 pass 24 s, peak 36.4 GiB. Layer 0 wrote 1,447 rows in about 260 s (≈ 0.18 s per
  row; V rows 0.32 s). That is ≈ 870 s for the 4,848 rows of layer 0. Later layers run fewer layers (l..35), so the 36 layers take
  ≈ 4.5 GPU-h. This is a measurement on layer 0 only; exec_2 estimated 10.
- E-0094-x4score0 (GPU 0): exited rc 4 at once. E-0095 lane `run95d.py` (pid 657997) had taken GPU 0 seconds before.
- **E-0094-x4score6** (`code/lane94g.sh`, a waiting lane): it waits up to 12 h for GPU 6 or GPU 0 to be empty (two checks 300 s apart,
  not locked). Then it joins the claims, or it exits 0 if all 36 layers are done. GPU 6 is held by x4tiermarg until the marginals end.

### 4. Step 3: tier probe done; arm 2 / 3 J marginals running
- **tier94 (lane x4tiermarg, GPU 6, rc 0 at 17:33)** → `results/tiers/tier94.json`. Non-weight peak (max_alloc − alloc before eng.alloc):

| config | B 1 | B 24 | packed KV bytes / token (eng) |
|---|---|---|---|
| cheapest (W2 K2 V2) | 22.68 GiB | 22.68 GiB | 20,736 |
| W4 + KV2 | 22.68 GiB | 22.68 GiB | 20,736 |
| W4 + KV4 | 41.81 GiB | 41.81 GiB | 39,168 |

- **Fact that matters for step 4:** the peak is the same at B 1 and B 24. engine93s.alloc rounds the buffers up to whole MF = 32-row
  slices (`engine93s.py:163`, `-(-B // MF) * MF`), so every B ≤ 32 allocates 32 rows.
  - picks94's overhead(B) = non_weight − B × 17,216 × kvlayout bytes / token therefore holds the (32 − B) padding rows. That makes it
    depend on the config. Computed with picks94's own functions: B 1: 22.35 GiB (KV2), 41.18 GiB (KV4), mean 28.62; B 24: 14.70 GiB (KV2),
    26.73 GiB (KV4), mean 18.71.
  - picks94 uses the mean over the 3 configs at each B. In the fit rule this constant cancels except inside the 1% margin, because it
    is in both the tier and the candidate. Next call: decide before running the picks whether to keep that mean or set overhead to
    the KV-independent part (the PI's call; I did not change picks94).
- **j94 marginals (same lane, after tier94):** started 17:34. Layers 0-1 were skipped (`.done` from exec_3); J_ref = 0.006500, as
  in exec_3. The rate measured in exec_3 gives ≈ 2.5-3 GPU-h for layers 2-35, so it should end around 20:00-20:30 UTC. Then x4score6
  takes GPU 6 for the remaining scorer layers.

### 5. Steps 4-5: not run in this call (inputs still being computed). What the next call does
1. Check the lanes: x4score2, x4score6, x4tiermarg. Use their logs and jobs.jsonl end lines, plus `ls results/scores/*.done | wc -l` =
   36 and `ls results/jmarg/*.done` = 36.
2. Decide the overhead(B) question (§4). Then run `python code/picks94.py --tiers results/tiers/tier94.json --jmarg results/jmarg
   --scores results/scores --out results/picks` on CPU. The arms 3 grid J pairs need `j94.py --mode arch` on a GPU (≈ 21 s each, ≤ 72).
   Write `results/picks/` including T1 knap / grid for E-0091.
3. Gate (`code/gate94.py`): use the measured scorer time (sum of the `.done` seconds) in place of the 10 GPU-h estimate, and the
   sp3 throughput of 396.9 tok/s. With the scorer at ≈ 4.5 GPU-h, exec_3's table moves down by ≈ 5.5 GPU-h: (ii) would be ≈ 35 GPU-h
   (≈ 39 with re-pricing), under 40. That is a projection, not a measurement. Launch MATH-500 only if the gate passes.

### Jobs (this call)
| run id | GPU | what | state at the end of this call |
|---|---|---|---|
| E-0094-x4score0 | 0 | scorer worker | rc 4 (GPU 0 taken by E-0095 first) |
| E-0094-x4score2 | 2 | scorer worker (claims) | running, pid 658646 (wrapper) |
| E-0094-x4tiermarg | 6 | tier94 (rc 0) → j94 marginals layers 2-35 | running, pid 658661 |
| E-0094-x4score6 | wait (6, 0) | scorer worker, waits for an empty GPU | waiting, pid 659467 |

## exec_3 (2026-12-10 17:00-17:40 UTC): Q-034 check FAILED 47 / 48; stopped before the scorer
GPU-h this call: 0.69. That is GPU 0 17:05-17:27 (check), GPU 6 17:10-17:28 (two j94 checks, then 16 min of marginals). GPU 2 was never
used: lane x3score waited for the check and then exited rc 3. prereg.md / prereg.lock untouched. Nothing outside experiments/E-0094 changed.
Code hash (find code -type f | sort | xargs sha256sum | sha256sum): 46a95cdcda2b3cb3bc531551d3536d36db4919b72ee45324e1434d45927ad76d.

### 1. Step 1: the Q-034 option-A check (deviation, decision Q-034). Result: FAIL
- Criterion: |q_offset| = |mean_t(log p_q_sim − log p_q_dec)| <= 0.001 nats/token at m = 4,096, for every (trace, component).
  Scope: 8 traces × the 6 components. The scorer's fp16 path against itself must be exactly 0.
- Code: `code/check94c.py`. It is check94b's code with 2 changes: traces are chosen by `--idx`, and the q_offset criterion is added. The 4
  new traces ran on GPU 0 at B 4 (lane E-0094-x3main, `code/lane94e.sh`). They were pooled with exec_2's 4 traces (q_offset from
  check_b/diag.json, the same quantity). Outputs: `results/smoke/check_c/{check.json, check_tokens.npz, table.md}`.
- Traces:
  - prompts < 128 tokens: 23 (n 48), 29 (n 52), 44 (n 83), 19 (n 125). That is 4, and the brief asks for >= 3.
  - prompts > 128 tokens: 21 (n 129), 18 (n 171), 30 (n 277), 38 (n 340).
- **Result: 47 / 48 within 0.001; max |q_offset| = 0.00101. fp16 sim vs itself = 0 bitwise on all 8 traces.**
  **Failing row: trace 44 (n 83, deferred masks), V L33 b4 g128 p16: q_offset = +0.00101.** At the shorter prefixes the same row
  gives +0.00181 (m 400), +0.00216 (m 1,024) and +0.00171 (m 2,048).
- The next largest rows: W L9 down w2 on trace 44 at −0.00085, V L13 b2 g64 p48 on trace 23 at +0.00097 (exec_2), and K L4 b2 g32
  p32 on trace 29 at −0.00068. Full table: `results/smoke/check_c/table.md`.
- Facts on the size of the margin (from `check_tokens.npz`):
  - Per token, q_offset has sd 0.028-0.030 nats on every row looked at, W rows included.
  - So the mean of 4,096 tokens has a standard error of about 0.00045, if tokens were independent. The 0.001 tolerance is 2.2 of
    those SE.
  - If the 48 rows held only noise of that size, the expected largest |mean| would be about 2.31 × 0.00045 ≈ 0.00104.
  - The failing row is spread over many tokens, not a few: its 10 largest tokens make 3% of the sum. Without them the mean is +0.00098.
  - The W rows have no cache rule, and they reach the same size: −0.00085 and −0.00060 on traces 44 and 18.
  - The signed q_offsets of the 48 rows sit on both sides of 0 (24 positive / 24 negative).
- The registered gap (exec_2's criterion) on the 4 new traces: 19 / 24 within 0.001, max 0.00156. The fp offset is −0.0004 to
  −0.0013 per trace, as in exec_2.
- I did not interpret further. **Smallest changes that would let step 2 go on (PI decision):**
  - (a) Accept 47 / 48, with the failing row and its size reported.
  - (b) Set the tolerance relative to the measured per-token noise, e.g. |q_offset| <= 3 × sd / sqrt(m). That is ≈ 0.0013 here, and
    all 48 rows pass.
  - (c) Evaluate at the full trace length instead of 4,096. The SE shrinks with m. It costs about 1 GPU-h for 8 traces.
  The scorer (`score94b.py`, unchanged since exec_2's smoke) launches as `bash code/lane94e.sh <rid> main|score <gpu>`. The
  lane's gate is `check_c/check.json` "PASS", which is false now: (a) or (b) needs a one-line gate change, or a direct
  `score94b.py` launch.

### 2. Step 2: production scorer. NOT run (check failed)
The lanes were E-0094-x3main (GPU 0, rc 2: "check did not pass; stop before scoring") and E-0094-x3score (GPU 2, rc 3). No
`results/scores/`.

### 3. Step 3, arms 2 / 3 (old objective under the sp3 rule): code built and checked, run stopped at layer 2 of 36
- **Which code and data the old picks used (records, read-only):**
  - The knapsack finals (`search_tf5/save/awq_table/2611101700_..._finals/archs.csv`) came from search_mckp.py. That is DP-MCKP over
    per-module marginal J, where the marginal is J(ref with m := o) − J(ref), ref is every module at max quality, and the marginal
    is clamped at 0 inside the DP.
  - Its iter_mckp.stats (marginals) is on neither /SSD nor /NAS/SJ/actquant/search/save. There is no awq_table there.
  - J is the project's eval_loss path in E-0062 score62.py `phase_j` (= E-0051 run51.py phase_j): JSD(FP ‖ quantized) per token over
    the last 512 tokens of 16 gov_report docs × 8,192 tokens. The docs are E-0051 `results/inputs/qwen3.pt` 'gov', sha 79333b2e….
    The value is a per-doc token mean, then the mean over docs. The LEDGER line "16 gov_report documents" is the same J.
  - The grid (E-0021 / E-0023) was the lowest-J row under the cap among the 520 rows of
    `rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats`. Those were split-grid seed configs from stage-1 per-axis fronts
    (tests/analysis/rashomon_select.py). The stats file is not on this machine, and the generator of the 512 seed rows was not found.
- **Built: `code/j94.py`.** It is phase_j's J on the engine93sp3 fake rule:
  - It uses sim94b. The first 7,680 tokens are the prompt and the last 512 are decode positions with the sp3 thresholds.
  - Marginals follow search_mckp's rule. ref = W4 everywhere, K / V (8, 128) p0. W options are 2 / 3. K / V options are the 39
    non-ref options of the space.
  - K / V options run only rows n−1.. through layers l..35, because prompt rows are unchanged by a K / V option. W options run the
    full forward from layer l.
  - Deviations from phase_j: per-token decode thresholds instead of prefill + 4 stride-128 chunks; the FP reference is the same bf16
    simulator; gov only.
- **Check (`results/smoke/j_check/check.json`, 2 docs, layer 30):**
  - The ref through the full path from x_l equals the ref pass exactly (0.0 on both docs).
  - Decode-row path vs full path: per-doc marginals differ by up to 7.8e-5 (K2 g32 p32), 5.1e-5 (V2 g64 p48) and 3.4e-5 (K3 g128 p0).
  - Single-layer per-doc marginals at layer 30 are 5e-5 to 1.8e-4. So this bf16 row-count rounding is the same size as a one-layer
    marginal, and its sign varies across docs.
  - Because of that, K / V marginals are taken against a reference on the same decode-row path (row 'ref_fast' per layer).
  - The old objective's own measurement had the same noise floor, which is why search_mckp clamps negatives. I did not test the
    alternative of running K / V options on the full path. It would take about 8 GPU-h instead of about 1.5.
- **Production run E-0094-x3jmarg (GPU 6), stopped at 17:28 when the check failed:**
  - Layers 0 and 1 are complete (`results/jmarg/L00, L01.jsonl`, 92 rows each + ref_fast; J_ref = 0.006500).
  - L02.jsonl is partial and gets rewritten on relaunch: j94 skips layers with a `.done` file.
  - Measured rate: layer 0 took 469 s (78 K / V options at 3.8 s each over 16 docs, plus 14 W options). Layers get cheaper
    toward 35, so the estimate for all 36 layers is ≈ 2.5-3 GPU-h.
  - Layer 0/1 marginals: K / V −3e-5 … +1.0e-3; W −1e-5 … +4.3e-4.
  - Relaunch: `bash code/lane94j.sh <rid> marg <gpu>`.
- **Grid (arm 3):** `code/picks94.py` rebuilds the split grid as search_mckp's JOINT product.
  - It builds a W-axis DP front (24 points) and a KV-axis front (64 points) from the same marginals.
  - Per tier, each W point is paired with the most expensive KV point that fits.
  - Those pairs get real J via `j94.py --mode arch` (≈ 21 s each, ≤ 72 pairs), and the lowest J that fits is the pick (E-0021 rule).
  - This is a reconstruction, not the 520-row file.
- **Tier probe `code/tier94.py` (+ `lane94t.sh`):**
  - What it measures: the engine93sp3 non-weight peak (max_memory_allocated − allocated before alloc). Setup: prefill 832, then 8
    decode steps at lens ≈ 17,216, B 1 / 24, for cheapest / W4+KV2 / W4+KV4.
  - Why it is needed: the E-0093 s12 bench logs the peak but not the resident weights, so the term cannot be read from it.
  - Status: queued behind jmarg on GPU 6 and stopped before it started. It is not run and not smoke-tested.

### 4. Step 4 (tiers, picks): code only, `code/picks94.py`. `results/picks/` NOT written
- What the code computes:
  - deployed(arch, B) = const + W formula bytes (e0013_frame) + B × 17,216 × kvlayout sp3 bytes per token (per layer and part)
    + overhead(B). overhead(B) comes from tier94, as the mean over the 3 configs.
  - fits iff deployed <= 1.01 × tier (D-056).
  - Tiers use the prereg definitions with p1's defining configs: T1 = 0.85 × W4+KV2 @1, T24a = mid(W4+KV2, W4+KV4) @24,
    T24c = mid(cheapest, W4+KV2) @24. The frozen p1 values (5.387 / 18.49 / 14.13 GiB) are printed alongside.
  - Arms: 1 uniform (frozen rule; ties → more W, then less K pruning); 2 knap (J marginals); 3 grid (§3); 4 / 5 (dNLL_long / short);
    6 listed as missing (no progressive-KV schedule on engine93sp3).
- Self-test (`--selftest`, synthetic costs, 1 s, PASS on every item):
  - The DP equals brute force on a 3-module instance (0.260842 both).
  - The DP pick fits the cap, and its objective equals the recomputed sum.
  - The per-layer kvlayout sum equals kvlayout.kv_bytes_per_token exactly.
- Not run on real data: tier94, the scores and the full marginals are missing. T1 knap / grid for E-0091: not produced.

### 5. Step 5 budget gate (`code/gate94.py`, `results/gate/`). Preliminary; no launch
- Rate used: **396.9 tok/s**. That is engine93sp3 at B 24, ctx 16,384, knap5.155 (E-0093 `results/s12/bench_sp3_knap5.155.json`;
  grid5.155 gives 415.4). The 250-290 tok/s in the brief are engine93sp2 (bench_sp2_knap5.155: 248.8).
- Other inputs:
  - 8,000 tokens per item: p1's frozen conservative mean. The calibration fp16 traces averaged 6,675.
  - Calibration 0.22 GPU-h (measured, exec_1).
  - Scoring 10 GPU-h: exec_2's estimate, NOT measured, because the scorer never ran.
  - Re-pricing of arms 2 / 3: 4 GPU-h (j94 marginals ≈ 3 + grid J ≈ 0.4, rounded up). This term is not in the registered formula.

| branch | evaluations | eval GPU-h | total registered | + re-pricing | at 250 tok/s (+ re-pricing) |
|---|---|---|---|---|---|
| (i) 3 tiers, n 500 | 18 | 50.4 | 60.6 | 64.6 | 94.2 |
| (ii) 3 tiers, n 300 | 18 | 30.2 | 40.5 | 44.5 | 62.2 |
| (iii) T24a + T1, n 300 | 12 | 20.2 | 30.4 | 34.4 | 46.2 |
| (iv) T24a, n 300 | 7 | 11.8 | 22.0 | 26.0 | 32.9 |

- First branch <= 40 GPU-h: **(iii)** at the measured 396.9 tok/s, with or without re-pricing. At 250 tok/s it would be (iv).
- (ii) misses by 0.5 GPU-h without re-pricing, so the measured scorer time decides how close it is. The MATH-500 run was not
  launched: the check failed, and the picks do not exist.

### Jobs (this call)
| run id | GPU | what | end |
|---|---|---|---|
| E-0094-x3main | 0 | check94c smoke (M 300) + Q-034 check (M 4096) | rc 2 (check failed), 17:05-17:27 |
| E-0094-x3score | 2 | wait for the check, then scorer | rc 3, GPU never used |
| E-0094-x3jcheck, x3jcheck2 | 6 | j94 --mode check (2 docs, layer 30) | rc 0, about 1 min each |
| E-0094-x3jmarg | 6 | j94 marginals, 16 docs, 36 layers | stopped by pid (rc 143) at 17:28, layers 0-1 done |
| E-0094-x3tier | 6 | tier94, waiting for the gpu6 lock | stopped by pid (rc 143), never started |

## exec_2 (2026-12-10 16:20-17:10 UTC): scorer moved to the engine93sp3 rule; registered exactness check infeasible as written
Steps run: (1) diagnosis of exec_1's failed check, (2) sim94 / check94 updated to the engine93sp3 fake rule, check re-run (smoke
M 300, then M 4096) on GPU 0, (3) diagnosis of the new failure. The production scorer was NOT run: lane E-0094-x2main stopped
before it (rc 2) and lane E-0094-x2score exited on the failed check (rc 3) without taking GPU 2. Steps 3-5 were not started.
GPU-h this call: 0.39 (GPU 0, 16:17-17:00 UTC). prereg.md / prereg.lock untouched.

### 1. Why exec_1's check failed (results/smoke/check/check.json, 7 / 24)
- The failure has the same size for the 2 **W components**, where the scorer and the decode share no cache rule at all
  (|diff| 0.0005-0.0044), as for the 4 K / V components (0.00004-0.0053). The fp16 parallel log-probs differ from the decode
  ones per token by up to 0.13-0.29 nats. So the failure was not a cache-rule mismatch. exec_2 located its cause (§3).
- exec_1's sim94 also followed the old rule (masks only for n > 128, 128-wide Hadamard on the masked vector, pre/post-mask regions),
  which is no longer the engine's rule (§2).

### 2. Rule update (deviations, decisions Q-031 / Q-032; E-0093 Steps 11-12)
New files `code/sim94b.py`, `code/check94b.py`, `code/score94b.py`, `code/lane94d.sh`, `code/diag94b.py`. sim94 / check94 / score94 are
kept unchanged (exec_1 results cite them).
- sim94b follows fake93k3 (rule (a) + DeferMask) exactly:
  - Masks: decided at the row's first K-group quantization, using the same HF forward and pruner code as DeferMask._fwd / _set_masks.
    - Prompt n >= 128: from the prompt.
    - Prompt n < 128: from the first 128 ids of prompt + trace.
    - Every trace is now pruned for prune > 0. exec_1's copying of rows for n <= 128 is removed: 37 of 48 traces were affected.
  - K: sink j < fk = ceil(8 / kg) * kg is m * K. The rest is block-Hadamard over the kept channels: quantize / dequantize at width
    Dk, scatter back, pruned channels 0.
  - V: j < 8 is m * V. The rest is per-token groups over the Dv kept rotated channels, with a partial last group.
  - Decode thresholds are unchanged: K quantized for j < (p // 128) * 128, V for j < p - 128.
- check94b reference: fake93k3.Engine with _fk / _fv restricted to the one (layer, part). Its fp baseline is the same engine with
  nothing selected, which equals the engine93x fp decode bitwise (max 0.0). W components keep the engine93x fp reference.
- Traces: 2 with n > 128 (idx 38: n 340; idx 30: n 277) and 2 with n < 128 (idx 23: n 48; idx 19: n 125, deferred masks).
  The 4 run together at B 4. Components: the exec_1 set, with K L22 now p16 so that a 3-bit block-Hadamard at Dk 112 is covered.
- **Deviation (exec_2):** the criterion is evaluated at m = 4,096 tokens per trace (exec_1: 400). Prefixes 400 / 1,024 / 2,048 are
  reported. The prereg says "4 fixed short traces"; 4,096 tokens is still a quarter of a 16K trace.
- Memory pricing by kvlayout (Q-032) enters step 4. Not reached.

### 3. Result of the registered check (results/smoke/check_b/; table and identity check in results/smoke/smoke.md "exec_2")
- **FAIL: 13 / 24 within 0.001 at m 4,096, max 0.00202.** fp16 sim vs itself is exactly 0 (bitwise, 4 / 4). At m 400 / 1,024 /
  2,048: 4 / 11 / 9 pass.
- **Cause.** Split the registered gap as gap = (lp_fp_sim - lp_fp_dec) - (lp_q_sim - lp_q_dec) (`code/diag94b.py`, `check_b/diag.md`):

| trace (n) | fp16 term: sim − decode, nats/token | quantized term: max \|sim − decode\| over the 6 components | registered gap, range over the 6 |
|---|---|---|---|
| 38 (340) | −0.00148 | 0.00034 | −0.00181 … −0.00123 |
| 30 (277) | −0.00135 | 0.00066 | −0.00202 … −0.00077 |
| 23 (48, deferred) | −0.00085 | 0.00097 | −0.00182 … −0.00029 |
| 19 (125, deferred) | −0.00027 | 0.00059 | −0.00086 … +0.00005 |

  - With quantization, parallel and decode agree within 0.001 in **24 / 24** rows. This holds for K and V, pruned rows and both
    deferred-mask traces included; max 0.00097, so the margin is thin.
  - The failure comes entirely from the **fp16 baseline**. The parallel fp16 log-probs are lower than the decode fp16 ones by
    0.0003-0.0015 nats/token, consistently per trace. The signed gap is negative in 23 / 24 rows, W included.
  - **Reading (mechanism, not tested further):** the calibration traces are the greedy argmax of the decode fp path (calib lp == decode
    fp lp, bitwise). At near-ties that path picked its own top-1. Any other arithmetic (the parallel forward, or a quantized model)
    loses that selection advantage. A decode quantized run pays it inside dNLL_decode; the parallel scorer pays it in both of its
    terms, so it cancels there.
  - Consequence: decode dNLL ≈ parallel dNLL + |fp16 term|. That is a per-trace constant, about the size of the single-component
    dNLLs themselves (decode 0.0002-0.0032, parallel −0.0008-0.0020 in this check).
  - Under the prereg's equal per-trace weights, the constant adds the same amount to every option. Option rankings and
    knapsack choices are then unchanged, as long as the term is the same for every option. The check supports that for these 6
    components only.
- No sign of a cache-rule mismatch:
  - Before the quantized cache is first read (n > 128 traces), the signed gap is 0.00000-0.00001.
  - The quantized term does not grow on the K / V rows compared with the W rows.
  - The deferred-mask traces (n 48, 125) behave like the n > 128 ones.

### 4. Why the prereg cannot run as written, and the smallest changes (PI decision)
The prereg's Sanity line needs both "abs(dNLL_parallel − decode dNLL) <= 0.001" and "the fp16 path gives exactly 0". Any scorer
that does not reproduce the decode arithmetic bit for bit fails the first, because of the fp16 selection term. This includes the W
components, which have no cache rule. A scorer whose fp16 baseline is the decode log-probs (the recorded calibration lp) passes
the first but fails the second. Two options:
- (A) **Recommended.** Keep the scorer as built (score94b, sim fp16 baseline; the fp16 path gives 0). Replace the criterion's
  decode baseline with the quantized-path test |mean_t(lp_q_sim − lp_q_dec)| <= 0.001 at m = 4,096. This already passes 24 / 24
  (max 0.00097). Optionally re-run it on 4 more traces, because the margin is thin.
- (B) Use the recorded decode fp16 lp (`traces.jsonl` 'lp') as the scorer's fp16 baseline: dNLL = mean(lp_calib − lp_q_sim). The
  registered abs-diff criterion then holds at m 4,096 (= the quantized term above, 24 / 24). The "fp16 path = 0" line fails: it
  gives the per-trace fp16 term instead, and that term enters every option's score as the same constant.
Either way, the production scorer is ready: `code/score94b.py`, smoke on 2 traces × layer 35, 202 rows in 4 s,
`results/smoke/score_b/`. With a PI decision the next call launches it with `bash code/lane94d.sh <run_id> score <gpu>` (claim
files over 36 layers) on GPUs 0 / 2. For that run, the main-lane check needs to be skipped or re-pointed; today lane94d keys on
`check_b/check.json` PASS.
- **Scorer cost estimate.** From the exec_1 timing on the same sim: ≈ 0.2 s per (option, trace) on average.
  - K / V: 36 × 2 × 40 options × 48 traces = 138,240.
  - W: 36 × 21 × 48 = 36,288.
  - Total ≈ 10 GPU-h, about 5 h wall on 2 GPUs. exec_1's estimate of 89K forwards assumed copied prune rows, which no longer apply.

### 5. Steps 3-5: not started (facts for the next call)
- **Step 3.** E-0093 lane s12lane3 was still running at 17:05 UTC:
  - knap5.155 acceptance: **PASS** (`E-0093/results/s12/check_knap5.155.md`; storage exact, B1 = B8 = B24 = B128 bitwise, 19,596 B/token = kvlayout).
  - grid5.155: still running. No FAIL so far.
  - The tier non-weight terms on engine93sp3 have not been measured.
- **Step 4, arms 2 / 3 (old objective).** The project knapsack is search_tf5 `search_mckp.py`: DP-MCKP over per-module marginal
  JSD on gov_report, with `--marginals_from` to reuse stored marginals.
  - The stored finals `save/awq_table/2611101700_..._finals/` hold only `archs.csv`; no marginals are on /SSD.
  - So arms 2 / 3 on this space need either the original marginals file, or a re-measurement of the marginals on engine93sp3's rule
    (W 252 modules × 2 options + K / V 72 modules × 39 options ≈ 3.3K JSD evaluations). The (8, 128) KV option was never in the
    old space either.
  - This is the blocker for the T1 picks of arms 2 / 3 (E-0091). `results/picks/` was not written.
- **Step 5 (budget gate):** not reached. The gate used 566 tok/s (engine93s). engine93sp2 measured 250-290 tok/s at B 24, 16K
  (E-0093 Step 11). engine93sp3's own bench is in s12lane3. The branch total must be recomputed from it.

### Jobs (this call)
- E-0094-x2main: GPU 0, pid 642630; check smoke, check, score smoke; rc 2 (check failed), 16:17-17:00 UTC.
- E-0094-x2score: waited for GPU 2; rc 3 (check failed). Never used the GPU.

## exec_1 (2026-12-10 14:20-15:00 UTC): steps 1-2 coded and launched, no GPU yet
The prompt's rules name E-0086. I followed its "This call" section (E-0094). prereg.md / prereg.lock are untouched.

### State at the end of this call
- **No GPU was empty** during this call (all 8 had a compute process, 10-90 GB used). Every GPU step is in a detached lane
  that waits for an empty GPU: no compute process and < 1 GiB used at two checks 300 s apart, plus a per-GPU mkdir lock in
  `results/logs/gpu<g>.lock`. GPU-h used so far: 0.
- **E-0093 step 10** (engine93sp acceptance, lane E-0093-s10lane, GPU 6) was still running at 14:21 UTC. Its log had reached
  the first reference prompt of knap5.155. experiments/E-0093/report.md has no "Step 10" section yet, so step 3 (tiers)
  has not started.

### Milestones
- [x] Step 2 scorer written (`code/sim94.py`) and CPU-tested against a stepwise application of the cache rule: PASS, max
  per-token gap 9.5e-7 (fp32) in 17 / 18 cases and 7.2e-5 in one. Details in `results/smoke/smoke.md` §0.
- [~] Step 1 calibration (`code/calib94.py`): lane E-0094-s12main runs a 2-item smoke, then the 48 items on engine93x mode
  'fp', greedy, cap 16,384, B = free memory / per-row cache (about 28 on an empty 96 GB GPU) → `results/calib/traces.jsonl`
  (prompt ids, tokens, per-token fp32 log-prob of the chosen token, margins, entropies, cap / closed-think) and `summary.json`.
- [~] Step 2 sanity (`code/check94.py`): the registered exactness check (4 traces x 6 components, decode reference, fp16 =
  exactly 0), then timing → `results/smoke/check/check.json`. Then a scorer smoke on 2 traces, layer 35 →
  `results/smoke/score/`.
- [~] Step 2 production scorer (`code/score94.py`). It starts automatically only if the check passes: lane s12main continues
  with it, and lane E-0094-s2score1 waits for the PASS and then takes a second empty GPU. The two lanes share the 36 layers
  through claim files (`results/scores/L<l>.claim`, `.done`) and write `results/scores/L<l>.jsonl`, one row per option and
  trace: dNLL_long, dNLL_short (first 1,024 targets), dNLL per position bin 0-1K / 1K-4K / 4K-8K / 8K+, pruned channels, seconds.
- [ ] Step 3 tiers (waits for E-0093 step 10 PASS). [ ] Step 4 picks. [ ] Step 5 budget gate and MATH-500.
- [ ] T1 picks of arms 2 / 3 → `results/picks/T1_{knap,grid}.json` (needs steps 3-4).

### Scorer design (what sim94 computes; full text in its docstring)
- One parallel forward per (option, trace). The quantized layer's attention uses keys and values from two sources
  (quantized, raw) with a per-query selection mask, reproducing the decode cache:
  - prompt queries see raw K / V;
  - a decode query at position p sees K quantized for positions j < (p // 128) * 128 and V quantized for j < p - 128;
  - sink, ThinK keep masks (from the prompt only, only when the prompt has n > 128 tokens), the post-mask on the
    prefill-quantized K region and the rotated fake_quant follow engine93sp's fake-rule docstring.
  - Targets are g_0..g_{m-1}; g_0 comes from the raw prefill logit, as in the engines.
- Layer-major evaluation: layers < l are unchanged for an option of layer l, so each trace's fp16 input to layer l is
  kept. Each option runs layers l..35 (results identical to a full forward).
- Option space: W 36 x 7 linears x {2, 3, 4} = 756. K and V: 36 x 8 (bits, group) [(2,32), (2,64), (2,128), (3,32), (3,64),
  (3,128), (4,128), (8,128)] x 5 prune {0, 16, 32, 48, 64} = 1,440 each. Total 3,636 options x 48 traces.
- **Fact that limits the pruning options:** under the fake ThinK rule a mask exists only if the prompt has more than 128
  tokens. Only 11 of the 48 calibration prompts do (prompt lengths 47-340, median 74), and MATH-500's mean prompt is 94
  tokens. On the other 37 traces a prune option is bit-identical to prune 0. Its row is copied (`copied: true`), not
  recomputed, so the pruning scores rest on 11 traces.
- Cost estimate before timing: ≈ 89K (option, trace) forwards, each about half a forward on average. The timing in
  check.json replaces this estimate at the budget gate.

### Problems / open points for the PI
1. Step 4 "old knapsack / grid code from experiments/E-0089/code": E-0089's code does not run a knapsack or a grid. picks89.py
   loads the stored knapsack finals (`save/awq_table/2611101700_..._finals/archs.csv`, idx 7) and the stored grid row 344
   (E-0023). The prereg's arms 2 / 3 need the old objective re-run on this space at the new tiers. That means the
   E-0022 / E-0062 knapsack code and its per-component cost inputs, and the E-0023 grid (search_tf5 tests/, e.g.
   dp_stage1.py, dbs_search.py). I have not read them yet. This is the next call's first task after the tiers.
2. The revision's K / V widths {2, 3, 4, 8} add (8, 128) to the E-0089 frame (`tests/rloop/e0013_frame.KV_BITS_GS` has no
   8). The scorer scores it. Whether the old knapsack / grid can choose it depends on their code (point 1).
3. The production decode engine for the check is engine93x (fp / fake), not engine93sp. engine93sp's packed widths (2 / 3 /
   4 / 8) cannot hold FP16 layers, so a one-component config cannot run on it. engine93sp reproduces the same fake rule
   (E-0093 step 10 acceptance).

## Calls
- 2026-12-11 exec_11: added T24c (CPU): code/final94y.py; results/final/*, results/{examples.md,per_unit.jsonl,outputs.jsonl}, verdict.json, report.md.
- 2026-12-10 exec_8: finalized branch (iii) (CPU): wrote code/final94x.py; results/final/{tables.md,tiers.json}, results/{examples.md,per_unit.jsonl,outputs.jsonl}, verdict.json; edited report.md.
- 2026-12-10 exec_6: wrote run94.py, smoked (B1 = B8, scorer known answers), launched 5 lanes (11 arms, n 300). Files: code/{run94.py,smoke94.sh,lane94m.sh,launch94m.sh}, results/smoke/smoke.md, results/smoke/run94/, results/math/, jobs.jsonl, report.md.
- 2026-12-10 · exec_5 (E-0094): picks + gate; see the exec_5 section (files listed there). No MATH-500 launch.
- 2026-12-10 · exec_p1 (E-0094): see the p1 sections below.
- 2026-12-10 · exec_1 (E-0094): wrote `code/{sim94,calib94,check94,score94,cputest94}.py` and `code/lane94c.sh`; ran
  cputest94 on CPU (PASS); launched lanes E-0094-s12main (main) and E-0094-s2score1 (score); files:
  `results/smoke/{smoke.md,cputest94.log}`, `results/logs/E-0094-s12main.log`, `results/logs/E-0094-s2score1.log`,
  `jobs.jsonl`, `report.md`. Nothing outside experiments/E-0094 changed. GPU-h: 0.
  Code hash d904629a68a9f1a1a63a90171d3415b0bc75f60279ec5496c3b637152cb6565e.
- 2026-12-10 · exec_2 (E-0094): diagnosed the failed check; wrote `code/{sim94b,check94b,score94b,diag94b}.py`, `code/lane94d.sh`;
  ran lanes E-0094-x2main (GPU 0) / E-0094-x2score (GPU 2, unused); files: `results/smoke/{check_b_smoke,check_b,score_b}/`,
  `results/smoke/smoke.md` (exec_2 section), `results/logs/E-0094-x2{main,score}.log`, `jobs.jsonl`, `report.md`. Nothing outside
  experiments/E-0094 changed. GPU-h 0.39. Code hash 0641bda6cfd8ef89f0bcf8764f391caaf3d6824ecb20cf144697d74ed5e9f2e2.
- 2026-12-10 · exec_3 (E-0094): ran the Q-034 check (FAIL 47 / 48); built and checked the arm 2 / 3 re-pricing (j94); ran its marginals
  for 16 min and then stopped them; wrote the tier probe, the picks code and the gate.
  - New files: `code/{check94c,j94,tier94,picks94,gate94}.py`, `code/{lane94e,lane94j,lane94t}.sh`.
  - Outputs: `results/smoke/{check_c_smoke,check_c,j_check}/`, `results/jmarg/` (L00-L01 + partial L02, ref.json), `results/gate/`,
    `results/logs/E-0094-x3{main,score,jcheck,jcheck2,jmarg,tier}.log`, `results/smoke/smoke.md` (exec_3 section), `jobs.jsonl`,
    `report.md`.
  - Nothing outside experiments/E-0094 changed. GPU-h 0.69. Code hash 46a95cdcda2b3cb3bc531551d3536d36db4919b72ee45324e1434d45927ad76d.

- 2026-12-10 · exec_4 (E-0094): ran the Q-035 ranking guard (PASS 4 / 4); launched the scorer (x4score2 on GPU 2, plus a waiting worker
  x4score6) and tier94 + j94 marginals (x4tiermarg on GPU 6); tier94 done. x4score0 exited rc 4 because GPU 0 was taken.
  - New files: `code/{guard94.py,lane94f.sh,lane94g.sh}`.
  - Outputs: `results/smoke/guard/`, `results/tiers/tier94.json`, `results/scores/` (in progress), `results/jmarg/` (in progress),
    `results/logs/E-0094-x4{score0,score2,score6,tiermarg}.log`, `results/smoke/smoke.md` (exec_4 section), `jobs.jsonl`, `report.md`.
  - Nothing outside experiments/E-0094 changed. Code hash 18bb9f103ed0aaa84a318c018067c896e70b951d2f4084ba8a99049f6fd5cb89.

## Breakdown and outputs
None yet. The calibration traces and check rows land in results/calib and results/smoke/check.

## Deviations from the prereg
- Exactness-check reference = engine93x decode (fp / fake restricted to one component), not engine93sp (problem 3).
- ThinK options on traces with prompt ≤ 128 tokens are copied from prune 0 (bit-identical by the rule), not recomputed.
  (exec_2: void. Under Q-032's deferred masks every trace is pruned; score94b recomputes every option.)
- exec_2: scorer and check follow the engine93sp3 fake rule (fake93k3: rule (a), deferred masks), per decisions Q-031 / Q-032.
- exec_2: exactness check evaluated at m = 4,096 tokens per trace (exec_1: 400). 2 of its 4 traces have prompts < 128 tokens,
  and K L22 is p16 instead of p0.
- exec_2: registered check infeasible as written (exec_2 §4); options A / B await the PI.
- exec_3 (Q-034 option A): the exactness check compares the scorer's quantized log-probs with the production decode's quantized
  log-probs (|mean| <= 0.001 at m 4,096, 8 traces × 6 components). dNLL keeps the scorer's fp16 baseline. Result: 47 / 48 (exec_3 §1).
- exec_3: arms 2 / 3 re-priced under the sp3 rule with phase_j's J (j94; three deviations listed in exec_3 §3). The grid is rebuilt
  as search_mckp's split product front, not the missing 520-row file. Tiers are re-derived from an engine93sp3 non-weight probe
  (not run yet).
- exec_3: the budget gate includes the arms 2 / 3 re-pricing term, which is not in the registered formula. It is shown with and without.
- exec_4 (Q-035): the Q-034 check's 47 / 48 is accepted as a deviation. The added ranking guard passes on 4 / 4 tested pairs, all on 1 trace (exec_4 §2).
- exec_4: tier94 measures 32-row buffers at B 1 and B 24 (MF padding), so overhead(B) depends on the config (exec_4 §4). Its use in the picks is open.

## Cleanup
exec_4:
- Deleted: the launcher scripts in the session scratchpad (outside the project, < 4 KB).
- Kept: guard/ (cited), tiers/ (cited), scores/ and jmarg/ (running lanes write there), and all logs.
- Left running on purpose: x4score2, x4tiermarg and x4score6 (pids in jobs.jsonl). Each one writes its own end line and releases its lock.
exec_3:
- Deleted: the scratchpad self-test output of picks94 (/tmp/claude-0/s/206412102338/scratchpad/p94, < 1 MB).
- Kept, all cited: check_c_smoke (100 KB), check_c (708 KB incl. check_tokens.npz), j_check, jmarg (120 KB; L02.jsonl is partial and
  is rewritten on relaunch), gate, logs.
- All 6 lanes ended with their end lines in jobs.jsonl. No GPU lock dirs are left, and no background process is left.
exec_2: nothing deleted. All exec_2 outputs are cited: check_b_smoke, check_b (incl. check_tokens.npz, 0.4 MB), score_b, logs.
Both lanes ended and their GPU locks were released. No background process is left. The scratch draft of this section is in the
session scratchpad, outside the project.
exec_1: Nothing deleted. No temporary files were created outside results/. Left on purpose: the two waiting lanes (pids in
jobs.jsonl) and their logs; results/smoke/cputest94.log (cited in smoke.md).

---
# p1 (pre-lock probe, exec_p1) — kept as written
## Milestones
- [x] CPU items 1-3 (`code/cpu94.py`, `results/probes/p1_cpu.{json,md}`, `results/calib_candidates.json`)
- [x] GPU items 4-6: job `E-0094-p1gpu` (stage C's W-switch timing failed: ev.awq_tm.master had been freed; the rest ran) →
  `results/probes/p1_gpu.md`; numbers copied into the prereg's "p1 numbers".

## CPU findings (formula)
- P = 832 (max MATH-500 prompt 814, mean 94.2); reservation 17,216 tokens. 48 calibration candidates (MATH train, levels 3-5, pool 5,586, seed 94094): 0 text overlap with MATH-500; levels 14 / 11 / 23.
- Bytes per layer at 17,216 tokens: W2 / W3 / W4 = 54.3 / 78.4 / 102.5 MB; K or V per sequence at 2 / 3 / 4 / 8 bits = 5.20 / 7.38 / 9.57 / 18.32 MB. Constant 2.33 GiB.
- The weights resident in the engine are a dense bf16 fake-quant copy; peak - weights - formula KV is therefore reported as overhead(B) and the deployed peak = formula + overhead(B) (final94.py).

## PI: audit_1 disposition and branch (iii) verdict (2026-12-11 09:00 KST)
- audit_1 (Codex, blind; audit_1.md, full text audit_1_full.md): verdict hold, pass false.
- Blocking D (memory feasibility under the registered measured non-weight peak): not blocking for the verdict, accepted as
  a scope limit. The measured non-weight peaks come from the padded batch-invariant engine (MF 32 rows reserved at
  17,216 tokens even at B 1, dequantized BF16 W), so they are not a deployment number; Q-036 / Q-038 replaced them with the
  fitted function (weights + c + B x L x layout bytes) and the prereg revision already limits REPLACE / A2 to the modeled
  budget. Every E-0094 claim says "modeled budget"; a deployment-peak claim at B 1 stays open (needs an unpadded B 1 engine).
- Nonblocking V (scorer exactness 13/24 at the registered 0.001 bound, 47/48 under Q-034; 29/120 component-pair orders
  reversed across 8 traces): accepted. The T1 gain is attributed to the implemented (simulated, teacher-forced) dNLL_long
  scorer and the picks it produced, not to a decode-exact component cost.
- Branch (iii) verdict: C-0161 HELD. T1: knap_long 77.0 vs knap 72.0 (+5.0, simultaneous [-0.7, +11.0]; gain mostly
  termination, cap->correct 23 vs correct->cap 10; largest at level 4, 77 vs 67). T24a: -0.7 [-4.0, +2.7]; every arm 88.3-90.3
  vs fp16 90.3, so T24a does not discriminate allocations. Machine rows print kill at the point estimate; the prereg's
  interval rules govern. B (T1): full-trace recipe better than 1K prefix (+5.0, lb +0.3). T1 uniform = W2 everywhere: 0 %, all capped.
- Open: T24c (Q-040, lane x8c4) is added by rule A as a third decision tier when it ends; E-0094 closes after it.

## exec_9 (2026-12-11, arm 6 at T24c): INFEASIBLE
Nothing outside experiments/E-0094 changed; prereg.md / prereg.lock untouched.
- T24c = 14.1005 GiB, cap 1.01x = 14.2415 GiB. Charge per Q-039: W4 uniform + CONST + c = 6.930 GiB, plus 24 rows x KV bytes (schedule max(KV4(p+s), KV2(p+L))), plus measured extra.
- Measured at s = 0 (KV2 right after prefill, the cheapest schedule), B 24, p 832, L 16,384, engine93pg (`results/probes/prog_mem_T24c_s0.json`, `prog_s_T24c.json`; run E-0094-x9mem, GPU 2): non-weight peak 10.406 GB, 24 x KV formula 8.568 GB (8.0 GiB), extra 0.548 GiB, deployed **15.457 GiB (+9.62 % over T24c)**, slack **-1.215 GiB**. Does not fit; every s > 0 costs more (s = 11,776 at T24a: 18.61).
- Cause: arm 6's weights are W4 uniform (6.93 GiB), while the T24c tier (below W4+KV2 deployed) is met by the other arms through W2/W3 weights; W4 + KV2 over 16,384 tokens x 24 rows alone is 15.46 GiB.
- Per the prereg rule: cell "infeasible". `results/picks/T24c_prog.json` has status infeasible. No smoke, no run. (Only W4 uniform was considered, as at T24a; a lower-bit-weight arm 6 is a different arm and was not built.)
- Effect on Q-040: the unmeasured rival is now measured as infeasible at T24c; whether this unblocks REPLACE at T24c is the PI's call.
- Calls: exec_9 edited `code/lane94p.sh` (MEMOUT env for the mem output file), added `results/picks/T24c_prog.json`, `results/probes/prog_mem_T24c_s0.json`, `results/probes/prog_s_T24c.json`, `results/logs/E-0094-x9mem.log`, `results/smoke/prog_mem/` (engine output dir, not cited); edited `jobs.jsonl`, `report.md`.
- Cleanup: GPU 2 lock removed by the lane; no processes left. Left: probe json and log (cited).

## exec_10 (2026-12-11, deployment-peak check for audit_1 blocking D; GPU 2)
Nothing outside experiments/E-0094 changed; prereg.md / prereg.lock untouched. (The brief's template text says E-0086; this is E-0094.) Lanes E-0094-x10A / x10B (both on GPU 2 at the same time; allocator statistics are per process) ended rc 0, 16 picks measured.

### Method
- Engine: the padded engines allocate every KV buffer for ceil(B / 32) x 32 rows and alloc through 128-wide transient buffers; engine93sw also clones 32 rows of Vq / Vs / Vm before graph capture. Code change = **a copy**, `code/engine94dep.py` (`Dep` = engine93sw, `DepPG` = engine93pg; the parent files are untouched): all KV buffers (Kq Ks Km Vq Vs Vm and the raw Ksk Krg Vsk Vrg) have B rows; alloc builds only the final buffers; the decode body reads / writes the B real rows and launches the attention kernel for B rows, the dense ops and packed-W GEMMs still run on 32 padded rows (same shapes); the warm-up backup keeps only the slots the body writes (B x 8 x width bytes per layer). Requires B <= 32.
- Measure (`code/dep94.py`, `lane94depall.sh`): packed W (`k93w4.attach`, keep_fake False), alloc at Tmax 17,216 (rounded by the engine to a multiple of 512 = 17,408; arm 6 on engine93pg: 17,280), prefill P = 832 on row 0 copied to the B rows, 8 decode steps at lens RES - 24 - r (arm 6: first the s = 11,776 switch steps, then lens p + L - 20, as the exec_7 / exec_9 probe), synthetic tokens. Peak = `max_memory_allocated` after `reset_peak_memory_stats` taken before eng.alloc (weights resident); reserved = `max_memory_reserved`. Absolute values (weights included). The CUDA context (not in either number) is not counted. Env has `expandable_segments:True` (inherited from E-0089 env.sh). The padded engine (sw / pg) was measured in the same process for reference (last two columns of the second table).
- Tier = deployed / (1 + over_tier_pct); cap = tier x 1.01. Modeled = `deployed_gib` of the pick (Q-038 function); arm 6 = the exec_7 s = 11,776 figure 18.6122 (it includes the measured 0.6445 GiB extra).

### Token identity, padded engine vs the copy (`results/dep/ident*.json`, logs x10id*)
- Final code: T24a_knap (ThinK masks, mixed bits), MATH-500 items 0-3 (prompt lengths 71 / 134 / 70 / 37), cap 400, sampler seeds 89000: B 2 items (0,1), (2,3) and B 1 item 1: 5 of 5 cases tokens, margins and log-probs bitwise identical (`ident5.json`). Arm 6 (T24a_prog, s = 128 so the switch happens inside the run), engine93pg vs `DepPG`, B 2 items (0,1) and B 1 item 1, cap 400: 3 of 3 identical (`ident_pg.json`).
- Found on the way: a first version without any warm-up backup differed for item 1 (prompt 134 >= R, so ThinK masks are applied) at the first decode step (margin differs at index 1, token at index 109) for B 1 and B 2, and was identical for the prompts with n < R (`ident_T24a_knap.json`, `ident2_T24a_knap.json`). With graphs off (`ident3g0.json`) it was identical, with graphs on (`ident3g1.json`) not; with a full backup (`ident4.json`) and with the slot backup (`ident5.json`, final code) identical. So engine93sw's body is not idempotent for such rows; engine93pg does not back up (no pruning: identical, as above). The peak runs use the slot backup.

### 1. Table: pick, B, modeled, measured peak, fit (GiB)
| pick | B | engine | modeled GiB | peak alloc GiB | peak reserved GiB | tier x 1.01 | slack (alloc) | slack (reserved) | fits alloc / reserved | modeled fits |
|---|---|---|---|---|---|---|---|---|---|---|
| T1_uniform | 1 | dep | 6.234 | 5.609 | 5.889 | 6.235 | +0.626 | +0.346 | yes / yes | yes |
| T1_knap | 1 | dep | 6.219 | 5.586 | 6.500 | 6.235 | +0.649 | -0.265 | yes / NO | yes |
| T1_grid | 1 | dep | 6.219 | 5.587 | 6.582 | 6.235 | +0.648 | -0.347 | yes / NO | yes |
| T1_knap_long | 1 | dep | 6.220 | 5.588 | 6.441 | 6.235 | +0.646 | -0.207 | yes / NO | yes |
| T1_knap_short | 1 | dep | 6.219 | 5.586 | 6.455 | 6.235 | +0.648 | -0.220 | yes / NO | yes |
| T24a_uniform | 24 | dep | 18.622 | 18.954 | 19.320 | 18.640 | -0.314 | -0.680 | NO / NO | yes |
| T24a_knap | 24 | dep | 18.614 | 18.947 | 19.203 | 18.640 | -0.307 | -0.563 | NO / NO | yes |
| T24a_grid | 24 | dep | 18.271 | 18.600 | 18.852 | 18.640 | +0.040 | -0.211 | yes / NO | yes |
| T24a_knap_long | 24 | dep | 18.622 | 18.960 | 19.189 | 18.640 | -0.320 | -0.549 | NO / NO | yes |
| T24a_knap_short | 24 | dep | 18.622 | 18.959 | 19.172 | 18.640 | -0.319 | -0.532 | NO / NO | yes |
| T24a_prog | 24 | deppg | 18.612 | 18.300 | 19.396 | 18.640 | +0.340 | -0.756 | yes / NO | yes |
| T24c_uniform | 24 | dep | 14.234 | 14.534 | 14.701 | 14.242 | -0.292 | -0.460 | NO / NO | yes |
| T24c_knap | 24 | dep | 14.226 | 14.506 | 14.766 | 14.242 | -0.264 | -0.524 | NO / NO | yes |
| T24c_grid | 24 | dep | 14.234 | 14.515 | 14.766 | 14.242 | -0.273 | -0.524 | NO / NO | yes |
| T24c_knap_long | 24 | dep | 14.226 | 14.511 | 14.752 | 14.242 | -0.270 | -0.510 | NO / NO | yes |
| T24c_knap_short | 24 | dep | 14.222 | 14.506 | 14.791 | 14.242 | -0.264 | -0.549 | NO / NO | yes |


### 2. Gap measured peak (alloc) - modeled, split into weights / KV / other (GiB; measured KV = allocator bytes added by eng.alloc incl. raw sink / ring; other = peak - weights - KV; modeled other = c = 1.165)

| pick | gap (alloc - modeled) | weights meas / mod / d | KV meas / mod / d | other meas / c / d | KV meas = packed + raw (Tmax) | padded-engine peak alloc / reserved (same process) |
|---|---|---|---|---|---|---|
| T1_uniform | -0.625 | 4.088 / 4.148 / -0.060 | 0.985 / 0.921 / +0.064 | 0.536 / 1.165 / -0.629 | 0.932 + 0.036 (17408) | 74.603 / 74.943 |
| T1_knap | -0.634 | 4.723 / 4.784 / -0.060 | 0.327 / 0.271 / +0.056 | 0.535 / 1.165 / -0.629 | 0.274 + 0.036 (17408) | 28.456 / 28.721 |
| T1_grid | -0.633 | 4.703 / 4.763 / -0.060 | 0.348 / 0.292 / +0.057 | 0.536 / 1.165 / -0.629 | 0.295 + 0.036 (17408) | 29.377 / 29.541 |
| T1_knap_long | -0.631 | 4.703 / 4.763 / -0.060 | 0.349 / 0.292 / +0.057 | 0.536 / 1.165 / -0.629 | 0.295 + 0.036 (17408) | 28.091 / 28.305 |
| T1_knap_short | -0.633 | 4.722 / 4.782 / -0.060 | 0.329 / 0.273 / +0.057 | 0.536 / 1.165 / -0.629 | 0.276 + 0.036 (17408) | 27.180 / 27.344 |
| T24a_uniform | +0.332 | 5.705 / 5.765 / -0.060 | 12.712 / 11.692 / +1.020 | 0.537 / 1.165 / -0.628 | 11.822 + 0.870 (17408) | 41.259 / 41.615 |
| T24a_knap | +0.333 | 5.679 / 5.739 / -0.060 | 12.731 / 11.710 / +1.021 | 0.537 / 1.165 / -0.627 | 11.841 + 0.870 (17408) | 41.025 / 41.361 |
| T24a_grid | +0.329 | 5.679 / 5.739 / -0.060 | 12.384 / 11.367 / +1.017 | 0.537 / 1.165 / -0.627 | 11.494 + 0.870 (17408) | 40.031 / 40.326 |
| T24a_knap_long | +0.338 | 5.433 / 5.493 / -0.060 | 12.989 / 11.964 / +1.025 | 0.538 / 1.165 / -0.627 | 12.098 + 0.870 (17408) | 40.226 / 40.666 |
| T24a_knap_short | +0.337 | 5.493 / 5.553 / -0.060 | 12.928 / 11.904 / +1.024 | 0.538 / 1.165 / -0.627 | 12.037 + 0.870 (17408) | 40.537 / 40.900 |
| T24a_prog | -0.312 | 5.705 / 5.765 / -0.060 | 11.986 / 11.038 / +0.948 | 0.609 / 1.165 / -0.556 | 11.094 + 0.870 (17280) | 18.621 / 19.580 |
| T24c_uniform | +0.300 | 4.088 / 4.148 / -0.060 | 9.910 / 8.921 / +0.988 | 0.536 / 1.165 / -0.628 | 9.021 + 0.870 (17408) | 32.918 / 33.070 |
| T24c_knap | +0.280 | 5.673 / 5.733 / -0.060 | 8.297 / 7.328 / +0.969 | 0.536 / 1.165 / -0.629 | 7.410 + 0.870 (17408) | 31.059 / 31.338 |
| T24c_grid | +0.281 | 5.616 / 5.676 / -0.060 | 8.363 / 7.393 / +0.970 | 0.536 / 1.165 / -0.629 | 7.475 + 0.870 (17408) | 31.123 / 31.357 |
| T24c_knap_long | +0.285 | 5.411 / 5.472 / -0.060 | 8.563 / 7.590 / +0.973 | 0.536 / 1.165 / -0.628 | 7.675 + 0.870 (17408) | 30.089 / 30.389 |
| T24c_knap_short | +0.283 | 5.481 / 5.542 / -0.060 | 8.488 / 7.516 / +0.972 | 0.536 / 1.165 / -0.628 | 7.600 + 0.870 (17408) | 30.192 / 30.426 |

Columns: "d" = measured - modeled; weights measured = packed linears + bf16 embed / lm_head / norms (`k93w4`/`engine93sw.weight_bytes`); modeled weights = modeled - KV - c (- extra for arm 6).

### Facts
- Fit by allocated peak (cap = tier x 1.01): T1 5 of 5 fit (slack +0.63 to +0.65); T24a 2 of 6 fit by allocated peak (grid +0.040; arm 6 +0.340 on engine93pg), the 4 others miss by 0.307-0.320; 7 of 16 fit in all; T24c 0 of 5 fit (miss by 0.264-0.292). By reserved peak: 1 of 16 fits (T1_uniform); the other 15 exceed by 0.21-0.76. Modeled values fit all 16 by construction (tier x 1.01).
- The modeled-minus-measured gap is mostly KV: at B 24 measured KV is 0.95-1.03 GiB above B x 17,216 x kvlayout bytes: raw sink / ring buffers 0.870 GiB (24 x 38.9 MB, B-proportional; not in the per-token layout bytes, and c is a constant) plus the Tmax rounding 17,216 -> 17,408 (+1.1 % of the packed KV, about 0.1 GiB; the sum is within 0.02 GiB of the measured difference). Weights measured are 0.060 GiB below modeled for every pick (arm 6: the modeled figure's 0.6445 GiB extra is taken out first). Other measured 0.54 GiB vs c = 1.165 (c was fitted on the padded engine). At B 1 the raw buffers are 0.036 GiB and the measured peak is 0.63 GiB below modeled.
- Padded-engine peaks measured in the same process with the same procedure (last column of table 2): 27.2-29.4 GiB (T1, B 1; T1_uniform 74.6), 40.0-41.3 (T24a sw picks), 30.1-32.9 (T24c), 18.62 / 19.58 reserved for arm 6 on engine93pg (exec_7 recorded 18.59). I did not split the difference to the copy's peak by cause beyond the changes listed in Method.
- Arm 6 at T24a: peak alloc 18.300, reserved 19.396, cap 18.640; modeled slack was +0.028. T24c arm 6: not measured here (status infeasible, exec_9).
- No claim about the CUDA context (~0.5 GiB typical, not counted), other batch sizes, or other prompts' lengths (synthetic tokens; the real runs reach lengths up to 17,216 only when generation hits the cap).

### Calls
- 2026-12-11 exec_10: wrote `code/engine94dep.py`, `code/dep94.py`, `code/lane94dep.sh`, `code/lane94depall.sh`, `code/table94dep.py`; ran identity checks (`results/dep/ident*.json`, logs `results/logs/E-0094-x10id*.log`) and the 16 peak runs (`results/dep/peak_*.json`, logs `E-0094-x10A.log`, `x10B.log`); table `results/dep/table.md` / `table.json`; edited `jobs.jsonl`, `report.md`. Peak files hold the raw numbers.

### Cleanup
Removed the GPU 2 lock folder `results/logs/gpu2.lock` (created here); no processes left on GPU 2. Left on purpose: `results/dep/` (120 KB, cited), logs, the diagnostic ident files (cited above, run on earlier code versions as stated).

## PI: exec_10 reading (2026-12-11 09:55 KST)
- Deployment peaks (engine94dep, KV sized to B, tokens identical to the padded engine): T1 5/5 picks fit (slack +0.63 GiB);
  T24a 2/6 (grid +0.04, arm 6 +0.34; knap / knap_long / knap_short / uniform over by 0.31-0.32 GiB = ~1.7 %); T24c 0/5
  (over by 0.26-0.29 GiB). Cause: the Q-038 function omits the raw sink / ring buffers, which grow with B (~0.87 GiB at
  B 24). Consequence for the comparison: arms 1, 2, 4, 5 are over by nearly the same amount (within 0.02 GiB), so their
  contrasts stay matched; grid has ~0.28 GiB and arm 6 ~0.66 GiB less real memory than them at T24a, so their contrasts
  against arm 4 favor arm 4 by that margin. Every E-0094 claim stays "modeled budget"; at B 24 the real overshoot is
  <= 1.8 % (D-056 tolerance +1 %), at B 1 none.

## Status
done (2026-12-11): HOLD, audit_2 pass; C-0161 held.
