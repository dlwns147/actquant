status: done

# Report E-0091 (revision 6: engines only; the r5 sections below are history, their runs were discarded)

## Rev 6 headline (exec_3, 2026-12-10)
- **Ported:** `code/run91d.py` = run5d.py on engine93 (E-0093; `G.Engine(model, mode='fp' | 'packed')`: packed KIVI 2 / 4 + Hadamard K and V, batch-invariant, own-length rows; W4 = project AWQ table via `G.build_ev` / `arch_of`, unchanged). Same cells, items, seed-91092 order, caps, scorers (score5 / finalize5 unchanged). Env: `code/env_dense6.sh` (E-0093 env.sh). Rows go to `/SSD/actquant_rloop/E-0091/raw6`. K / V buffers are zeroed by engine93 itself.
- **Smoke passed** (results/smoke/smoke.md): 3 arms x 4 items (2 per cell), 12 rows, 0 non-finite values, scorer chain through finalize5 -> per_unit / outputs / metrics / tables; sanity 1910 / 1910; known-answer gap expected +0.600 actual +0.600. `score.py --results results/smoke`: lock_ok, only problem "no predictions block" (measurement prereg, same as r5). The r5 smoke files are in results/smoke/r5_discarded and results/smoke/r5.
- **What runs where:** one detached lane `E-0091-r6-g4` (GPU 4; jobs.jsonl) = `code/lane6.sh 1`: timing items (8 per cell, rerun on engine93) of fp16, w4kv2, w4kv4 in turn -> `code/plan6.py` fixes n from timing only (`results/plan6.json / plan6.md`; the whole-revision budget 15 GPU-h; knap / grid and hybrid arms are budgeted in it from labelled assumptions: knap / grid = slower of w4kv4 / w4kv2 per cell, hybrid = the discarded r5 hybrid90 timing as a reservation only) -> rest units of the 3 uniform arms (batch up to 32, memory-checked, 88 GiB cap). It never finalizes (the other arms are missing).
- **GPU 2 was lost:** it was empty at the start (smoke ran on it) but another process took it (15.9 GB, not mine) before launch. I did not co-locate. A second lane can join any time with `bash code/launch.sh <gpu>` (shares the queues via claim files; joins the rest phase; no new timing).
- **Timing so far (engine93, B = 8, GPU 4 alone):** fp16 cell A 8 items 170 s (r5 engine85: 218 s); cell B at ~190 tok/s (see plan6.md when written).


## Dense uniform rows (exec_6, 2026-12-10; full tables and examples: results/dense_rows/dense_rows.md, code/dense_rows.py)
**Why r7-g4 exited 1.** Not the fp16 unit: lane7.sh ORs the exit codes of its units. Its first unit, dense:w4kv4 (14:17-14:33), died
with `torch.OutOfMemoryError` (88 GiB cap) in cell B; the lane then ran dense:fp16 to rc 0 (14:33-15:13), so the lane returned 1.
That w4kv4 (and w4kv2 on g5) cell-B remainder is what lane8 / E-0091-r8-g5 resumed (rc 0, both units done, 15:19).
**Completeness check (raw6/dense/{fp16,w4kv4,w4kv2}.jsonl against plan6 n_rest A 16 / B 72 plus the 8 timing items per cell):**
104 of 104 planned ids in each arm (A 24, B 80), 0 missing, 0 duplicates, 0 extra, no partial rows. Nothing was re-run (0 GPU-h this call).
Engines per row: timing rows e93; rest rows e93s (w4kv4, w4kv2) and e93 (fp16), as registered in exec_4.
**Scope.** Only fp16, W4+KV4, W4+KV2 exist. knap5.155 and grid5.155 (dense) and all hybrid arms are **pending** (not run).
Caveats: cell A main has n = 16 (12 websites), so its intervals are wide; gaps and orderings use the main split only, the pilot (8 timing
items) is shown separately; peak memory is torch max_memory_allocated of the whole process for that unit (timing.jsonl), which is set
by the engine's pre-allocated buffers (B chosen by fit_B), not by the minimum the arm needs; w4kv4 rest ran at B = 32 on resume.

### Dense uniform rows (Qwen3-8B, engine93 fp16 / engine93s packed, greedy, non-thinking)

| benchmark | arm | split | n | accuracy (official score) | cap / unfinished rate | mean gen tokens | median | peak mem GiB (max_memory_allocated, timing.jsonl) |
|---|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | all | 24 | 0.444 | 0.125 | 1876 | 1918 | timing:50.7 / rest:69.3 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | main | 16 | 0.417 | 0.125 | 1917 | 1935 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | pilot | 8 | 0.500 | 0.125 | 1796 | 1680 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | all | 24 | 0.397 | 0.250 | 2126 | 1952 | timing:29.1 / rest:65.7 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | main | 16 | 0.401 | 0.125 | 2046 | 1952 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | pilot | 8 | 0.387 | 0.500 | 2287 | 2487 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | all | 24 | 0.159 | 0.667 | 2494 | 3072 | timing:25.4 / rest:43.3 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | main | 16 | 0.167 | 0.688 | 2555 | 3072 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | pilot | 8 | 0.142 | 0.625 | 2373 | 3072 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | all | 80 | 0.450 | 0.450 | 7514 | 8966 | timing:34.3 / rest:64.8 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | main | 72 | 0.472 | 0.444 | 7519 | 8966 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | pilot | 8 | 0.250 | 0.500 | 7464 | 7709 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | all | 80 | 0.350 | 0.600 | 7880 | 9216 | timing:21.8 / rest:67.9 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | main | 72 | 0.333 | 0.625 | 7870 | 9216 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | pilot | 8 | 0.500 | 0.375 | 7965 | 8352 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | all | 80 | 0.050 | 0.800 | 8199 | 9216 | timing:19.6 / rest:75.5 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | main | 72 | 0.056 | 0.792 | 8186 | 9216 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | pilot | 8 | 0.000 | 0.875 | 8319 | 9216 |  |

Pending (not run; wait for engines / picks): dense knap5.155, grid5.155; all hybrid arms.

### Failure split by task (cell) and output-length bin (all items, pilot + main)

### html_to_tsv 2k (input 16-24K, gold ~2K)

| arm | length bin (gen tokens) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 0-1024 | 3 | 0.700 | 0 | {'perfect': 1, 'wrong_rows': 1, 'extra_rows': 1} |
| fp16 | 1024-2048 | 14 | 0.456 | 0 | {'wrong_rows': 13, 'perfect': 1} |
| fp16 | 2048-4096 | 7 | 0.312 | 3 | {'wrong_rows': 4, 'capped': 1, 'capped_loop': 2} |
| w4kv4 | 0-1024 | 1 | 1.000 | 0 | {'perfect': 1} |
| w4kv4 | 1024-2048 | 15 | 0.475 | 0 | {'wrong_rows': 15} |
| w4kv4 | 2048-4096 | 8 | 0.175 | 6 | {'capped_loop': 5, 'wrong_rows': 2, 'capped': 1} |
| w4kv2 | 0-1024 | 3 | 0.109 | 0 | {'wrong_rows': 3} |
| w4kv2 | 1024-2048 | 4 | 0.353 | 0 | {'wrong_rows': 4} |
| w4kv2 | 2048-4096 | 17 | 0.122 | 16 | {'capped_loop': 14, 'wrong_rows': 1, 'capped': 2} |

### countdown 8k (input ~6.5K, gold ~8K; cap 9216)

| arm | length bin (gen tokens) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 1024-2048 | 2 | 1.000 | 0 | {'correct_trace': 2} |
| fp16 | 2048-4096 | 5 | 0.800 | 0 | {'correct_trace': 4, 'wrong_trace': 1} |
| fp16 | 4096-8192 | 29 | 0.793 | 0 | {'wrong_trace': 6, 'correct_trace': 23} |
| fp16 | 8192-inf | 44 | 0.159 | 36 | {'capped': 32, 'correct_trace': 7, 'wrong_trace': 1, 'capped_loop': 4} |
| w4kv4 | 0-1024 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv4 | 1024-2048 | 1 | 1.000 | 0 | {'correct_trace': 1} |
| w4kv4 | 2048-4096 | 3 | 1.000 | 0 | {'correct_trace': 3} |
| w4kv4 | 4096-8192 | 22 | 0.909 | 0 | {'correct_trace': 20, 'wrong_trace': 2} |
| w4kv4 | 8192-inf | 52 | 0.077 | 48 | {'correct_trace': 4, 'capped': 42, 'capped_loop': 6} |
| w4kv2 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| w4kv2 | 1024-2048 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv2 | 2048-4096 | 5 | 0.400 | 0 | {'correct_trace': 2, 'wrong_trace': 3} |
| w4kv2 | 4096-8192 | 7 | 0.286 | 0 | {'wrong_trace': 5, 'correct_trace': 2} |
| w4kv2 | 8192-inf | 65 | 0.000 | 64 | {'capped': 48, 'capped_loop': 16, 'wrong_trace': 1} |

### Per-task (html source page / countdown) is one task per cell; per-item score by arm (main+pilot) where arms disagree: 3 examples per arm

- **w4kv4 cell A loss** `A|W8_2k_2_filtered` fp16 0.527 (wrong_rows, 2280 tok, first margin 3.25) vs w4kv4 0.000 (capped_loop, 3072 tok, first margin 1.75)
  - fp16 tail: `" iPads Samsug aan de hoogste prijs!\tZie omschrijving\t3 jul. '19\teko iPhonefixed\nApple iPad Mini Wi-Fi 32GB Wit\t€\xa0120,98\t3 jul. '19\tComputerwinkelSpijkenisse\n```"`
  - w4kv4 tail: `"erm (Touchscreen + LCD + Onderdelen) AA+ Kwalite\t€\xa018,50\t7 jun. '19\tStuff Enough\niPhone 4 Scherm (Touchscreen + LCD + Onderdelen) AA+ Kwalite\t€\xa018,50\t7 jun. '19"`
- **w4kv4 cell A loss** `A|W54_2k_1_filtered` fp16 0.523 (wrong_rows, 2335 tok, first margin 5.0) vs w4kv4 0.075 (wrong_rows, 1698 tok, first margin 1.25)
  - fp16 tail: `'re flocking to see body of nun 4 years after her burial\t News\tCNN\t1.83\nBody of escaped inmate and convicted killer believed found in Ohio River\t U.S.\tCBS News\t2'`
  - w4kv4 tail: `'body of nun 4 years after her burial\tEntertainment\tCNN\t183\nBody of escaped inmate and convicted killer believed found in Ohio River\tEntertainment\tCBS News\t2\n```'`
- **w4kv4 cell A win/arm better** `A|W278_2k_1_filtered` fp16 0.282 (capped_loop, 3072 tok, first margin 3.5) vs w4kv4 0.783 (wrong_rows, 1835 tok, first margin 0.75)
  - fp16 tail: `', 13h\t$24.99\nforddeals.com\t2d, 7h\t$24.99\ntransys.com\t2d, 7h\t$24.99\ncurp.info\t2d, 23h\t$24.99\nffxi.us\t13h, 34m\t$24.99\nbbb.bio\t1d, 23h\t$24.99\nargos.biz\t2d, 13h\t$24'`
  - w4kv4 tail: `'.io\t23h 35m\t$124.99\npork.io\tdropping\t$124.99\nsion.io\t8d 23h\t$124.99\nkczu.net\t1d 7h\t$24.99\noowb.net\t7h 35m\t$24.99\nialb.net\t1d 7h\t$24.99\nefhi.net\t2d 7h\t$24.99\n```'`
- **w4kv4 cell B loss** `B|97` fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs w4kv4 0.000 (capped, 9216 tok, first margin 5.75)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - w4kv4 tail: `' != 30, drop this branch.\n     |- Try 66 / 5 = 13.2. 13.2 is a decimal, drop this branch.\n    |- Try 36 - 30 = 6. Add 6 to the number set. Current number set: ['`
- **w4kv4 cell B loss** `B|90` fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs w4kv4 0.000 (wrong_trace, 613 tok, first margin 6.5)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - w4kv4 tail: `'22 = 50\nThe step before: 18 + 10 = 28\nThe first step: 18 + 10 = 28\n\nOutput the solution in the required format:\n<Solution>\n18 + 10 = 28\n28 + 22 = 50\n</Solution>'`
- **w4kv4 cell B win/arm better** `B|142` fp16 0.000 (wrong_trace, 9198 tok, first margin 5.0) vs w4kv4 1.000 (correct_trace, 8424 tok, first margin 7.0)
  - fp16 tail: `' 48 - 16 = 3  \nThe first step: 37 - 21 = 16  \n\nOutput the solution in the required format:  \n<Solution>  \n37 - 21 = 16  \n48 - 16 = 3  \n3 + 25 = 28  \n</Solution>'`
  - w4kv4 tail: `'e step before: 48 / 16 = 3\nThe first step: 37 - 21 = 16\n\nOutput the solution in the required format:\n<Solution>\n37 - 21 = 16\n48 / 16 = 3\n3 + 25 = 28\n</Solution>'`
- **w4kv2 cell A loss** `A|W7_2k_2` fp16 0.901 (wrong_rows, 1908 tok, first margin 6.75) vs w4kv2 0.000 (capped_loop, 3072 tok, first margin 11.25)
  - fp16 tail: `'River City Media Spam List\tEmail addresses, IP addresses, Names, Physical addresses\nWeee\tDelivery instructions, Email addresses, Names, Phone numbers, Purchases'`
  - w4kv2 tail: `'esses, Passwords, Usernames, Dates of birth, Email addresses, IP addresses, Passwords, Usernames, Dates of birth, Email addresses, IP addresses, Passwords, User'`
- **w4kv2 cell A loss** `A|W252_2k_2` fp16 0.980 (wrong_rows, 1835 tok, first margin 1.0) vs w4kv2 0.102 (capped_loop, 3072 tok, first margin 5.25)
  - fp16 tail: `'bu LT 1LT 1 LT 1-LT - Easy Financing!\t$3,971\t(1445 S Main St, Chelsea, MI 48118  )\n2009 Ford Focus\t$2,950\t(ANN ARBOR  )\nJeep Patriot 07\t$2,000\t(Ann Arbor  )\n```'`
  - w4kv2 tail: `' AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD!'`
- **w4kv2 cell A win/arm better** `A|W80_2k_2_filtered` fp16 0.000 (wrong_rows, 1451 tok, first margin 3.75) vs w4kv2 0.025 (capped_loop, 3072 tok, first margin 0.75)
  - fp16 tail: `'\nSamsung Galaxy A32 5G 64GB, Handy Awesome Black, Android 10, 4 GB\t€ 277,00\nSamsung Galaxy A02s 32GB, Handy White, Dual SIM, Android 10, 3 GB DDR 4\t€ 149,90\n```'`
  - w4kv2 tail: `'sung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90'`
- **w4kv2 cell B loss** `B|97` fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs w4kv2 0.000 (capped, 9216 tok, first margin 5.75)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - w4kv2 tail: `'0], target: 30. Options for choosing two numbers: [(-2, 29), (-2, 30), (29, 30)].\n  |- Pick two numbers (-2, 29) (numbers left: [30]). Try possible operations.\n'`
- **w4kv2 cell B loss** `B|90` fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs w4kv2 0.000 (capped, 9216 tok, first margin 6.5)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - w4kv2 tail: `'\n     |- Try 158 * 45 = 7110. 7110 exceeds the maximum intermediate result, drop this branch.\n     |- Try 158 / 45 = 3.51. 3.51 is a decimal, drop this branch.\n'`
- **w4kv2 cell B win/arm better** `B|152` fp16 0.000 (capped, 9216 tok, first margin 4.62) vs w4kv2 1.000 (correct_trace, 3293 tok, first margin 6.5)
  - fp16 tail: `'ceeds the maximum intermediate result, drop this branch.  \n     |- Try 1404 / 10 = 140.4. 140.4 is a decimal, drop this branch.  \n    |- Try 39 / 36 = 1.08. 1.0'`
  - w4kv2 tail: `' back the solution:\nFinal step: 3 + 12 = 15\nThe step before: 13 - 10 = 3\nThe first step: 39 / 3 = 13\n\n<Solution>\n39 / 3 = 13\n13 - 10 = 3\n3 + 12 = 15\n</Solution>'`


## Hybrid FP arm (exec_8, 2026-12-10; Q-033; full tables, failure types, examples: results/hybrid_fp/hybrid_fp.md; code/run91hf.py, code/hybrid_fp_rows.py)
**Launch facts.** Qwen3.5-4B, BF16 weights, BF16 KV, FP32 GDN state, no quantization, greedy, non-thinking. Engine: `E-0093/code/hyb93b.py` `Engine(model, kvb=None, pace_on=False)` (E-0093 step 7, BF16 mode; read-only). `engine93hp.py` / `engine93h.py` do not exist as files; `hyb93hp.EnginePK` (packed W4 / KIVI) has no KV16, and hyb93b is the batch-invariant engine whose BF16 mode is the FP reference, so it is the one used. Items: r5_hybrid.json cells A (html_to_tsv 2k, prompt 16.2-23.5K) and B (countdown 8k, prompt ~6.75K), the n per cell from plan6.json (timing 8 + n_rest: A 20, B 80 = 100 items; the same n rule as the dense rows), caps A 3072 / B 9216. Two detached lanes split by `order % 2` (both cells in each): `E-0091-h10-fp-g0` (GPU 0, part 0/2), `E-0091-h10-fp-g2` (GPU 2, part 1/2), `code/lane10.sh`; both ended rc 0 (A 129 / 135 s, B 542 / 574 s, 676 / 713 s total; ~0.4 GPU-h of the 6 GPU-h cap). Raw rows `/SSD/actquant_rloop/E-0091/raw10/hybrid/fp.jsonl` (100 rows, 15 MB).
Batch sizing: from measured model memory (7.8 GiB) + KV bytes per slot at Tmax, capped by items per lane: B = 10 (A, Tmax 26.6-27.1K) and 32 (B, Tmax 16.4K); no OOM, no halving needed. Measured peak (max_memory_allocated): cell A 41.1 / 41.6 GiB, cell B 27.1 GiB (88 GiB cap per process).
**Smoke** (`code/smoke10.sh`, run `E-0091-r10-smoke-g0`, raw10_smoke): 4 smoke items (2 per cell), cap 64, B=1 vs B=2 (the lane cap on a 2-item cell): generated tokens and margins identical for all 4 items (4/4). Only B=1 vs B=2 was tested (items per cell), larger B rests on E-0093's batch-invariance acceptance (fixed 32-slot decode shape).
**Results** (official scorers, every returned prediction; pilot = 8 timing items per cell, main = rest):
| cell | n | score | capped | mean / median gen tok |
|---|---|---|---|---|
| A html_to_tsv 2k (row F1) | 20 (pilot 8: 0.436; main 12: 0.407) | 0.418 | 0.100 | 1940 / 1934 |
| B countdown 8k (accuracy) | 80 (pilot 8: 0.625; main 72: 0.514) | 0.525 | 0.500 | 6500 / 8836 |
Breakdown: cell B: 40 items finish (score 1.000, 3751 mean tokens; 39 correct with trace, 1 without) and 40 hit the 9216 cap (score 0.050 = 2 solved at the cap; 15 of the capped are repeating loops, 23 other capped, 2 capped_solved). Cell A by prompt length: 16-18K 0.019 (n 5), 18-20K 0.096 (n 1), 20-22K 0.649 (n 7), 22-24K 0.519 (n 7); failure types: wrong_rows 15, parse_fail 2 (score 0), capped 2, missing_rows 1; the worst item (W233_2k_1_filtered, score 0.000) wrote 1441 tokens of rows from a different table region with mean margin 13.2. Signals per row (first margin, mean margin, entropy) are in results/hybrid_fp/outputs.jsonl. W4 hybrid arms were NOT run (wait for E-0093 step 13). No finalize / verdict written.
Code hash after this call: f90e49a35d938f4b (`find code -type f | sort | xargs sha256sum | sha256sum`, in E-0091).

## Dense knap / grid rows (exec_7 launch, exec_9 results, 2026-12-10; lanes done rc 0; full file results/dense_knap_grid/knap_grid_rows.md, code/knap_grid_rows.py)
**Completeness (exec_9):** knap5.155 and grid5.155 each 104 / 104 ids of the uniform rows (A 24, B 80), 0 missing, 0 duplicates; 0 NaN-logit rows in any arm. Scored with finalize5 on raw6 (uniform) + raw9 (knap/grid): `results/dense_knap_grid/{per_unit,outputs}.jsonl, metrics.json, tables.md` (520 rows). Nothing re-run (0 GPU-h in this call). Lane time: knap 627 s, grid 1773 s (grid cell B 1483 s because 77 of 80 items ran to the 9216 cap).
**Memory:** measured stored KV bytes per token equal the kvlayout value (knap 19596, grid 20732); the arms' memory_bytes are 5.535e9 / 5.533e9. The T_lo figure is not named in prereg / plan6, so no comparison against it is made here. Peak memory is the whole-process max_memory_allocated at the lane's batch (B 32 in A, 64 in B), set by pre-allocation, not by the minimum the arm needs. The uniform arms recorded no per-token KV bytes.
**Facts read from the tables (main split, n = 16 in A / 12 websites, 72 in B; no interpretation):**
- Cell A: knap 0.166, grid 0.211, w4kv4 0.401, w4kv2 0.167, fp16 0.417. FP - knap +0.250 [+0.117, +0.439]; FP - grid +0.205 [+0.076, +0.377]. knap - w4kv4 -0.235 [-0.424, -0.082]; grid - w4kv4 -0.190 [-0.379, -0.039]; knap - w4kv2 -0.001 [-0.150, +0.126]; grid - w4kv2 +0.044 [-0.111, +0.181]. Cap rates: knap 0.31, grid 0.25 (w4kv4 0.125, w4kv2 0.69).
- Cell B: knap 0.000, grid 0.014, w4kv4 0.333, w4kv2 0.056, fp16 0.472. FP - knap +0.472 [+0.361, +0.583]; FP - grid +0.458 [+0.347, +0.583]; knap - w4kv4 -0.333 [-0.444, -0.222]; grid - w4kv4 -0.319 [-0.431, -0.222]; knap - w4kv2 -0.056 [-0.111, -0.014]; grid - w4kv2 -0.042 [-0.097, +0.014].
- **Cell B output type differs between the two picks:** knap answered 77 / 80 items directly with a `<Solution>` block and no search trace (median 39 tokens, all `wrong_no_trace`), 3 ran to the cap in a loop; grid ran to the cap on 77 / 80 (cap rate 0.963, 69 `capped`, 8 `capped_loop`), 1 correct trace, 2 wrong trace. fp16 wrote a trace on all finished items (median 8966 tokens, cap rate 0.45). knap vs grid in cell B therefore differ in finish rate (+0.917) while both score ~0; the knap number is not a reasoning-length loss (it is a no-trace wrong answer) and the paired score gaps there should not be read as the same failure as w4kv2's.
- Cell A: both picks have the same failure mix as w4kv2 (capped_loop 7 each of 24, wrong_rows 14-15), with more 0-1024-token short outputs than fp16 (knap 8, grid 6 vs fp16 3). Only 1 perfect row per pick.
- Ordering (main): A fp16 > w4kv4 > grid > w4kv2 > knap; B fp16 > w4kv4 > w4kv2 > grid > knap (descriptive; knap vs grid in A -0.045 [-0.102, -0.001], in B -0.014 [-0.042, 0.000]).
- Caveats: cell A main n = 16 (wide intervals); the picks run on engine93sp3, uniform on engine93 / engine93s (different engine code; the knap/grid vs uniform contrasts are across engines); unfinished-by-cap rows are scored as returned.

#### Dense table with knap5.155 / grid5.155 (Qwen3-8B, greedy; knap/grid: engine93sp3, uniform: engine93 fp16 / engine93s packed)

| cell | arm | split | n | score | cap/unfinished | mean gen tok | median tok | peak GiB (max_memory_allocated) | KV B/token measured | KV B/token kvlayout | weight+KV memory_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (A) | fp16 | all | 24 | 0.444 | 0.125 | 1876 | 1918 | timing:50.7 / rest:69.3 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | fp16 | main | 16 | 0.417 | 0.125 | 1917 | 1935 |  | | |  |
| html_to_tsv 2k (A) | fp16 | pilot | 8 | 0.500 | 0.125 | 1796 | 1680 |  | | |  |
| html_to_tsv 2k (A) | w4kv4 | all | 24 | 0.397 | 0.250 | 2126 | 1952 | timing:29.1 / rest:65.7 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | w4kv4 | main | 16 | 0.401 | 0.125 | 2046 | 1952 |  | | |  |
| html_to_tsv 2k (A) | w4kv4 | pilot | 8 | 0.387 | 0.500 | 2287 | 2487 |  | | |  |
| html_to_tsv 2k (A) | w4kv2 | all | 24 | 0.159 | 0.667 | 2494 | 3072 | timing:25.4 / rest:43.3 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | w4kv2 | main | 16 | 0.167 | 0.688 | 2555 | 3072 |  | | |  |
| html_to_tsv 2k (A) | w4kv2 | pilot | 8 | 0.142 | 0.625 | 2373 | 3072 |  | | |  |
| html_to_tsv 2k (A) | knap5.155 | all | 24 | 0.199 | 0.375 | 1921 | 2086 | 44.5 | 19596 | 19596 | 5.535e+09 |
| html_to_tsv 2k (A) | knap5.155 | main | 16 | 0.166 | 0.312 | 1773 | 1936 |  | | |  |
| html_to_tsv 2k (A) | knap5.155 | pilot | 8 | 0.264 | 0.500 | 2218 | 2602 |  | | |  |
| html_to_tsv 2k (A) | grid5.155 | all | 24 | 0.240 | 0.333 | 2003 | 2011 | 45.4 | 20732 | 20732 | 5.533e+09 |
| html_to_tsv 2k (A) | grid5.155 | main | 16 | 0.211 | 0.250 | 1909 | 2003 |  | | |  |
| html_to_tsv 2k (A) | grid5.155 | pilot | 8 | 0.297 | 0.500 | 2190 | 2581 |  | | |  |
| countdown 8k (B) | fp16 | all | 80 | 0.450 | 0.450 | 7514 | 8966 | timing:34.3 / rest:64.8 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | fp16 | main | 72 | 0.472 | 0.444 | 7519 | 8966 |  | | |  |
| countdown 8k (B) | fp16 | pilot | 8 | 0.250 | 0.500 | 7464 | 7709 |  | | |  |
| countdown 8k (B) | w4kv4 | all | 80 | 0.350 | 0.600 | 7880 | 9216 | timing:21.8 / rest:67.9 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | w4kv4 | main | 72 | 0.333 | 0.625 | 7870 | 9216 |  | | |  |
| countdown 8k (B) | w4kv4 | pilot | 8 | 0.500 | 0.375 | 7965 | 8352 |  | | |  |
| countdown 8k (B) | w4kv2 | all | 80 | 0.050 | 0.800 | 8199 | 9216 | timing:19.6 / rest:75.5 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | w4kv2 | main | 72 | 0.056 | 0.792 | 8186 | 9216 |  | | |  |
| countdown 8k (B) | w4kv2 | pilot | 8 | 0.000 | 0.875 | 8319 | 9216 |  | | |  |
| countdown 8k (B) | knap5.155 | all | 80 | 0.000 | 0.037 | 383 | 39 | 42.2 | 19596 | 19596 | 5.535e+09 |
| countdown 8k (B) | knap5.155 | main | 72 | 0.000 | 0.042 | 421 | 39 |  | | |  |
| countdown 8k (B) | knap5.155 | pilot | 8 | 0.000 | 0.000 | 40 | 38 |  | | |  |
| countdown 8k (B) | grid5.155 | all | 80 | 0.013 | 0.963 | 8951 | 9216 | 43.2 | 20732 | 20732 | 5.533e+09 |
| countdown 8k (B) | grid5.155 | main | 72 | 0.014 | 0.958 | 8921 | 9216 |  | | |  |
| countdown 8k (B) | grid5.155 | pilot | 8 | 0.000 | 1.000 | 9216 | 9216 |  | | |  |

#### Paired differences (main split; 95% bootstrap, cell A clustered by website, cell B by item). Positive = first arm higher

| cell | contrast | n | clusters | mean diff score | 95% | diff finish rate | 95% |
|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (A) | fp16 - w4kv4 | 16 | 12 | +0.015 | [-0.084, +0.113] | +0.000 | [-0.200, +0.188] |
| html_to_tsv 2k (A) | fp16 - w4kv2 | 16 | 12 | +0.249 | [+0.138, +0.396] | +0.562 | [+0.231, +0.824] |
| html_to_tsv 2k (A) | fp16 - knap5.155 | 16 | 12 | +0.250 | [+0.117, +0.439] | +0.188 | [-0.067, +0.467] |
| html_to_tsv 2k (A) | fp16 - grid5.155 | 16 | 12 | +0.205 | [+0.076, +0.377] | +0.125 | [-0.118, +0.400] |
| html_to_tsv 2k (A) | knap5.155 - w4kv4 | 16 | 12 | -0.235 | [-0.424, -0.082] | -0.188 | [-0.467, +0.067] |
| html_to_tsv 2k (A) | knap5.155 - w4kv2 | 16 | 12 | -0.001 | [-0.150, +0.126] | +0.375 | [+0.067, +0.611] |
| html_to_tsv 2k (A) | grid5.155 - w4kv4 | 16 | 12 | -0.190 | [-0.379, -0.039] | -0.125 | [-0.400, +0.118] |
| html_to_tsv 2k (A) | grid5.155 - w4kv2 | 16 | 12 | +0.044 | [-0.111, +0.181] | +0.438 | [+0.071, +0.706] |
| html_to_tsv 2k (A) | knap5.155 - grid5.155 | 16 | 12 | -0.045 | [-0.102, -0.001] | -0.062 | [-0.267, +0.154] |
| countdown 8k (B) | fp16 - w4kv4 | 72 | 72 | +0.139 | [+0.014, +0.264] | +0.181 | [+0.056, +0.306] |
| countdown 8k (B) | fp16 - w4kv2 | 72 | 72 | +0.417 | [+0.292, +0.528] | +0.347 | [+0.194, +0.500] |
| countdown 8k (B) | fp16 - knap5.155 | 72 | 72 | +0.472 | [+0.361, +0.583] | -0.403 | [-0.528, -0.278] |
| countdown 8k (B) | fp16 - grid5.155 | 72 | 72 | +0.458 | [+0.347, +0.583] | +0.514 | [+0.403, +0.625] |
| countdown 8k (B) | knap5.155 - w4kv4 | 72 | 72 | -0.333 | [-0.444, -0.222] | +0.583 | [+0.444, +0.708] |
| countdown 8k (B) | knap5.155 - w4kv2 | 72 | 72 | -0.056 | [-0.111, -0.014] | +0.750 | [+0.653, +0.847] |
| countdown 8k (B) | grid5.155 - w4kv4 | 72 | 72 | -0.319 | [-0.431, -0.222] | -0.333 | [-0.444, -0.222] |
| countdown 8k (B) | grid5.155 - w4kv2 | 72 | 72 | -0.042 | [-0.097, +0.014] | -0.167 | [-0.278, -0.069] |
| countdown 8k (B) | knap5.155 - grid5.155 | 72 | 72 | -0.014 | [-0.042, +0.000] | +0.917 | [+0.847, +0.972] |

Ordering (main, by score): cell A: fp16 0.417 > w4kv4 0.401 > grid5.155 0.211 > w4kv2 0.167 > knap5.155 0.166; cell B: fp16 0.472 > w4kv4 0.333 > w4kv2 0.056 > grid5.155 0.014 > knap5.155 0.000

#### Failure split by cell, arm and output-length bin (all items, pilot + main). types = finalize5 failure types

### html_to_tsv 2k (A)

| arm | length bin (gen tok) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 0-1024 | 3 | 0.700 | 0 | {'wrong_rows': 1, 'perfect': 1, 'extra_rows': 1} |
| fp16 | 1024-2048 | 14 | 0.456 | 0 | {'perfect': 1, 'wrong_rows': 13} |
| fp16 | 2048-4096 | 7 | 0.312 | 3 | {'capped_loop': 2, 'wrong_rows': 4, 'capped': 1} |
| w4kv4 | 0-1024 | 1 | 1.000 | 0 | {'perfect': 1} |
| w4kv4 | 1024-2048 | 15 | 0.475 | 0 | {'wrong_rows': 15} |
| w4kv4 | 2048-4096 | 8 | 0.175 | 6 | {'capped': 1, 'wrong_rows': 2, 'capped_loop': 5} |
| w4kv2 | 0-1024 | 3 | 0.109 | 0 | {'wrong_rows': 3} |
| w4kv2 | 1024-2048 | 4 | 0.353 | 0 | {'wrong_rows': 4} |
| w4kv2 | 2048-4096 | 17 | 0.122 | 16 | {'capped_loop': 14, 'wrong_rows': 1, 'capped': 2} |
| knap5.155 | 0-1024 | 8 | 0.340 | 0 | {'wrong_rows': 7, 'perfect': 1} |
| knap5.155 | 1024-2048 | 4 | 0.350 | 0 | {'wrong_rows': 4} |
| knap5.155 | 2048-4096 | 12 | 0.055 | 9 | {'capped_loop': 7, 'capped': 2, 'wrong_rows': 3} |
| grid5.155 | 0-1024 | 6 | 0.482 | 0 | {'wrong_rows': 5, 'perfect': 1} |
| grid5.155 | 1024-2048 | 7 | 0.378 | 0 | {'wrong_rows': 7} |
| grid5.155 | 2048-4096 | 11 | 0.020 | 8 | {'capped_loop': 7, 'capped': 1, 'wrong_rows': 3} |

### countdown 8k (B)

| arm | length bin (gen tok) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 1024-2048 | 2 | 1.000 | 0 | {'correct_trace': 2} |
| fp16 | 2048-4096 | 5 | 0.800 | 0 | {'correct_trace': 4, 'wrong_trace': 1} |
| fp16 | 4096-8192 | 29 | 0.793 | 0 | {'wrong_trace': 6, 'correct_trace': 23} |
| fp16 | 8192-inf | 44 | 0.159 | 36 | {'capped': 32, 'capped_loop': 4, 'wrong_trace': 1, 'correct_trace': 7} |
| w4kv4 | 0-1024 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv4 | 1024-2048 | 1 | 1.000 | 0 | {'correct_trace': 1} |
| w4kv4 | 2048-4096 | 3 | 1.000 | 0 | {'correct_trace': 3} |
| w4kv4 | 4096-8192 | 22 | 0.909 | 0 | {'wrong_trace': 2, 'correct_trace': 20} |
| w4kv4 | 8192-inf | 52 | 0.077 | 48 | {'capped': 42, 'correct_trace': 4, 'capped_loop': 6} |
| w4kv2 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| w4kv2 | 1024-2048 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv2 | 2048-4096 | 5 | 0.400 | 0 | {'correct_trace': 2, 'wrong_trace': 3} |
| w4kv2 | 4096-8192 | 7 | 0.286 | 0 | {'wrong_trace': 5, 'correct_trace': 2} |
| w4kv2 | 8192-inf | 65 | 0.000 | 64 | {'capped_loop': 16, 'capped': 48, 'wrong_trace': 1} |
| knap5.155 | 0-1024 | 77 | 0.000 | 0 | {'wrong_no_trace': 77} |
| knap5.155 | 8192-inf | 3 | 0.000 | 3 | {'capped_loop': 3} |
| grid5.155 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| grid5.155 | 2048-4096 | 2 | 0.500 | 0 | {'correct_trace': 1, 'wrong_trace': 1} |
| grid5.155 | 8192-inf | 77 | 0.000 | 77 | {'capped': 69, 'capped_loop': 8} |

### Failure-type totals per cell and arm (all items)

| cell | arm | types | n_nan_logit rows |
|---|---|---|---|
| A | fp16 | {'wrong_rows': 18, 'perfect': 2, 'capped_loop': 2, 'extra_rows': 1, 'capped': 1} | 0 |
| A | w4kv4 | {'wrong_rows': 17, 'capped': 1, 'capped_loop': 5, 'perfect': 1} | 0 |
| A | w4kv2 | {'capped_loop': 14, 'wrong_rows': 8, 'capped': 2} | 0 |
| A | knap5.155 | {'wrong_rows': 14, 'capped_loop': 7, 'capped': 2, 'perfect': 1} | 0 |
| A | grid5.155 | {'capped_loop': 7, 'capped': 1, 'wrong_rows': 15, 'perfect': 1} | 0 |
| B | fp16 | {'wrong_trace': 8, 'capped': 32, 'correct_trace': 36, 'capped_loop': 4} | 0 |
| B | w4kv4 | {'capped': 42, 'correct_trace': 28, 'wrong_trace': 4, 'capped_loop': 6} | 0 |
| B | w4kv2 | {'capped_loop': 16, 'capped': 48, 'wrong_trace': 12, 'correct_trace': 4} | 0 |
| B | knap5.155 | {'wrong_no_trace': 77, 'capped_loop': 3} | 0 |
| B | grid5.155 | {'capped': 69, 'capped_loop': 8, 'correct_trace': 1, 'wrong_trace': 2} | 0 |

#### Examples where arms disagree: 3 per arm (knap5.155, grid5.155), vs fp16 (all items; 2 largest FP-minus-arm losses, 1 largest arm-better win; per cell shown for the cell with most disagreement)

- **knap5.155 loss** cell A `A|W133_2k_1`: fp16 1.000 (perfect, 1977 tok, first margin 6.75) vs knap5.155 0.000 (capped_loop, 3072 tok, first margin 4.25, mean margin 17.31, margin<1 tokens 0)
  - fp16 tail: `'ills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - knap5.155 tail: `'(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA 90212\t$2,795 - $3,195\t1 Bed\t(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA '`
- **knap5.155 best arm-vs-fp16 (win or smallest loss)** cell A `A|W189_2k_2_filtered`: fp16 0.000 (capped_loop, 3072 tok, first margin 3.25) vs knap5.155 0.000 (capped, 3072 tok, first margin 9.75, mean margin 20.55, margin<1 tokens 4)
  - fp16 tail: `'\t(717) 745-5545\nAll Points Home Inspections Services\tBlakely\t(570) 280-5370\nHomechek, Inc\tYork\t(717) 965-6535\nChestnut Property Inspections, LLC\tRichland\t(717) '`
  - knap5.155 tail: `'nell\tClearview Inspections LLC\t(570) 561-3981\nDonald Minehart, CMI\tThe Diamond Group Home Inspections\t(412) 342-6663\nDean Osborn\tTEK Services Group, LLC\t(717) 3'`
- **knap5.155 loss** cell B `B|97`: fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs knap5.155 0.000 (wrong_no_trace, 37 tok, first margin 8.75, mean margin 16.27, margin<1 tokens 0)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - knap5.155 tail: `'<Solution>\n36 - 34 = 2  \n29 + 2 = 31  \n31 - 30 = 1  \n</Solution>'`
- **knap5.155 loss** cell B `B|90`: fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs knap5.155 0.000 (wrong_no_trace, 40 tok, first margin 7.88, mean margin 20.60, margin<1 tokens 0)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - knap5.155 tail: `'<Solution>\n10 + 22 = 32  \n45 - 18 = 27  \n32 + 27 = 59  \n</Solution>'`
- **grid5.155 loss** cell A `A|W133_2k_1`: fp16 1.000 (perfect, 1977 tok, first margin 6.75) vs grid5.155 0.000 (capped_loop, 3072 tok, first margin 6.5, mean margin 16.31, margin<1 tokens 1)
  - fp16 tail: `'ills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - grid5.155 tail: `') 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA 90211\t$2,900 - $3,599\t2 Beds\t(657) 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA'`
- **grid5.155 best arm-vs-fp16 (win or smallest loss)** cell A `A|W7_2k_1`: fp16 0.754 (wrong_rows, 2026 tok, first margin 4.75) vs grid5.155 0.885 (wrong_rows, 1783 tok, first margin 11.75, mean margin 16.14, margin<1 tokens 7)
  - fp16 tail: `'ers (2022 breach)\tEmail addresses\nThe Kodi Foundation\tEmail addresses\nGenesis Market\tEmail addresses\nSundry Files\tEmail addresses\nLeaked Reality\tEmail addresses'`
  - grid5.155 tail: `'IP addresses, Passwords, Usernames\nGawker\tEmail addresses, Passwords, Usernames\nWeee\tDelivery instructions, Email addresses, Names, Phone numbers, Purchases\n```'`
- **grid5.155 loss** cell B `B|97`: fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs grid5.155 0.000 (capped, 9216 tok, first margin 0.38, mean margin 14.75, margin<1 tokens 7)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - grid5.155 tail: `'      |- Try 95 * 34 = 3230. 3230 exceeds the maximum intermediate result, drop this branch.\n       |- Try 95 / 34 = 2.79. 2.79 is a decimal, drop this branch.\n'`
- **grid5.155 loss** cell B `B|90`: fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs grid5.155 0.000 (wrong_trace, 607 tok, first margin 2.0, mean margin 18.23, margin<1 tokens 9)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - grid5.155 tail: `'nal step: 28 + 22 = 50\n     |- Step before: 18 + 10 = 28\n     |- First step: 18 + 10 = 28\n\n</Search Procedure>\n\n<Solution>\n18 + 10 = 28\n28 + 22 = 50\n</Solution>'`

- Call line: 2026-12-10 exec_9: finalized knap / grid rows; wrote code/knap_grid_rows.py, results/dense_knap_grid/*; edited report.md. Nothing outside E-0091 changed.
- Cleanup: GPU lock dirs gpu{5,6}.lock were already absent; deleted the scratchpad symlink folder; kept raw9 (cited).
- **Launched** (jobs.jsonl): `E-0091-k9-knap` (GPU 5, pid 637908) = knap5.155 ("knap7") and `E-0091-k9-grid` (GPU 6, pid 637927) = grid5.155 ("grid344"), both `code/lane9.sh <arm>` -> `code/run91k.py` (run91d.py on **engine93sp3**: `SP3.Engine`, picks via `engine85.arch_of`, `SP.set_arch_kv`; pruning, deferred mask, block Hadamard, 3-bit planes, KIVI groups per pick; no `fake` fallback needed). Same 104 items per arm (A 24, B 80) and cell caps, seed-91092 order, greedy, as the uniform rows. Rows -> `/SSD/actquant_rloop/E-0091/raw9/dense/<arm>.jsonl` (resumable by item id; B from fit_B with halving-retry on OOM, 88 GiB cap). Timeout 12600 s per lane (<= 3.5 GPU-h each, cap 8 GPU-h). The lanes record per cell in `raw9/dense/timing.jsonl`: peak GiB, `kv_bytes_per_token_measured` (eng.kv_packed_bytes) and `kv_bytes_per_token_kvlayout` (E-0093 kvlayout sp3), raw_per_row, Tmax, B, sec. Per item row: answer text, n_tokens, hit_cap, first_margin, stop (same fields as the uniform rows).
- **Smoke** (`results/smoke/smoke9.md`, raw9_smoke): knap5.155, 4 items, cap 160: rc 0, finite margins, measured kv bytes per token 19596.0 = kvlayout sp3 19596.0. Started with GPU 5 and 6 empty (nvidia-smi, lock dirs `/SSD/actquant_rloop/E-0091/gpu{5,6}.lock`); GPU 4 (E-0093 s12lane3) not touched. First cell-A batch: B = 32 (fit_B: 545 / 574 MiB per row, Tmax 26816).
- **Not done in this call (lanes still running; nothing re-invokes me):** the table rows, failure split, examples and paired FP-minus-arm / arm-minus-uniform differences. `STOP` file not present at launch.
- **T_lo budget:** not found in prereg / plan6 by name; the arms' `memory_bytes` (FR.memory, 5.535e9 knap, 5.533e9 grid) are in timing.jsonl next to the kv bytes. PI to name the T_lo figure to compare.
- **Next call:** when both `E-0091-k9-*` end lines exist in jobs.jsonl (logs results/logs/E-0091-k9-*.log): check 104 ids per arm in raw9/dense; rerun `bash code/lane9.sh <arm>` (resumable) if rc != 0; run finalize5 over raw6 + raw9 rows as for dense_rows.py (extend ARMS with knap5.155, grid5.155, read raw9 for those two), then write the table, failure split, 3 examples per arm and the paired differences into this section. Remove `/SSD/actquant_rloop/E-0091/gpu{5,6}.lock` after the lanes end.
- Call line: 2026-12-10 exec_7: wrote code/run91k.py, code/lane9.sh, results/smoke/smoke9.md, results/logs/E-0091-k-smoke.log, launched 2 lanes; edited jobs.jsonl, report.md. Nothing outside E-0091 changed (E-0093 read only).
- Cleanup: deleted nothing; kept raw9_smoke (cited) and the two GPU lock dirs (lanes running).

## Hybrid W4 arms (exec_10 + exec_11, 2026-12-10; status: running — 3 lanes on GPUs 5/6/7, smoke PASSED, cell A done, cell B running)
- **Code (new):** `code/run91hq.py` (runner on `E-0093/code/engine93hq.py` `EnginePKQ`, read-only: packed W4 awqclipstd via `W4Swap(packed)`, packed KIVI + Hadamard KV, fp32 state, PACE48 codec as fake in kv2p; same items `r5_hybrid.json`, n from plan6 (A 20, B 80), caps A 3072 / B 9216, non-thinking, row format of run91hf.py, resumable by id). Per cell and attempt it records layout bytes (W4 packed + other weights + KV alloc + state at fp32 and state at the PACE48 codec bytes) and measured peak (`timing_<arm>_*.jsonl`). `code/lane11.sh` (lane), `code/smoke_cmp_hq.py` (smoke check), `code/env_hybrid_q.sh` (env).
- **Lanes (detached, rules 4-6; jobs.jsonl):** `E-0091-h11-kv2p` (W4+KV2+PACE48, candidate GPUs 2 3), `E-0091-h11-kv3` (W4+KV3, GPUs 4 7), `E-0091-h11-kv4` (W4+KV4, GPUs 2 3 4 7; first waits until E-0093's report marks "W4 + KV4: ready / PASS", exits rc 3 if it says not ready / FAIL). Each waits for an EMPTY GPU (no process, < 1 GiB, two checks 300 s apart, mkdir lock in results/logs), never co-locates, then runs the smoke (4 items, cap 64, B 1 vs 2, tokens and margins must be identical, `results/smoke/smoke_hq_<arm>.md`) and only if it passes the full arm (raw rows `/SSD/actquant_rloop/E-0091/raw11/hybrid/<arm>.jsonl`, smoke raw in `raw11/smoke`). Logs `results/logs/E-0091-h11-<arm>.log`. Lane pids 681309 / 681318 / 681327.
- **State at hand-over:** at launch all GPUs had a process or > 40 GB used by others except GPU 5 (E-0093's kv4 lane) and GPU 1 (not assigned to me, not used). E-0093 step 13 kv4 is still running, so the kv4 lane waits on that line. No smoke ran yet; **the runner has never run on a GPU, so a first failure in the smoke is possible** (the lane exits non-zero and the log has the traceback).
- **Not done:** hybrid table, paired FP-minus-arm, failure split, 3 examples per arm, memory table (needs the rows; a rows script like `hybrid_fp_rows.py` for the three arms is the next call). Budget cap 10 GPU-h; expected ~0.5-1 GPU-h per arm from the FP arm's 0.4 GPU-h and engine93hq speed 0.77-0.82x the HF path.
- **Next call:** read the three logs / `results/smoke/smoke_hq_*.md`; when the lanes ended write the rows script and this section's tables. If a lane died, fix and rerun `bash code/lane11.sh <arm> <gpus>` (resumes).
- Code hash: dd0e32aeb5c45a70. Nothing outside experiments/E-0091 changed. The brief's rule text names E-0086; I followed "This call" (E-0091).
- Cleanup: nothing created to delete; lane locks `results/logs/gpu<g>.lock` are removed by each lane on exit.

## Prepared, NOT launched
- **knap5.155 / grid5.155:** `code/launch_knap.sh` (+ `lane6k.sh`) refuses until `code/guard_s6.py` prints PASS. The guard needs E-0093 `results/s6/PASS` (a file nobody has written yet) AND the numeric reading of s6 (unit93x_cuda pass; mixA / mixB B 1 vs 8 / 24 / 128 bitwise; no NaN). The numeric part passes today; the marker file does not exist, so the guard blocks.
- **Finding the PI must decide (not in the prereg's revision 6):** the two picks (E-0062 knap7, E-0023 grid344) are not plain per-layer bits. Knap7 K: 3 bit in 28 layers, 2 bit in 8; groups 32 / 64 / 128; ThinK pruning of K in 34 layers (16-64 channels) and of V in 13 layers; W 2 / 3 / 4 bit per linear. Grid344 is similar (K pruning 25 layers, V pruning 11, group 32 / 64). engine93x `packed` asserts no ThinK pruning and group 128, so they cannot run packed. `run91d.py` therefore uses engine93x mode `fake` (batch-invariant, engine85's fake-quant rule) for these two arms; this was NOT run or smoked. Prereg rev 6 only names the fallback "K / V in {2, 4, 8}" for a failing 3-bit; it does not cover pruning / groups. Smallest fix options: (a) accept `fake` mode for the picks (then they are not "packed" but the same quantization rule), (b) re-search with K / V in {2, 4, 8}, group 128, no pruning.
- **Hybrid arms:** `code/run91h.py` (engine93hp: hyb93hp.EnginePK, W4 packed, KV 2 / 4, PACE48 fake per row; fp via hyb93b) is written but never run or smoked; it exits at once unless E-0093 `results/s8/PASS` exists. `code/launch_hybrid.sh` is a stub. E-0093 step 8 GPU acceptance has not reported; KV16 is not in EnginePK (fp arm uses hyb93b), PACE state is not packed.
- r5 timing outputs stay on disk, labelled r5 and discarded: `/SSD/actquant_rloop/E-0091/raw5*` (not read by rev 6 except the hybrid reservation above).

## How to continue (next call)
1. When the lane ends (`E-0091-r6-g4` end line in jobs.jsonl; log results/logs/E-0091-r6-g4.log): the 3 uniform arms have rows in raw6/dense/{fp16,w4kv4,w4kv2}.jsonl for orders < 8 + n per cell (n in results/plan6.json). Re-running the lane's units is safe (resumable).
2. After E-0093 writes s6 PASS and the PI settles the pruning / group question: `bash code/launch_knap.sh <gpus>`; after E-0093 step 8: smoke `run91h.py`, then hybrid timing / rest.
3. `bash code/finalize.sh` (needs all 8 arms) then `python scripts/score.py experiments/E-0091 --out experiments/E-0091/verdict.json`.

## Calls (rev 6)
- 2026-12-10 exec_3: ported the dense runner to engine93, smoke, launched lane g4; prepared knap / grid / hybrid. Files changed (all inside experiments/E-0091): code/{run91d.py, run91h.py, env_dense6.sh, env_hybrid6.sh, guard_s6.py, plan6.py, lane6.sh, lane6k.sh, launch.sh (replaced), launch_knap.sh, launch_hybrid.sh, smoke6.sh, finalize.sh (r6)}; results/smoke/{smoke.md, per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, score_smoke.out, sanity5.json, known5.json, r5_discarded/}; results/logs/E-0091-r6-*.log; jobs.jsonl; report.md. Outside: /SSD/actquant_rloop/E-0091/{raw6_smoke, raw6}. Nothing outside E-0091 changed.

- 2026-12-10 · exec_10 (hybrid W4 arms): wrote run91hq.py, lane11.sh, smoke_cmp_hq.py, env_hybrid_q.sh; launched 3 waiting lanes; appended jobs.jsonl; this report.

## Cleanup (rev 6)
- Deleted: code/__pycache__; scratchpad known-answer temp folders. Left on purpose: raw6_smoke (cited), raw6 (the lane writes there), r5 raw folders (discarded, labelled).

---
## History: revision 5 report (discarded runs)
# Report E-0091 (revision 5: cell A = html_to_tsv 2k at 16-24K input, cell B = countdown 8k with ~8K output)

## Headline for the PI (exec_2)
- **Status: running.** The jobs launched at 11:10 UTC are `E-0091-r5-g6` (pid 534661; it started on GPU 6) and `E-0091-r5-g5` (pid 534686).
  - E-0093 started 3 jobs on GPU 5 at 10:38, the same second as my smoke. `E-0091-r5-g5` waits up to 3 h for E-0093's last GPU-5
    job (`E-0093-acc-w4kv2-e93`, timeout 11:38) to write its end line and for GPU 5 to drop below 1 GB, and only then starts.
  Update: that job ended at 11:13, and lane g5 started on the empty GPU 5 at 11:13:10 (first unit: hybrid fp timing).
  - Check at 11:14: the first timing cell (dense fp16, cell A) gave 8 rows, 0 NaN, 2 capped, in 218 s at B = 8.
  - The two lanes share a queue. Both run the timing items (8 per cell x arm) first. A barrier follows, then plan5.py fixes n from
    timing only (results/plan.json / plan.md), then the rest units run, then finalize.sh.
- **engine85 NaN bug hit this design; it is fixed.**
  - In the first dense smoke, 6 of the 8 quantized-arm countdown rows had all-NaN log-probs. Those rows come from the second K / V
    allocation in the process (cell A -> free -> cell B).
  - This is E-0093's finding: engine85's `torch.empty` buffers, with SDPA reading the masked tail.
  - run5d.py now zeroes K / V after every alloc; engine85 itself is unchanged. The re-smoke has 0 NaN rows. finalize labels any NaN
    row `nan_logits`, so such a row is never counted as model output.
- **Expect a cut n.** Early rate on GPU 6: dense fp16 cell A at batch 8 decodes about 89 tok/s. Cell B (9,216-token cap) will cost
  roughly 1-1.5 min per item per arm at batch 8. All 192 remaining countdown items x 8 arms would far exceed 15 GPU-h, so the
  registered rule will cut n (the same fraction f for every cell). The projection uses batch-8 timing, which makes it conservative,
  so the run will likely use less than the budget.

## Items (code/prep5.py -> /SSD/actquant_rloop/E-0091/items/r5_{dense,hybrid}.json; index + sha256 in results/items/r5_info.json)
| model | cell | n | prompt tokens | gold output tokens min / median / max | decode cap (all arms) | websites |
|---|---|---|---|---|---|---|
| Qwen3-8B | A html_to_tsv_2k | 52 | 16,120 - 23,822 | 470 / 1,601 / 3,984 | 3,072 | 15 |
| Qwen3.5-4B | A html_to_tsv_2k | 42 | 16,214 - 23,541 | 434 / 1,585 / 3,958 | 3,072 | 13 |
| Qwen3-8B | B countdown_8k | 200 | 6,548 - 6,551 | 4,652 / 7,706 / 9,680 | 9,216 | - |
| Qwen3.5-4B | B countdown_8k | 200 | 6,751 - 6,754 | 4,797 / 7,932 / 9,964 | 9,216 | - |

- Cell A bin: [16000, 24000) chat-template tokens per model. These are the edges that give the prereg's counts (52 dense; 42 hybrid,
  results/prep/longproc_bins.json "16000-24000").
- Cell A cap: min(3072 = HELMET native 2k cap, ceil(1.5 x 3,984)) = 3,072. Gold outputs above 2,048 tokens can still finish; the
  longest gold (3,984) is above the cap.
- Cell B cap: 9,216 (prereg). Some gold traces (max 9,680 / 9,964) are longer than the cap. A model that follows the reference
  search procedure on those items cannot finish. finalize counts them per arm (`gold>cap`).
- Order: per model x cell, ids sorted, then `random.Random(91092).shuffle`. Positions 0-7 are the timing (pilot) items; 8.. are the
  rest. The timing ids are listed in r5_info.json.
- Smoke items are never in a cell: 2 html_2k items with prompts in [14000, 16000) and 2 countdown_0.5k items.

## Rule that fixes n (written before any timing exists; code/plan5.py, reads only timing.jsonl and jobs.jsonl)
- `t[model, cell, arm]` = measured seconds per timing item (cell wall time / 8). `load` = measured model-ready seconds.
- `N` = cell items - 8.
- `P_full` = sum of N x t + loads. This is conservative, because the rest runs at a larger batch than 8.
- `used` = GPU-seconds of every rev 5 job of E-0091 so far (smoke, plus the lanes up to now).
- `B` = 0.9 x (15 GPU-h - used). The factor 0.9 covers the idle tail of 2 lanes.
- If `P_full` <= B, then n = N. Otherwise f = (B - loads) / (P_full - loads), and n = floor(f x N) per model x cell. The same n is used
  for every arm of a cell, and the same f for all cells.
- Per-unit timeout = 1.5 x the projected unit seconds + 900 s.
- Gaps and orderings use the rest items only. The timing items are reported separately as pilot. If n = 0, no ordering is
  reported.

## How it runs
- `bash code/launch.sh 5 6` starts one detached job per GPU (`E-0091-r5-g5`, `E-0091-r5-g6`). Each job runs code/lane5.sh:
  1. Timing units (8 arm units: dense fp16 / w4kv4 / w4kv2 / knap5.155 / grid5.155; hybrid fp / kv4 / kv2) come from a shared
     flock'd queue. Each unit runs cell A then cell B, 8 items each.
  2. A barrier waits until both lanes have finished timing.
  3. plan5.py writes results/plan.json and plan.md (the first lane writes them; the second leaves them unchanged).
  4. The rest units run from the shared queue, largest first, each with its timeout.
  5. finalize.sh runs.
- Raw rows: /SSD/actquant_rloop/E-0091/raw5/{dense,hybrid}/<arm>.jsonl. The runs are resumable: finished ids are skipped.
- Dense: engine85 unchanged, continuous batching, B <= 24, memory cap 88 GiB.
- Hybrid: E-0090 arm code, HF generate, batch 4 (A) / 16 (B). A batch that runs out of memory is split and retried.

## Milestones
- [x] code written: code/prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py, plan5.py, lane5.sh,
      launch.sh (rev 5), smoke5.sh, finalize.sh (rev 5)
- [x] sanity (CPU): the official scorers on known answers over every cell item of both models pass 1910 / 1910
      (results/smoke/sanity5.json).
  - html: the reference gives F1 1. The first half of the rows gives recall = h/n plus duplicates; the halves are 1 / 0 plus
    duplicates. Empty output gives 0.
  - countdown: the reference gives accuracy 1 and partial 1. The reference cut at 50% gives accuracy 0 and partial in (0, 1). A wrong
    solution gives 0. An unsafe solution text gives 0 without calling eval.
- [x] known-answer contrast through finalize5 (results/smoke/known5.json):
  - cell B gap +0.600 (expected +0.600), finish gap +0.300 (expected +0.300), n 10 (expected 10)
  - cell A gap 0.000 (expected 0.000)
  - pilot rows (arm wrong) stay out of the gap
- [x] GPU smoke (2 items per cell x arm, cap 768; details results/smoke/smoke.md)
  - Runs: hybrid `E-0091-r5-smoke-h-g5`; dense `E-0091-r5-smoke-g5` (discarded: NaN, see headline); dense re-smoke `E-0091-r5-smoke2-g6`
    after the fix.
  - 32 rows through finalize5. `score.py --results results/smoke`: lock_ok true. Its only problem is "no predictions block": this
    prereg is a measurement.
- [x] launched 11:10 UTC: `E-0091-r5-g6` (GPU 6), `E-0091-r5-g5` (GPU 5, waits for E-0093's job to end and the GPU to empty)
- [ ] timing -> plan.json (n) -> rest -> finalize.done
- Code hash (final; smoke and launch ran on it, except where noted in smoke.md):
  `57d220f2d3497b880580ee030baf17d0a1b08165b4807dc39a04ffc574a1271e`

## How to continue (next call)
- **Progress.**
  - `tail results/logs/E-0091-r5-g{5,6}.log`. Lines starting `[lane gN]` mark unit start / end.
  - `/SSD/actquant_rloop/E-0091/raw5/q_{timing,rest}.claimed` list the claimed units.
  - `results/plan.md` holds the n arithmetic once timing is done.
  - Each lane appends its end line to jobs.jsonl.
- **Hard bounds.**
  - Each timing unit has a 3,600 s timeout.
  - The barrier waits at most 4 h.
  - Each rest unit has its own timeout from plan.json (1.5 x projected + 900 s).
- **When both lanes have ended**, finalize.sh has already run (the last lane calls it). If `results/finalize.done` exists, the
  following are complete:
  - results/per_unit.jsonl, outputs.jsonl, metrics.json, tables.md
  - verdict.json (score.py)
  - If finalize.done is missing, results/finalize.out says which arm units are incomplete (for example a timed-out unit). Re-running
    `bash code/finalize.sh` is safe.
- **Still to add at close:**
  - the E-0089 (MATH, dense) and E-0090 (hybrid) arm orderings next to this run's orderings per cell (tables.md "Ordering" lines)
  - the "Breakdown and outputs" section (types, examples with signals) from tables.md / outputs.jsonl
- **To stop.** Kill the lane's bash pid (jobs.jsonl `submitted`) and its python child by exact pid.

## Deviations from the prereg
- **Dense runner zeroes engine85's K / V buffers after each allocation.** This is not a change of the arm's arithmetic. Without it,
  the second allocation in a process returns NaN logits; see the headline.
- **The timing items (pilot) run at batch 8.** The rest runs at dense B <= 24 and hybrid batch 16 (cell B) / 4 (cell A). The plan's
  projection uses the batch-8 seconds per item, so it is conservative.
- **The `used` GPU-h in plan5 counts the GPU-5 lane from its launch time**, including its wait for E-0093. This makes it conservative.
- **Countdown "trace" is defined by content** (`Initial number set` or `|- Try` lines). The '# Search Procedure' header is often
  omitted. The official partial_accuracy still needs the header (official code).
- Countdown scorer guard: the official validator calls `eval()` on the model's equation text. A <Solution> block with any
  character other than digits, `+ - * / = . ( )` and whitespace, or with `**`, is scored 0 without calling eval. On such text the
  official code would either crash (NameError) or compute a power. These items are counted as `unsafe_solution_text`.
- Cell A bin edges are 16000 / 24000 (not 16384), to match the prereg's item counts.

## Calls
- 2026-12-10 exec_1: fetched LongProc and BABILong; inventory; runners and scorers of the set-aside design; partial co-located
  smoke. Files: experiments/E-0091/{code/*, results/prep/*, results/items/info.json, results/smoke/*, results/logs/E-0091-smoke-*.log,
  jobs.jsonl, report.md}; outside: /SSD/huggingface/datasets/E-0091/, /SSD/actquant_rloop/E-0091/{items, raw_smoke}.
- 2026-12-10 exec_p1: tokenizer-only probe p1. Files: code/p1.py, code/p1_report.py, results/probes/*.
- 2026-12-10 exec_2: revision 5 build (cells A / B, seeded order, cap rules, plan rule); CPU sanity and known-answer contrast; GPU
  smoke (NaN found, fixed, re-smoked); launched the 2 lanes.
  - Files changed inside the experiment: code/{prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py,
    plan5.py, lane5.sh, launch.sh (replaced), smoke5.sh, finalize.sh (replaced)}; results/items/r5_info.json;
    results/smoke/{smoke.md, sanity5.json, known5.json, per_unit.jsonl, outputs.jsonl, metrics.json, score_smoke.out, r5/*};
    results/logs/E-0091-r5-*.log; jobs.jsonl; report.md.
  - Outside it: /SSD/actquant_rloop/E-0091/{items/r5_*.json, raw5_smoke, raw5_smoke2, raw5_smoke_comb (symlinks), raw5 (full run)}.
  - Nothing outside the experiment's own folders was changed.

## Breakdown and outputs
(after the run)

## Problems / what a fix round needs
- **GPU 5 is shared with E-0093.** My first smoke ran alongside its 3 jobs and was about 4x slower. The GPU-5 lane waits until the
  GPU is empty. If E-0093 keeps GPU 5 for more than 3 h, the lane gives up (exit 3), and GPU 6 does all units after the barrier's
  4 h wait. The plan still holds.
- **A launch slip, recorded in jobs.jsonl.** The first smoke call was given GPU 5 for both models, so 2 jobs got the same run id
  `E-0091-r5-smoke-g5`. I stopped the hybrid one within 10 s by exact pids (527617, 527622, 527623; a note line is in jobs.jsonl)
  and relaunched it as `E-0091-r5-smoke-h-g5`. smoke5.sh now uses distinct ids.

## Cleanup
- **Deleted:**
  - scratchpad test folders (plan / queue dry runs)
  - code/__pycache__ (byte-compile output, a few KB)
- **Left on purpose:**
  - /SSD/actquant_rloop/E-0091/items/r5_*.json (inputs of the running jobs)
  - raw5 (the running jobs write there)
  - raw5_smoke (hybrid smoke rows are cited; the discarded NaN dense rows are kept as evidence for smoke.md, < 1 MB)
  - raw5_smoke2 (cited)
  - raw5_smoke_comb (symlinks)
- **Left, PI to decide:**
  - /SSD/actquant_rloop/E-0091/items/{dense,hybrid,smoke_*}.json (the set-aside design's items, about 79 MB, made by exec_1;
    nothing in revision 5 reads them)
  - /SSD/actquant_rloop/E-0091/raw_smoke (exec_1's, 192 KB, cited by its calls)
- The stopped smoke processes are defunct entries: PID 1 does not reap them, and they hold no GPU memory.

## Calls (p3 addendum)
- 2026-12-10, exec p3 (CPU only, 0 GPU-h): task-set length probe. Wrote results/probes/p3_tasks.md and p3_stats3.json, code/p3_dl.py, p3_stats.py, p3_stats2.py, p3_stats3.py. No file outside experiments/E-0091 changed. report.md otherwise untouched (status unchanged).
- p3 cleanup: deleted /SSD/actquant_rloop/E-0091/p3dl (about 0.96 GB of downloads). Left: nothing from p3.

## Call 2026-12-10 (exec_4, fix round 7)
- Cause of the rev 6 rest failure: run91d.py read results/plan.json, plan6.py wrote results/plan6.json. Fixed (run91d.py line 23).
- Engines: the 8 timing items per cell stay a separate pilot on engine93 (raw6/dense/timing.jsonl and the rows with engine "e93" and order < 8). The rest of w4kv4 and w4kv2 runs on engine93s (rows labelled engine "e93s"). **fp16 rest stays on engine93 'fp'**: engine93s is packed-only (asserts mode == 'packed'), so it cannot run the BF16 KV arm. n per cell is unchanged from results/plan6.json (A 16, B 72 per arm; plan6.json was projected at the slower engine, 12.52 GPU-h; engine93s should need less).
- Smoke on engine93s: results/smoke/smoke.md (fix round 7 section), job E-0091-r7-smoke-g5, rc 0. Code hash f2639586433ca9a2.
- Launched (after the smoke): E-0091-r7-g4 (GPU 4) and E-0091-r7-g5 (GPU 5), code/lane7.sh, B up to 72, mem 88 GiB; raw rows -> /SSD/actquant_rloop/E-0091/raw6/dense/{arm}.jsonl. Units claimed from queue rest7 (w4kv4, w4kv2, then fp16). status: running. GPU 4 was taken by an E-0095 smoke for a few minutes during this call, so I started the lanes only when it showed 0 MiB.
- Knap / grid arms: not launched (Q-030, wait for E-0094's packed T1 picks). Hybrid arms: not launched (wait for E-0093 step 8 PASS). No finalize yet.
- Files changed: code/run91d.py; new code/smoke7.sh, code/lane7.sh; results/smoke/smoke.md, report.md, jobs.jsonl (via job.sh).
- Cleanup: nothing deleted. Left: raw7_smoke (cited by smoke.md, < 1 MB), raw6 (in use).

## Call 2026-12-10 (exec_5, fix round 8: CUDA OOM in dense cell B)
- **Cause.** engine93s allocates whole 32-row slices (`alloc` pads B up to a multiple of MF). run91d.py sized B = 72 from a per-token KV formula, so the engine really held 96 rows. Measured buffers (probe8.py, bytes per row of engine93s.alloc): w4kv2 351 MiB/row at Tmax 15.5k (96 rows = 33.7 GiB), w4kv4 630 MiB (19.7 GiB per 32). The run still reached 87.9 GiB allocated at step 8500, so the transient workspace was at least 38.9 GiB. I did not find its source; I could not profile it, because GPU 5 was occupied by E-0095 for most of the call. **Lane g4's w4kv4 unit died the same way** (rc 1, cell B 20 of 72 rows done); the brief only named g5.
- **Fix (code/run91d.py).** `fit_B`: allocates one unit, reads the real bytes per row, and counts padded rows. Packed arms: weights + 2.5 x buffers + 4 GiB must fit under cap - 6 GiB (the 2.5 comes from the OOM above and the rest-cell-A peaks, which were +0.5 x buffers). fp arm: the old rule (1.3 x buffers + 10 GiB). If an OOM still happens: free, halve B (in slices), skip the finished item ids and continue the cell (batch invariance: same tokens). Log lines `[e91] fit_B ...` and `cell X B=..`.
- **Chosen B.** w4kv2 cell B: B = 64 (padded 64, buffers 37.2 GiB incl. weights). Smoke (E-0091-r8-smoke-g5, w4kv4 + w4kv2, rc 0, raw8_smoke): B = 32 on both cells, no error. The smoke is a fit_B / OOM-path check only; the OOM-retry branch has not been exercised.
- **Resumed.** E-0091-r8-g5 (GPU 5, code/lane8.sh): w4kv2 cell B (14 of 72 rows were done, 58 remain), then w4kv4 cell B (20 done, 52 remain), reading and appending to raw6/dense/{arm}.jsonl; finished ids are skipped. Launched 14:51 UTC. Status: running. Estimated 1-2 GPU-h (cap 6).
- **Lane g4**: its last unit (fp16, B 13 in A, then ~21 in B by the old formula in the already-running process) is untouched; no unit is left in queue rest7. The old formula for fp16 cell B (exact BF16 rows) leaves 10 GiB + 30 % margin; it has no OOM-retry. If it dies, rerun `lane8.sh` with fp16 (the fixed code applies).
- **GPU 5 co-location.** E-0095 jobs (run95d.py) used GPU 5 three times during this call (27 GB, 15 GB). My probe8 and smoke8 ran while it was occupied (my smoke timings are not clean); I launched the real lane only when it showed 0 MiB. If E-0095 takes GPU 5 again during the lane, both can run out of memory.
- Files changed: code/run91d.py; new code/probe8.py, smoke8.sh, lane8.sh; report.md, jobs.jsonl (via job.sh). Nothing outside E-0091.
- Cleanup: deleted code/__pycache__. Left: raw8_smoke (cited), raw6 (in use). No finalize yet.

## Call 2026-12-10 (exec_6, dense uniform rows)
- Diagnosed the r7-g4 rc 1 (w4kv4 OOM, later resumed by r8); checked the three dense uniform arms for missing / partial units (none); ran finalize5 on raw6 into results/dense_rows/ (3 x 104 rows); wrote code/dense_rows.py and results/dense_rows/dense_rows.md; added the "Dense uniform rows" section; status partial. No GPU used.
- Files changed: report.md; new code/dense_rows.py, results/dense_rows.out, results/dense_rows/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, dense_rows.md}. results/finalize.done and verdict.json NOT written (knap / grid / hybrid pending). Nothing outside E-0091.
- Cleanup: nothing created to delete (no __pycache__ besides the existing); left raw6 and raw*_smoke (cited / in use).

## Call 2026-12-10 (exec_8, hybrid FP arm)
- Smoke (B 1 vs 2 identical), then two lanes on GPUs 0 and 2 for the hybrid FP arm; section "Hybrid FP arm" above. Files changed in E-0091: report.md, jobs.jsonl, new code/{run91hf.py, lane10.sh, smoke10.sh, hybrid_fp_rows.py}, results/hybrid_fp/{per_item.jsonl, outputs.jsonl, hybrid_fp.md}, results/logs/E-0091-{r10-smoke-g0,h10-fp-g0,h10-fp-g2}.log. Outside: /SSD/actquant_rloop/E-0091/{raw10, raw10_smoke}. Nothing else changed. Cleanup: GPU lock dirs gpu0.lock / gpu2.lock removed; no processes left; raw10 (15 MB) and raw10_smoke (64 KB) kept (cited).

## Hybrid W4 arms: fix round (exec_11, 2026-12-10)
- **Fault:** `run91hq.py` built `W4Swap(..., keep_fake=False)` and then called `sw.check()`, which reads `s.fake[n]` -> KeyError 'model.layers.0.linear_attn.in_proj_qkv'. **Fix (one line, E-0093 untouched):** `keep_fake=True; wck = sw.check(); sw.drop_fake()` (drop_fake sets packed, empties the fake dict, empty_cache).
- **Smoke (4 items, cap 64, B 1 vs B 2), `results/smoke/smoke_hq_{kv2p,kv3,kv4}.md`:** expected 4/4 identical tokens and margins, tolerance 0; actual 4/4 for all three arms, no non-finite margins. W4 weight check (packed dequant vs fake awqclipstd, bitwise): n=200 linears, 0 differ, 0 values differ. Peaks 9.5-15.1 GiB.
- **Full runs:** `lane11.sh` (resumable, own jobs.jsonl lines) relaunched with one GPU each: kv2p GPU 5 (pid 686250), kv3 GPU 6 (686251), kv4 GPU 7 (686252); logs `results/logs/E-0091-h11-<arm>.log`, rows `/SSD/actquant_rloop/E-0091/raw11/hybrid/<arm>.jsonl`. At hand-over cell A (20 items) was finished for all three arms (227-323 s each); cell B (80 items, cap 9216) still running; I did not wait for it (rule: nothing longer than ~20 min in the foreground).
- **Partial look (cell A only, n=20, not a result):** score kv2p 0.244 / kv3 0.379 / kv4 0.384 vs FP 0.418 on the same ids; capped 0.35 / 0.10 / 0.10. Rows script check was run on these partial rows only and its output deleted.
- **Rows script ready:** `python code/hybrid_q_rows.py` (needs all rows; `--partial` for a look) writes `results/hybrid_q/{per_item.jsonl, outputs.jsonl, hybrid_q.md}`: per arm and cell score, paired FP-minus-arm (mean, SE, worse/equal/better), capped, failure types, margin/entropy, one loss and one win each. Tested on partial rows.
- **Next call:** when the three `E-0091-h11-*` end lines (status done) are in jobs.jsonl: run it, paste its tables here. If an arm failed, `bash code/lane11.sh <arm> <gpu>` resumes. Code hash b68ce2c46cb1e353.
- **Call 2026-12-10 exec_11:** edited code/run91hq.py (one line), added code/hybrid_q_rows.py, edited jobs.jsonl (submitted lines), report.md, logs results/logs/E-0091-h11-*.log, results/smoke/smoke_hq_*.md. Nothing outside E-0091.
- **Cleanup:** removed the partial results/hybrid_q and __pycache__; kept the lane GPU locks results/logs/gpu{5,6,7}.lock (lanes running; each removes its own) and raw11 / raw11/smoke (in use / cited).

## Hybrid W4 arms: results (exec_12, 2026-12-10; 0 GPU-h; all 3 lanes rc 0; code/hybrid_q_rows.py, full tables results/hybrid_q/hybrid_q.md, per-item results/hybrid_q/{per_item,outputs}.jsonl)
Qwen3.5-4B, packed W4 awqclipstd + packed KIVI/Hadamard KV, FP32 GDN state (kv2p: state under PACE48), greedy, non-thinking, caps A 3072 / B 9216. Rows: 100 per arm (A 20, B 80 = pilot 8 + main per cell), 0 missing. FP rows from raw10 (same ids). The arm named kv2 in the prereg is lane `kv2p` (W4+KV2+PACE48); `kv3` (W4+KV3) is an extra arm, outside the prereg's list (kept in this table, not in finalize / verdict).

| arm | cell | n | score | FP (same ids) | FP − arm (mean ± SE) | arm worse / equal / better | capped | mean gen tok | max |
|---|---|---|---|---|---|---|---|---|---|
| W4+KV2+PACE48 | A | 20 | 0.244 | 0.418 | +0.174 ± 0.080 | 11 / 6 / 3 | 0.350 | 2387 | 3072 |
| W4+KV2+PACE48 | B | 80 | 0.188 | 0.525 | +0.338 ± 0.059 | 29 / 49 / 2 | 0.800 | 8363 | 9216 |
| W4+KV3 (extra) | A | 20 | 0.379 | 0.418 | +0.040 ± 0.077 | 8 / 9 / 3 | 0.100 | 1768 | 3072 |
| W4+KV3 (extra) | B | 80 | 0.263 | 0.525 | +0.263 ± 0.073 | 30 / 41 / 9 | 0.700 | 8157 | 9216 |
| W4+KV4 | A | 20 | 0.384 | 0.418 | +0.034 ± 0.067 | 9 / 9 / 2 | 0.100 | 1786 | 3072 |
| W4+KV4 | B | 80 | 0.237 | 0.525 | +0.287 ± 0.076 | 33 / 37 / 10 | 0.688 | 8130 | 9216 |

Main split only (finalize5, 95% bootstrap; A by website, B by item), FP − arm: A W4+KV4 +0.044 [−0.200, 0.254] (n 12), A W4+KV2+PACE48 +0.122 [−0.034, 0.317]; B W4+KV4 +0.250 [0.083, 0.403] (n 72), B W4+KV2+PACE48 +0.333 [0.208, 0.458]. Ordering A: fp 0.407 > w4kv4 0.362 > w4kv2pace 0.284; B: fp 0.514 > w4kv4 0.264 > w4kv2pace 0.181. Cell A has n = 12 main items in 6 websites: intervals are wide.

**Memory (GiB, per arm; layout from the allocation, measured = peak allocated in the cell run):** weights 1.79 packed W4 + 1.19 other; KV allocation at the run's Tmax: KV2 5.12, KV3 6.81, KV4 8.50 (Tmax 27136, A cell batch 20); state fp32 1.55, at PACE48 codec bytes 0.31 (Q-037). Layout total: KV2+PACE48 8.42 (9.66 with the state held in fp32), KV3 11.35, KV4 13.03. Measured peak: KV2+PACE48 A 12.52 / B 19.79; KV3 A 17.09 / B 24.30; KV4 A 18.77 / B 27.99. Measured is larger than layout (workspace, B 64 slices; PACE48 is a fake codec per row, state still held fp32 in the run). Time per cell (s): KV2p A 432 / B 3893; KV3 323 / 2391; KV4 227 / 1950.

**Failure split (counts, cell A / cell B):** W4+KV2+PACE48 A: wrong_rows 11, capped_loop 4, capped 3, parse_fail 1, missing_rows 1; B: capped 30, capped_loop 30 (+1 solved), capped_solved 3, correct_trace 10, unsafe_solution_text 5, correct_no_trace 1. W4+KV3 A: wrong_rows 15, missing_rows 2, capped 1, capped_loop 1, parse_fail 1; B: capped 31, capped_loop 25, correct_trace 21, unsafe_solution_text 3. W4+KV4 A: wrong_rows 16, missing_rows 2, capped 1, capped_loop 1; B: capped 31, capped_loop 24, correct_trace 19, unsafe_solution_text 4, wrong_trace 2. FP B (main) for comparison: capped 37 of 72 (51%). Capped share B: KV2p 80%, KV3 70%, KV4 69%, FP ≈ 49-51%: most of the B loss is runs that hit the 9216 cap (looping or long traces), not wrong finished answers (finished-wrong ≤ 6 per arm). First-token margin B: KV2p 1.31, KV3 0.26, KV4 0.26; per-token margin B 9.9 (KV2p) vs 11.8 (KV3/KV4); mean entropy B 0.093 (KV2p) vs 0.025-0.029. Cell A length bin: the only length bins are the two cells (A ≈ 2k-row tables, B ≈ countdown traces to 9216); no finer bin is in these rows.

**Examples (full text heads in hybrid_q.md):** W4+KV2p B loss `B|193` (FP 1.000): capped at 9216, repeats "Try 49 − 35 = 14 … New set: [14, 18]" search steps, first margin 0.88. KV2p B win `B|28` (FP 1.000): correct without a search trace, 1907 tokens, mean entropy 0.196. KV4 B loss `B|193`: capped 9216/9216, branch-evaluation loop, first margin 0.0; KV4 B win `B|28`: correct_trace, 2271 tokens. KV3 A win `A|W80_2k_1` (FP 0.000): 0.993, missing_rows, 1796 tokens; KV4 same item 0.993. A loss `A|W233_2k_1_filtered` (FP 0.000) wrong_rows in all three arms (an item FP also fails). Where the arm beats FP (A: 3 / 3 / 2 items, B: 2 / 9 / 10) the gain is a single item swing (FP failed that item), not a pattern.
**Where claims fail:** cell A has n = 20 (12 main): A gaps for KV3 / KV4 (+0.04) are inside ±1 SE; only the B gaps and the KV2p A gap exceed 2 SE. Weight check on all three arms: 200 linears, 0 differ.

## Finalize (exec_12, 2026-12-10)
- **Which picks the dense knap / grid arms use:** the prereg (Design line 22, rev 6 "run as frozen") refers to the **frozen E-0085 picks** (knap 5.155 = E-0062 knap7, grid = E-0023 grid344), run as engine93sp3 rows (raw9; memory 5.535e9 / 5.533e9 bytes). E-0094's T1 picks (results/picks/T1_*.json, sp3 rule) are not the prereg's arms; no new picks were run in this call.
- **Arms complete (every id of order < 8 + n per cell):** dense fp16 / w4kv4 / w4kv2 (raw6), knap5.155 / grid5.155 (raw9), hybrid fp (raw10), W4+KV4 (raw11 kv4), W4+KV2+PACE48 (raw11 kv2p). Dense 104 ids (A 24, B 80) per arm, hybrid 100.
- **Chain:** `bash code/finalize.sh` (rewritten: links the raw files into /SSD/actquant_rloop/E-0091/raw_final, finalize5 → results/{per_unit,outputs}.jsonl, metrics.json, tables.md; completeness check; results/finalize.done lists 11 run ids; score.py → verdict.json). Two code fixes: `finalize5.py` line 17 hybrid arm names now `w4kv4`, `w4kv2pace` (the rows' own arm names; before, the hybrid arms were missing from the paired table); finalize.sh prefixes the unit id with the model (the same item id exists in dense and hybrid; score.py flagged "units in more than one split").
- **verdict.json:** `verdict: none`, problems: "no predictions block with rows in prereg.md" — the prereg is a measurement with no win / kill predictions, so there is no verdict row to compute. Tables for the PI: results/tables.md (per model x cell x arm x split; paired FP − arm; orderings; largest-loss examples), results/dense_knap_grid/knap_grid_rows.md, results/hybrid_q/hybrid_q.md.
- **Dense paired summary (main, from tables.md):** A FP − arm: w4kv4 +0.015, w4kv2 +0.249 [0.138, 0.396], knap +0.250 [0.117, 0.439], grid +0.205 [0.076, 0.377]; B: w4kv4 +0.139 [0.000, 0.264], w4kv2 +0.417, knap +0.472, grid +0.458. Knap B finish 0.958 with median tokens arm/FP 0.004 (it stops almost at once; score 0.000), which is a failure type, not a gain.
- **Call 2026-12-10 exec_12:** ran code/hybrid_q_rows.py (results/hybrid_q.out, results/hybrid_q/*), rewrote code/finalize.sh, edited code/finalize5.py (line 17), ran finalize + score (results/{per_unit,outputs}.jsonl, metrics.json, tables.md, finalize.done, finalize.out, score.out, verdict.json), edited report.md. Nothing outside E-0091. The brief's rule text names E-0086; I followed "This call" (E-0091). Code hash: `find code -type f | sort | xargs sha256sum | sha256sum` = 5fbba92a918f9098.
- **Cleanup:** deleted code/__pycache__, scratch copy in the session scratchpad, /SSD/actquant_rloop/E-0091/raw_final (symlinks, recreated by finalize.sh). Left on purpose: raw6 / raw9 / raw10 / raw11 (cited rows), smoke dirs (cited). No processes running.
