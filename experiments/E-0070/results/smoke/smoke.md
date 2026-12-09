# E-0070 smoke

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0070), current and the one the
smoke check (aggregate + score.py) ran on: `f0e4aede186acb77877d663ea71b6ffefde0b65d48472540c23483b128d89e51`.
The smoke GPU jobs ran with launch code_rev `1777776482f2eb5f`. Between that and f0e4aede… only these changed:
aggregate.py (it merges the main / w processes), launch.sh, finalize.sh, smoke_check.sh and repro69.py. run70.py is
unchanged since the smoke launch.

Runs (all GPU 3, rc 0): E-0070-smoke-{4b,2b}-{main,w}.
- Units: the 2 dev documents devpg-111137 and devpg-117493. These are pile-val "Gutenberg (PG-19)" documents, outside the
  frame, not E-0069 documents, and their text prefix is in no PG-19 test / validation book.
- Production horizon: D = 5376, S = 6400 decode steps, batch 2.
- No-op splices on (256 steps each). wpert uses the calibrated layer-0 W3 weights.

## Sanity (results/sanity/*.json, results/smoke/metrics.json "sanity")
| check | expected | actual | tolerance |
|---|---|---|---|
| no-op splice, fp snapshot + own KV rows (4B / 2B, 2 docs, 256 steps) | identical NLL | identical, max abs diff 0.0 / 0.0 | exact |
| no-op splice, released pert snapshot + own rows (4B / 2B) | identical NLL | identical, 0.0 / 0.0 | exact |
| fp vs fp: fp of the 'main' process vs fp of the 'w' process (4B / 2B, 6400 steps) | identical | identical (NLL and argmax) | exact |
| pert excess at decode step 0 (reads the FP prefill state) | 0 | 0.0 (4B), 0.0 (2B) | exact |
| splice streams NaN before T_r | all NaN | True | exact |
| E-0069 reproduction: 2B, its 64 dev documents, D = 1024, [256, 1024) excess (results/sanity/repro69.json) | E-0069 pert 0.023553 (SE 0.00287), kvswap 0.007912 (0.00143), recip 0.013060 (0.00221) | 0.023553, 0.007912, 0.013060 (diff 0.0; per-step NLL arrays bit-identical to E-0069 raw, fp too) | within SE |
| E-0069 reproduction no-op splices (32 docs, 256 steps) | identical | identical (0.0) | exact |
| run70.rtn == E-0064 arms.quant/deq, 4 bit (results/sanity/sanity.json) | bit-identical | True | exact |
| 4B layer-0 W3 (awqgptq61 --layers 1) vs layer 0 of E-0068's full W3 run | bit-identical | all 6 linears equal (max abs diff 0.0) | exact |
| label unit tests (results/sanity/test_labels.json: 11 label tables + 7 claim tables: WIN, KILL, KILL with negative T, HOLD x4) | all pass | 18/18 pass | exact |

## Known-answer contrast (results/smoke/known_answer.json; code/known_answer.py through code/aggregate.py)
Synthetic 4B streams: 40 docs per source, h = 59.5, S = 6400. The excess is planted in W20_40 with per-doc noise
demeaned within source. The registered formulas are T = mean E_pert, R = T − mean E_kvswap,
F_rm = 1 − mean E_kvswap / T and F_car = mean E_recip / T.

| case | planted (pert, kvswap, recip) | expected T / R / F_rm / F_car | actual (pg19; freelaw) | expected → actual verdict, flags |
|---|---|---|---|---|
| A | +0.010, +0.003, +0.007 both sources | 0.010 / 0.007 / 0.70 / 0.70 | 0.0100 / 0.0070 / 0.7000 / 0.7000; same | WIN → WIN; win 1, kill 0 |
| B | +0.001, +0.0005, +0.0005 | 0.001 / 0.0005 / 0.50 / 0.50 | 0.0010 / 0.0005 / 0.5000 / 0.5000; same | KILL (NO-PRICE, T hi < tau) → KILL; win 0, kill 1 |
| C | pg19 as A; freelaw −0.001, −0.0005, +0.0005 | freelaw −0.001 / −0.0005 / 0.50 / −0.50 | freelaw −0.0010 / −0.0005 / 0.5000 / −0.5000, carrier none (T lo ≤ 0) | HOLD → HOLD; 0, 0 |

All three pass (tolerance 1e-4 absolute on T / R, 1e-2 on the ratios).

## Production scorer on the smoke
`python scripts/score.py experiments/E-0070 --results results/smoke` (results/smoke/score_out.json):
- verdict hold, problems [], lock_ok true.
- The win row verdict_win_flag (group all) has value 0.0, status not met, n 2.
- The kill row verdict_kill_flag has value 0.0, status not met, n 2.
- The per-level table (model 4b: n 2; source dev_pile_gutenberg: n 2) is filled.
- Notes: "all units have the same value". This is by design: the flag is the claim's verdict, written on every 4B
  document.
- The smoke's claim is HOLD with reason "a registered source is missing": the dev documents are from neither
  registered source.

## Smoke readings (n = 2 dev documents, NOT results)
- 4B (h = 59.5): pert E in W20_40 [1190, 2380) is +0.0055; kvswap removes 1.38; recip carries 0.51.
  - In W5_10: T = +0.018, F_rm 0.91, F_car 0.97.
  - wpert: T in W20_40 is +0.0001; it is −0.0023 in W2_5.
- 2B (h = 124): pert E in W20_40 [2480, 4960) is +0.0063, F_rm 0.72, F_car 0.58. wpert: −0.0004.
- wpert's step-0 excess is not 0 (4B 0.014, 2B 0.063). This is expected: the W3 linears act on step 0 directly.
- Cost: batch 2, four processes sharing GPU 3. ms per document-step:
  - 4B: fp 42.7, pert 36.7, splices 17–23.
  - 2B: fp 26.4, splices 21.
  - Peak memory: 10.1 GB (4B) and 4.7 GB (2B) per process.
