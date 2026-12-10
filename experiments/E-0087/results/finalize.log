## Main table (cap 32K; gap = FP - KV2 in points, paired bootstrap 95%, FP only / KV2 only)

| model | bench | n | FP acc | KV2 acc | gap at cap | gap at half cap | FP / KV2 cap rate 16K | FP / KV2 cap rate 32K | median tokens FP / KV2 | s/item FP / KV2 | items for +-5 pt | GPU-h per arm | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | math | 40 | 87.5 | 55.0 | +32.5 [+17.5, +47.5] 13/0 | +20.0 [+7.5, +32.5] 8/0 | 32% / 52% | 12% / 42% | 11311 / 22435 | 66 / 75 | 346 | 7.2 | COSTLY |
| hybrid | gpqa | 40 | 57.5 | 20.0 | +37.5 [+22.5, +52.5] 15/0 | +17.5 [+7.5, +30.0] 7/0 | 75% / 92% | 40% / 75% | 26370 / 32768 | 68 / 77 | 370 | 7.9 | CAPPED |
| hybrid | aime | 30 | 43.3 | 10.0 | +33.3 [+16.7, +50.0] 10/0 | +10.0 [+0.0, +20.0] 3/0 | 90% / 100% | 57% / 90% | 32768 / 32768 | 69 / 78 | 354 | 7.6 | CAPPED |
| dense | math | 40 | 97.5 | 92.5 | +5.0 [+0.0, +12.5] 2/0 | +5.0 [-5.0, +15.0] 3/1 | 2% / 8% | 0% / 5% | 4540 / 5110 | 23 / 37 | 75 | 0.8 | TOO EASY |
| dense | gpqa | 40 | 57.5 | 52.5 | +5.0 [-12.5, +22.5] 7/5 | +10.0 [-7.5, +27.5] 9/5 | 8% / 12% | 0% / 5% | 9722 / 9124 | 37 / 57 | 469 | 7.4 | COSTLY |
| dense | aime | 30 | 73.3 | 60.0 | +13.3 [-3.3, +30.0] 6/2 | +13.3 [+0.0, +30.0] 5/1 | 37% / 43% | 10% / 7% | 11602 / 15961 | 58 / 85 | 396 | 9.3 | COSTLY |

## Failure types, signals

| model | bench | arm | types | loops (repeat > .5) | finished n / acc (post-treatment) | margin median | margin < .5 | entropy | logp of sampled token |
|---|---|---|---|---|---|---|---|---|---|
| hybrid | math | fp | {'correct': 35, 'cap_open_think': 4, 'cap_after_think': 1} | 1 | 35 / 100.0 | 6.96 | 0.079 | 0.366 | -0.299 |
| hybrid | math | kv2 | {'cap_after_think': 3, 'correct': 22, 'cap_open_think': 14, 'stop_open_think': 1} | 5 | 23 / 95.7 | 6.44 | 0.076 | 0.366 | -0.292 |
| hybrid | gpqa | fp | {'correct': 23, 'cap_open_think': 15, 'wrong_answer': 1, 'cap_after_think': 1} | 0 | 24 / 95.8 | 4.45 | 0.106 | 0.526 | -0.422 |
| hybrid | gpqa | kv2 | {'correct': 8, 'cap_open_think': 28, 'stop_open_think': 2, 'cap_after_think': 2} | 11 | 10 / 80.0 | 5.32 | 0.090 | 0.460 | -0.361 |
| hybrid | aime | fp | {'correct': 13, 'cap_after_think': 1, 'cap_open_think': 16} | 0 | 13 / 100.0 | 6.09 | 0.082 | 0.378 | -0.311 |
| hybrid | aime | kv2 | {'correct': 3, 'cap_open_think': 25, 'cap_after_think': 2} | 11 | 3 / 100.0 | 6.05 | 0.076 | 0.373 | -0.294 |
| dense | math | fp | {'correct': 39, 'wrong_answer': 1} | 0 | 40 / 97.5 | 10.51 | 0.051 | 0.231 | -0.147 |
| dense | math | kv2 | {'correct': 37, 'wrong_answer': 1, 'cap_open_think': 2} | 3 | 38 / 97.4 | 8.88 | 0.055 | 0.254 | -0.159 |
| dense | gpqa | fp | {'correct': 23, 'wrong_answer': 17} | 0 | 40 / 57.5 | 5.21 | 0.081 | 0.376 | -0.229 |
| dense | gpqa | kv2 | {'wrong_answer': 17, 'correct': 21, 'cap_open_think': 2} | 2 | 38 / 55.3 | 4.98 | 0.082 | 0.391 | -0.236 |
| dense | aime | fp | {'correct': 22, 'wrong_answer': 5, 'cap_open_think': 3} | 0 | 27 / 81.5 | 9.14 | 0.055 | 0.253 | -0.160 |
| dense | aime | kv2 | {'correct': 18, 'wrong_answer': 10, 'cap_open_think': 2} | 1 | 28 / 64.3 | 8.29 | 0.058 | 0.267 | -0.167 |

## MATH by level

| model | level | arm | n | acc | cap rate | median tokens |
|---|---|---|---|---|---|---|
| hybrid | Level 3 | fp | 12 | 91.7 | 8% | 7860 |
| hybrid | Level 4 | fp | 14 | 85.7 | 14% | 11148 |
| hybrid | Level 5 | fp | 14 | 85.7 | 14% | 18806 |
| hybrid | Level 3 | kv2 | 12 | 66.7 | 33% | 14636 |
| hybrid | Level 4 | kv2 | 14 | 64.3 | 29% | 10484 |
| hybrid | Level 5 | kv2 | 14 | 35.7 | 64% | 32768 |
| dense | Level 3 | fp | 12 | 100.0 | 0% | 3710 |
| dense | Level 4 | fp | 14 | 92.9 | 0% | 3558 |
| dense | Level 5 | fp | 14 | 100.0 | 0% | 6847 |
| dense | Level 3 | kv2 | 12 | 91.7 | 8% | 4380 |
| dense | Level 4 | kv2 | 14 | 92.9 | 0% | 3675 |
| dense | Level 5 | kv2 | 14 | 92.9 | 7% | 7230 |

Notes: s/item, hybrid = batch wall / items (an HF batch runs until its longest item ends); dense = engine wall x the benchmark's token share / items. GPU-h per arm = items needed x the slower arm's s/item; a pair of arms with no discordant item uses the sd of one discordant pair. Items exist: GPQA-Diamond 198, AIME 2024 30.

SHORT: []
