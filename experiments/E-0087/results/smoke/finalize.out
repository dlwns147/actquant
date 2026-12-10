## Main table (cap 32K; gap = FP - KV2 in points, paired bootstrap 95%, FP only / KV2 only)

| model | bench | n | FP acc | KV2 acc | gap at cap | gap at half cap | FP / KV2 cap rate 16K | FP / KV2 cap rate 32K | median tokens FP / KV2 | s/item FP / KV2 | items for +-5 pt | GPU-h per arm | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | math | 2 | 0.0 | 50.0 | -50.0 [-100.0, +0.0] 0/1 | +0.0 [+0.0, +0.0] 0/0 | 100% / 100% | 100% / 50% | 4096 / 3455 | 32 / 34 | 769 | 7.3 | CAPPED |
| hybrid | gpqa | 2 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 100% / 100% | 100% / 100% | 4096 / 4096 | 32 / 40 | 769 | 8.6 | CAPPED |
| hybrid | aime | 2 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 100% / 100% | 100% / 100% | 4096 / 4096 | 32 / 40 | 769 | 8.6 | CAPPED |
| dense | math | 2 | 50.0 | 50.0 | +0.0 [+0.0, +0.0] 0/0 | -50.0 [-100.0, +0.0] 0/1 | 100% / 50% | 50% / 50% | 3124 / 2974 | 27 / 27 | 769 | 5.8 | CAPPED |
| dense | gpqa | 2 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 100% / 100% | 100% / 100% | 4096 / 4096 | 35 / 37 | 769 | 7.9 | CAPPED |
| dense | aime | 2 | 50.0 | 0.0 | +50.0 [+0.0, +100.0] 1/0 | +0.0 [+0.0, +0.0] 0/0 | 100% / 100% | 50% / 100% | 4006 / 4096 | 34 / 37 | 769 | 7.9 | CAPPED |

## Failure types, signals

| model | bench | arm | types | loops (repeat > .5) | finished n / acc (post-treatment) | margin median | margin < .5 | entropy | logp of sampled token |
|---|---|---|---|---|---|---|---|---|---|
| hybrid | math | fp | {'cap_open_think': 2} | 0 | 0 / nan | 6.69 | 0.070 | 0.359 | -0.295 |
| hybrid | math | kv2 | {'correct': 1, 'cap_open_think': 1} | 0 | 1 / 100.0 | 6.06 | 0.074 | 0.358 | -0.291 |
| hybrid | gpqa | fp | {'cap_open_think': 2} | 0 | 0 / nan | 5.69 | 0.099 | 0.505 | -0.394 |
| hybrid | gpqa | kv2 | {'cap_open_think': 2} | 0 | 0 / nan | 4.87 | 0.104 | 0.553 | -0.431 |
| hybrid | aime | fp | {'cap_open_think': 2} | 0 | 0 / nan | 7.75 | 0.064 | 0.308 | -0.249 |
| hybrid | aime | kv2 | {'cap_open_think': 2} | 0 | 0 / nan | 5.81 | 0.077 | 0.378 | -0.305 |
| dense | math | fp | {'correct': 1, 'cap_open_think': 1} | 0 | 1 / 100.0 | 12.94 | 0.042 | 0.192 | -0.120 |
| dense | math | kv2 | {'correct': 1, 'cap_open_think': 1} | 0 | 1 / 100.0 | 10.19 | 0.050 | 0.227 | -0.145 |
| dense | gpqa | fp | {'cap_open_think': 2} | 0 | 0 / nan | 6.75 | 0.072 | 0.352 | -0.221 |
| dense | gpqa | kv2 | {'cap_open_think': 2} | 0 | 0 / nan | 6.62 | 0.075 | 0.355 | -0.216 |
| dense | aime | fp | {'correct': 1, 'cap_open_think': 1} | 0 | 1 / 100.0 | 11.19 | 0.050 | 0.232 | -0.149 |
| dense | aime | kv2 | {'cap_open_think': 2} | 0 | 0 / nan | 9.53 | 0.046 | 0.248 | -0.150 |

## MATH by level

| model | level | arm | n | acc | cap rate | median tokens |
|---|---|---|---|---|---|---|
| hybrid | Level 2 | fp | 1 | 0.0 | 100% | 4096 |
| hybrid | Level 5 | fp | 1 | 0.0 | 100% | 4096 |
| hybrid | Level 2 | kv2 | 1 | 100.0 | 0% | 2814 |
| hybrid | Level 5 | kv2 | 1 | 0.0 | 100% | 4096 |
| dense | Level 2 | fp | 1 | 100.0 | 0% | 2153 |
| dense | Level 5 | fp | 1 | 0.0 | 100% | 4096 |
| dense | Level 2 | kv2 | 1 | 100.0 | 0% | 1851 |
| dense | Level 5 | kv2 | 1 | 0.0 | 100% | 4096 |

Notes: s/item, hybrid = batch wall / items (an HF batch runs until its longest item ends); dense = engine wall x the benchmark's token share / items. GPU-h per arm = items needed x the slower arm's s/item; a pair of arms with no discordant item uses the sd of one discordant pair. Items exist: GPQA-Diamond 198, AIME 2024 30.

SHORT: []
