tags: {'G_wiki': 'DG82', 'G_math': 'P35GM', 'J_wiki': 'P35JW', 'J_math': 'P35JM', 'DG82': 'DG82', 'DW82': 'DW82'}

| arm | acc % ± SE (120 items, seeds 0-3) | cap-hit % ± SE | mean n_gen ± SE |
|---|---|---|---|
| G_wiki | 80.4 ± 3.0 | 16.2 ± 2.6 | 7945 ± 422 |
| G_math | 74.4 ± 3.2 | 21.7 ± 2.9 | 8071 ± 429 |
| J_wiki | 77.5 ± 3.2 | 19.2 ± 2.9 | 8217 ± 424 |
| J_math | 74.6 ± 3.4 | 21.5 ± 3.1 | 8376 ± 434 |
| DG82 | 80.4 ± 3.0 | 16.2 ± 2.6 | 7945 ± 422 |
| DW82 | 71.5 ± 3.3 | 24.6 ± 3.0 | 8620 ± 424 |

| paired contrast | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |
|---|---|---|---|---|
| score | wiki  = G_wiki − J_wiki | +2.9 ± 1.7 | +1.8 | -2.9 ± 1.7 | -272 ± 164 |
| score | math  = G_math − J_math | -0.2 ± 1.7 | -0.1 | +0.2 ± 1.7 | -305 ± 195 |
| corpus | Eq8 = G_math − G_wiki | -6.0 ± 1.7 | -3.6 | +5.4 ± 1.9 | +126 ± 167 |
| corpus | JSD = J_math − J_wiki | -2.9 ± 1.8 | -1.6 | +2.3 ± 1.8 | +159 ± 195 |
| anchor DG82 − DW82 | +9.0 ± 1.8 | +4.9 | -8.3 ± 1.9 | -675 ± 211 |
| J_math − DW82 (same recipe, W16-trace vs W4-trace corpus) | +3.1 ± 1.8 | +1.7 | -3.1 ± 1.8 | -244 ± 197 |
| interaction = (G−J | math) − (G−J | wiki) | -3.1 ± 2.2 | -1.4 | +3.1 ± 2.2 | -33 ± 242 |
