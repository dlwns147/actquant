# E-0078 smoke (code hash 4c888ce778b0a02a)
| check | expected | actual | tolerance |
|---|---|---|---|
| prog vs static KV4 through call T_s (tokens, margins, all K/V) | identical | identical | 0 |
| cache after the shrink vs fresh KV2 of the captured pre-quantization values | equal | 5,000 of 12,582,912 entries differ (0.040%) | float ties only |
| - where the mismatches sit | on a KV2 rounding threshold | median distance 5e-7 KV4 steps from a threshold in every layer, K and V (K maxima above 1e-6 are my diagnostic ignoring the pad mask) | 1e-6 |
| BF16 window untouched by the shrink | yes | yes | 0 |
| groups completed after the shrink | <= 4 values | max 4 | 0 |
| packed KV bytes vs formula, 7 measurements | equal | equal | 0 B |
| known-answer contrast [1,1,0,1] - [0,1,0,0] | +0.5 | +0.5 | 0 |

Why Q2(Q4(x)) = Q2(x): the group min / max survive KV4, so the KV2 grid is every 5th KV4 level and their thresholds coincide.
Production runner: 2 MATH TRAIN problems x 3 arms, cap 1536, T_s 300 (smoke only), through analysis78.py. score.py: lock_ok, verdict
"none", one problem "no predictions block" (feasibility prereg has no win / kill rows).
