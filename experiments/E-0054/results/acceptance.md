| baseline | model | published | ours | n | accept interval | reproduced | note |
|---|---|---|---|---|---|---|---|
| HybridQuant GSM8K fp | 4b | 0.6 | 0.5850 | 200 | [0.532, 0.668] | True |  |
| HybridQuant GSM8K kv4 | 4b | 0.595 | 0.5800 | 200 | [0.527, 0.663] | True |  |
| HybridQuant GSM8K s8 | 4b | 0.345 | 0.3800 | 200 | [0.279, 0.411] | True |  |
| HybridQuant GSM8K s8ef = state-only S8 + error feedback, BF16 KV (the paper's state-only arm) | 4b | 0.6 | 0.6100 | 200 | [0.532, 0.668] | True |  |
| HybridQuant GSM8K joint KV4/S8 + error feedback (registered arm; the paper reports no joint GSM8K value) | 4b | - | 0.6150 | 200 | - | None | new, unscored: no published joint GSM8K value |
| HybridQuant GSM8K fp | 2b | - | 0.3250 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K kv4 | 2b | - | 0.2700 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K s8 | 2b | - | 0.1150 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K s8ef = state-only S8 + error feedback, BF16 KV (the paper's state-only arm) | 2b | - | 0.2900 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K joint KV4/S8 + error feedback (registered arm; the paper reports no joint GSM8K value) | 2b | - | 0.3200 | 200 | - | None | new, unscored: no published joint GSM8K value |
| HybridQuant NIAH 16K KV2 | 4b | 0.92 | 0.9600 | 50 | [0.845, 0.995] | True |  |
| HybridQuant NIAH 16K KV2 | 2b | - | 0.6600 | 50 | - | None | no published 2B value |
| PACE-4/8 32K PPL, LOCAL preset (int4 key buffer, 6.80 b; the paper's 6.82-b variant, NOT the 7.687 / 6.44-b cell) | 4b | - | 8.7509 | 8 | - | None | not compared to 7.687 (different configuration) |
| PACE-4/8 32K PPL, LOCAL preset (int4 key buffer, 6.80 b; the paper's 6.82-b variant, NOT the 7.687 / 6.44-b cell) | 2b | - | 10.6734 | 8 | - | None | not compared to 7.687 (different configuration) |
| PACE published cfg (BF16 control), protocol nn | 4b | 7.713 | 8.4330 | 8 | [7.559, 7.867] | False |  |
| PACE published cfg (PACE-4/8 int8 buffer, 6.44 resident b (formula)), protocol nn | 4b | 7.687 | 8.6754 | 8 | [7.533, 7.841] | False |  |
| PACE published cfg (BF16 control), protocol nojoin | 4b | 7.713 | 7.7170 | 8 | [7.559, 7.867] | True |  |
| PACE published cfg (PACE-4/8 int8 buffer, 6.44 resident b (formula)), protocol nojoin | 4b | 7.687 | 8.0164 | 8 | [7.533, 7.841] | False |  |
| PACE published cfg (local int4-key-buffer preset, 6.80 b (formula), not the 7.687 cell), protocol nojoin | 4b | - | 7.7147 | 8 | - | None | new (no published 2B value), unscored |
| PACE published cfg (BF16 control), protocol repo | 4b | 7.713 | 9.3704 | 8 | [7.559, 7.867] | False |  |
| PACE published cfg (PACE-4/8 int8 buffer, 6.44 resident b (formula)), protocol repo | 4b | 7.687 | 10.2388 | 8 | [7.533, 7.841] | False |  |
| PACE published cfg (BF16 control), protocol start0 | 4b | 7.713 | 9.1057 | 9 | [7.559, 7.867] | False |  |
| PACE published cfg (PACE-4/8 int8 buffer, 6.44 resident b (formula)), protocol start0 | 4b | 7.687 | 9.7241 | 9 | [7.533, 7.841] | False |  |
| PACE published cfg (BF16 control), protocol nojoin | 2b | - | 9.5487 | 8 | - | None | new (no published 2B value), unscored |
| PACE published cfg (PACE-4/8 int8 buffer, 6.69 resident b (formula)), protocol nojoin | 2b | - | 9.6498 | 8 | - | None | new (no published 2B value), unscored |
| PACE published cfg (BF16 control), protocol repo | 2b | - | 10.1316 | 8 | - | None | new (no published 2B value), unscored |
| PACE published cfg (PACE-4/8 int8 buffer, 6.69 resident b (formula)), protocol repo | 2b | - | 10.2171 | 8 | - | None | new (no published 2B value), unscored |
| StateQuant gga4 trace NLL vs E-0049 GGA@4 | 4b | - | 0.1660 | 50 | - | None | {"mean": 0.006819818913936615, "n": 50, "ci95": [0.005912159267812967, 0.007834928222000598]} |
| StateQuant stepquant4 trace NLL vs E-0049 GGA@4 | 4b | - | 0.1880 | 50 | - | None | {"mean": 0.028914035856723787, "n": 50, "ci95": [0.026327948927879333, 0.031485175214707846]} |
