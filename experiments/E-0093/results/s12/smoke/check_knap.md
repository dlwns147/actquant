### check93sp3 knap5.155 ntok 160: PASS
| check | expected | actual | ok |
|---|---|---|---|
| masks fake == packed | True | True | True |
| masks == old rule (prompts > R) | True | True | True |
| K stored max |packed - fake| (exact fraction min, float32 mean) | 0.0 (tol 0) | (0.0, 1.0) | True |
| V stored max |packed - fake| (exact fraction min, float32 mean) | 0.0 (tol 0) | (0.0, 0.9999999403953552) | True |
| short-prompt K / V exact min | 1.0 / 1.0 | (1.0, 1.0) | True |
| short-prompt layer-prompts pruned | > 0 | 102 | True |
| pruned channels zero in both | True | True | True |
| codes vs sp2 10-per-word layout | all equal | True (180 layer-prompts, K3 140, V3 10) | True |
| measured B/token == kvlayout sp3 | exact | 19596.0 vs 19596.0 | True |
| measured sp2 B/token == kvlayout sp2 | exact | 20260.0 vs 20260.0 | True |
| sp3 / formula | <= 1.01 | 1.00595 | True |
| B1_vs_B24 bitwise | True | True | True |
| NaN steps | 0 | 0 | True |

| test | prompt len | max gap | gap before row 128 | gap from row 128 | median | argmax agree | disagree (fake margin) |
|---|---|---|---|---|---|---|---|
| 0 | 70 | 2.500 | 0.609375 | 2.5 | 0.625 | 1.0000 | 0 ([]) |
| 1 | 86 | 2.344 | 0.67578125 | 2.34375 | 0.500 | 1.0000 | 0 ([]) |
| 2 | 118 | 1.719 | 0.5 | 1.71875 | 0.500 | 0.9812 | 3 ([0.0, 0.0, 0.0]) |
| 3 | 348 | 1.750 | None | 1.75 | 0.500 | 0.9812 | 3 ([0.5, 0.25, 0.0]) |
| 4 | 929 | 1.500 | None | 1.5 | 0.438 | 0.9688 | 5 ([0.0, 0.0, 0.0, 0.25, 0.25]) |
| 5 | 1350 | 2.062 | None | 2.0625 | 0.500 | 0.9812 | 3 ([0.0, 0.0, 0.0]) |
| 6 | 2287 | 3.750 | None | 3.75 | 0.609 | 0.9812 | 3 ([0.0, 0.0, 0.0]) |
| 7 | 3070 | 2.469 | None | 2.46875 | 0.312 | 0.9875 | 2 ([0.0, 0.0]) |
