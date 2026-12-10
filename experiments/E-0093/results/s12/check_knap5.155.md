### check93sp3 knap5.155 ntok 1024: PASS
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
| B1_vs_B8 bitwise | True | True | True |
| B1_vs_B24 bitwise | True | True | True |
| B1_vs_B128 bitwise | True | True | True |
| NaN steps | 0 | 0 | True |

| test | prompt len | max gap | gap before row 128 | gap from row 128 | median | argmax agree | disagree (fake margin) |
|---|---|---|---|---|---|---|---|
| 0 | 70 | 32.250 | 0.609375 | 32.25 | 1.250 | 0.9863 | 14 ([0.0, 0.0, 0.0, 0.5, 0.25]) |
| 1 | 86 | 5.008 | 0.67578125 | 5.0078125 | 0.812 | 0.9854 | 15 ([0.75, 0.0, 0.25, 0.0, 0.0]) |
| 2 | 118 | 14.348 | 0.5 | 14.34765625 | 0.812 | 0.9795 | 21 ([0.0, 0.0, 0.0, 0.5, 0.25]) |
| 3 | 348 | 14.156 | None | 14.15625 | 0.625 | 0.9805 | 20 ([0.5, 0.25, 0.0, 0.0, 0.0]) |
| 4 | 929 | 16.375 | None | 16.375 | 0.766 | 0.9873 | 13 ([0.0, 0.0, 0.0, 0.25, 0.25]) |
| 5 | 1350 | 3.203 | None | 3.203125 | 0.625 | 0.9727 | 28 ([0.0, 0.0, 0.0, 0.0, 0.0]) |
| 6 | 2287 | 15.641 | None | 15.640625 | 1.000 | 0.9873 | 13 ([0.0, 0.0, 0.0, 0.5, 0.75]) |
| 7 | 3070 | 10.875 | None | 10.875 | 0.812 | 0.9785 | 22 ([0.0, 0.0, 0.125, 0.25, 0.0]) |
