### check93sp3 grid5.155 ntok 1024: PASS
| check | expected | actual | ok |
|---|---|---|---|
| masks fake == packed | True | True | True |
| masks == old rule (prompts > R) | True | True | True |
| K stored max |packed - fake| (exact fraction min, float32 mean) | 0.0 (tol 0) | (0.0, 1.0) | True |
| V stored max |packed - fake| (exact fraction min, float32 mean) | 0.0 (tol 0) | (0.0, 0.9999999403953552) | True |
| short-prompt K / V exact min | 1.0 / 1.0 | (1.0, 1.0) | True |
| short-prompt layer-prompts pruned | > 0 | 84 | True |
| pruned channels zero in both | True | True | True |
| codes vs sp2 10-per-word layout | all equal | True (180 layer-prompts, K3 140, V3 15) | True |
| measured B/token == kvlayout sp3 | exact | 20732.0 vs 20732.0 | True |
| measured sp2 B/token == kvlayout sp2 | exact | 21524.0 vs 21524.0 | True |
| sp3 / formula | <= 1.01 | 1.00602 | True |
| B1_vs_B8 bitwise | True | True | True |
| B1_vs_B24 bitwise | True | True | True |
| B1_vs_B128 bitwise | True | True | True |
| NaN steps | 0 | 0 | True |

| test | prompt len | max gap | gap before row 128 | gap from row 128 | median | argmax agree | disagree (fake margin) |
|---|---|---|---|---|---|---|---|
| 0 | 70 | 16.875 | 0.765625 | 16.875 | 0.750 | 0.9854 | 15 ([0.25, 0.0, 0.0, 0.0, 0.0]) |
| 1 | 86 | 7.338 | 1.03125 | 7.337890625 | 0.750 | 0.9854 | 15 ([0.0, 0.0, 0.0, 0.0, 0.0]) |
| 2 | 118 | 13.125 | 0.625 | 13.125 | 0.734 | 0.9883 | 12 ([0.75, 0.0, 0.0, 0.0, 0.0]) |
| 3 | 348 | 5.406 | None | 5.40625 | 0.625 | 0.9854 | 15 ([0.0, 0.0, 0.0, 0.25, 0.5]) |
| 4 | 929 | 10.375 | None | 10.375 | 0.750 | 0.9805 | 20 ([0.0, 0.25, 0.25, 0.0, 0.25]) |
| 5 | 1350 | 9.844 | None | 9.84375 | 0.614 | 0.9775 | 23 ([0.0, 0.0, 0.25, 0.0, 0.0]) |
| 6 | 2287 | 16.952 | None | 16.9521484375 | 1.211 | 0.9766 | 24 ([0.0, 0.0, 0.0, 0.0, 0.0]) |
| 7 | 3070 | 13.094 | None | 13.09375 | 0.570 | 0.9795 | 21 ([0.0, 0.25, 0.0, 0.0, 0.125]) |
