# E-0086 tables (finalize86.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0, w4-awqclip = E-0081 reused rows)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | nothink_greedy | 300 | 0.897 | 0.033 | 0.000 | 398 / 360 | - (0) | 11.75 | 0.109 | correct 269, wrong_number 21, cap_nothink 10 |
| bf16 | nothink_sample | 300 | 0.887 | 0.043 | 0.000 | 420 / 377 | - (0) | 11.50 | 0.116 | correct 266, wrong_number 21, cap_nothink 13 |
| bf16 | think_sample | 300 | 0.827 | 0.143 | 0.000 | 6133 / 4214 | 2954 (257) | 6.12 | 0.439 | correct 248, cap_open_think 43, wrong_number 9 |
| w4 | nothink_greedy | 300 | 0.867 | 0.070 | 0.000 | 426 / 372 | - (0) | 10.88 | 0.129 | correct 260, cap_nothink 21, wrong_number 19 |
| w4 | nothink_sample | 300 | 0.867 | 0.073 | 0.000 | 453 / 400 | - (0) | 10.50 | 0.130 | correct 260, cap_nothink 22, wrong_number 18 |
| w4 | think_sample | 300 | 0.807 | 0.170 | 0.000 | 6554 / 4458 | 3090 (253) | 5.25 | 0.474 | correct 242, cap_open_think 47, wrong_number 7, cap_after_think 4 |
| w4-awqclip | nothink_greedy | 300 | 0.890 | 0.037 | 0.000 | 386 / 351 | - (0) | 10.12 | 0.134 | correct 267, wrong_number 22, cap_nothink 11 |
| w4-awqclip | nothink_sample | 300 | 0.870 | 0.060 | 0.000 | 418 / 369 | - (0) | 9.81 | 0.144 | correct 261, wrong_number 21, cap_nothink 18 |
| w4-awqclip | think_sample | 300 | 0.700 | 0.290 | 0.013 | 8257 / 6551 | 3679.0 (216) | 4.38 | 0.521 | correct 210, cap_open_think 84, cap_after_think 3, wrong_number 3 |
| w4-awqonly | nothink_greedy | 300 | 0.873 | 0.030 | 0.000 | 388 / 356 | - (0) | 10.88 | 0.121 | correct 262, wrong_number 29, cap_nothink 9 |
| w4-awqonly | nothink_sample | 300 | 0.870 | 0.063 | 0.000 | 422 / 364 | - (0) | 10.62 | 0.126 | correct 261, wrong_number 20, cap_nothink 19 |
| w4-awqonly | think_sample | 300 | 0.820 | 0.160 | 0.020 | 6116 / 4014 | 2618.5 (256) | 6.00 | 0.422 | correct 246, cap_open_think 44, wrong_number 6, cap_after_think 4 |
| w4-awqclipstd | nothink_greedy | 300 | 0.893 | 0.040 | 0.000 | 391 / 354 | - (0) | 10.25 | 0.132 | correct 268, wrong_number 20, cap_nothink 12 |
| w4-awqclipstd | nothink_sample | 300 | 0.870 | 0.063 | 0.000 | 422 / 361 | - (0) | 10.12 | 0.139 | correct 261, wrong_number 20, cap_nothink 19 |
| w4-awqclipstd | think_sample | 300 | 0.723 | 0.263 | 0.000 | 8113 / 6627 | 3809 (223) | 4.31 | 0.528 | correct 217, cap_open_think 77, wrong_number 4, cap_after_think 2 |

## Paired (arm - ref); clip effect = w4-awqclipstd - w4-awqonly, GPTQ effect = w4 - w4-awqonly

| endpoint | metric | arm | ref | n | arm value | ref value | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|---|
| nothink greedy | correct | w4-awqonly | w4 | 300 | 0.873 | 0.867 | +0.007 | [-0.023, +0.040] | 13 / 11 | 0.839 |
| nothink greedy | correct | w4-awqonly | w4-awqclip | 300 | 0.873 | 0.890 | -0.017 | [-0.050, +0.017] | 9 / 14 | 0.405 |
| nothink greedy | correct | w4-awqonly | bf16 | 300 | 0.873 | 0.897 | -0.023 | [-0.053, +0.007] | 7 / 14 | 0.189 |
| nothink greedy | correct | w4-awqclipstd | w4 | 300 | 0.893 | 0.867 | +0.027 | [+0.000, +0.053] | 13 / 5 | 0.0963 |
| nothink greedy | correct | w4-awqclipstd | w4-awqclip | 300 | 0.893 | 0.890 | +0.003 | [-0.023, +0.033] | 10 / 9 | 1 |
| nothink greedy | correct | w4-awqclipstd | bf16 | 300 | 0.893 | 0.897 | -0.003 | [-0.030, +0.023] | 8 / 9 | 1 |
| nothink greedy | correct | w4-awqclipstd | w4-awqonly | 300 | 0.893 | 0.873 | +0.020 | [-0.007, +0.050] | 13 / 7 | 0.263 |
| nothink greedy | correct | w4 | w4-awqonly | 300 | 0.867 | 0.873 | -0.007 | [-0.040, +0.023] | 11 / 13 | 0.839 |
| nothink greedy | correct | w4-awqclip | w4-awqclipstd | 300 | 0.890 | 0.893 | -0.003 | [-0.033, +0.023] | 9 / 10 | 1 |
| nothink greedy | cap | w4-awqonly | w4 | 300 | 0.030 | 0.070 | -0.040 | [-0.070, -0.013] | 4 / 16 | 0.0118 |
| nothink greedy | cap | w4-awqonly | w4-awqclip | 300 | 0.030 | 0.037 | -0.007 | [-0.033, +0.020] | 7 / 9 | 0.804 |
| nothink greedy | cap | w4-awqonly | bf16 | 300 | 0.030 | 0.033 | -0.003 | [-0.030, +0.020] | 7 / 8 | 1 |
| nothink greedy | cap | w4-awqclipstd | w4 | 300 | 0.040 | 0.070 | -0.030 | [-0.060, -0.003] | 5 / 14 | 0.0636 |
| nothink greedy | cap | w4-awqclipstd | w4-awqclip | 300 | 0.040 | 0.037 | +0.003 | [-0.020, +0.027] | 7 / 6 | 1 |
| nothink greedy | cap | w4-awqclipstd | bf16 | 300 | 0.040 | 0.033 | +0.007 | [-0.013, +0.030] | 7 / 5 | 0.774 |
| nothink greedy | cap | w4-awqclipstd | w4-awqonly | 300 | 0.040 | 0.030 | +0.010 | [-0.013, +0.033] | 8 / 5 | 0.581 |
| nothink greedy | cap | w4 | w4-awqonly | 300 | 0.070 | 0.030 | +0.040 | [+0.013, +0.070] | 16 / 4 | 0.0118 |
| nothink greedy | cap | w4-awqclip | w4-awqclipstd | 300 | 0.037 | 0.040 | -0.003 | [-0.027, +0.020] | 6 / 7 | 1 |
| nothink greedy | loop | w4-awqonly | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqonly | w4-awqclip | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqonly | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclipstd | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclipstd | w4-awqclip | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclipstd | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclipstd | w4-awqonly | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4 | w4-awqonly | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclip | w4-awqclipstd | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | tokens | w4-awqonly | w4 | 300 | 387.527 | 426.237 | -38.710 | [-58.123, -20.157] | 103 / 189 | 5.47e-07 |
| nothink greedy | tokens | w4-awqonly | w4-awqclip | 300 | 387.527 | 385.713 | +1.813 | [-15.067, +18.633] | 164 / 133 | 0.0815 |
| nothink greedy | tokens | w4-awqonly | bf16 | 300 | 387.527 | 398.370 | -10.843 | [-27.107, +5.490] | 114 / 181 | 0.000114 |
| nothink greedy | tokens | w4-awqclipstd | w4 | 300 | 391.467 | 426.237 | -34.770 | [-55.740, -15.137] | 106 / 186 | 3.31e-06 |
| nothink greedy | tokens | w4-awqclipstd | w4-awqclip | 300 | 391.467 | 385.713 | +5.753 | [-9.233, +20.770] | 142 / 146 | 0.86 |
| nothink greedy | tokens | w4-awqclipstd | bf16 | 300 | 391.467 | 398.370 | -6.903 | [-22.557, +8.463] | 117 / 176 | 0.000677 |
| nothink greedy | tokens | w4-awqclipstd | w4-awqonly | 300 | 391.467 | 387.527 | +3.940 | [-11.183, +18.773] | 136 / 158 | 0.221 |
| nothink greedy | tokens | w4 | w4-awqonly | 300 | 426.237 | 387.527 | +38.710 | [+20.157, +58.123] | 189 / 103 | 5.47e-07 |
| nothink greedy | tokens | w4-awqclip | w4-awqclipstd | 300 | 385.713 | 391.467 | -5.753 | [-20.770, +9.233] | 146 / 142 | 0.86 |
| nothink sample | correct | w4-awqonly | w4 | 300 | 0.870 | 0.867 | +0.003 | [-0.030, +0.037] | 13 / 12 | 1 |
| nothink sample | correct | w4-awqonly | w4-awqclip | 300 | 0.870 | 0.870 | +0.000 | [-0.033, +0.033] | 13 / 13 | 1 |
| nothink sample | correct | w4-awqonly | bf16 | 300 | 0.870 | 0.887 | -0.017 | [-0.050, +0.013] | 8 / 13 | 0.383 |
| nothink sample | correct | w4-awqclipstd | w4 | 300 | 0.870 | 0.867 | +0.003 | [-0.030, +0.037] | 15 / 14 | 1 |
| nothink sample | correct | w4-awqclipstd | w4-awqclip | 300 | 0.870 | 0.870 | +0.000 | [-0.037, +0.037] | 15 / 15 | 1 |
| nothink sample | correct | w4-awqclipstd | bf16 | 300 | 0.870 | 0.887 | -0.017 | [-0.050, +0.017] | 10 / 15 | 0.424 |
| nothink sample | correct | w4-awqclipstd | w4-awqonly | 300 | 0.870 | 0.870 | +0.000 | [-0.033, +0.037] | 14 / 14 | 1 |
| nothink sample | correct | w4 | w4-awqonly | 300 | 0.867 | 0.870 | -0.003 | [-0.037, +0.030] | 12 / 13 | 1 |
| nothink sample | correct | w4-awqclip | w4-awqclipstd | 300 | 0.870 | 0.870 | +0.000 | [-0.037, +0.037] | 15 / 15 | 1 |
| nothink sample | cap | w4-awqonly | w4 | 300 | 0.063 | 0.073 | -0.010 | [-0.043, +0.023] | 11 / 14 | 0.69 |
| nothink sample | cap | w4-awqonly | w4-awqclip | 300 | 0.063 | 0.060 | +0.003 | [-0.027, +0.033] | 10 / 9 | 1 |
| nothink sample | cap | w4-awqonly | bf16 | 300 | 0.063 | 0.043 | +0.020 | [-0.010, +0.050] | 14 / 8 | 0.286 |
| nothink sample | cap | w4-awqclipstd | w4 | 300 | 0.063 | 0.073 | -0.010 | [-0.040, +0.023] | 11 / 14 | 0.69 |
| nothink sample | cap | w4-awqclipstd | w4-awqclip | 300 | 0.063 | 0.060 | +0.003 | [-0.020, +0.030] | 9 / 8 | 1 |
| nothink sample | cap | w4-awqclipstd | bf16 | 300 | 0.063 | 0.043 | +0.020 | [-0.013, +0.053] | 16 / 10 | 0.327 |
| nothink sample | cap | w4-awqclipstd | w4-awqonly | 300 | 0.063 | 0.063 | +0.000 | [-0.030, +0.027] | 10 / 10 | 1 |
| nothink sample | cap | w4 | w4-awqonly | 300 | 0.073 | 0.063 | +0.010 | [-0.023, +0.043] | 14 / 11 | 0.69 |
| nothink sample | cap | w4-awqclip | w4-awqclipstd | 300 | 0.060 | 0.063 | -0.003 | [-0.030, +0.020] | 8 / 9 | 1 |
| nothink sample | loop | w4-awqonly | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqonly | w4-awqclip | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqonly | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqclipstd | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqclipstd | w4-awqclip | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqclipstd | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqclipstd | w4-awqonly | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4 | w4-awqonly | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w4-awqclip | w4-awqclipstd | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | tokens | w4-awqonly | w4 | 300 | 422.177 | 452.683 | -30.507 | [-50.617, -10.653] | 119 / 170 | 0.0032 |
| nothink sample | tokens | w4-awqonly | w4-awqclip | 300 | 422.177 | 418.393 | +3.783 | [-15.257, +23.213] | 157 / 134 | 0.197 |
| nothink sample | tokens | w4-awqonly | bf16 | 300 | 422.177 | 420.017 | +2.160 | [-17.737, +21.353] | 137 / 157 | 0.268 |
| nothink sample | tokens | w4-awqclipstd | w4 | 300 | 421.810 | 452.683 | -30.873 | [-50.723, -11.170] | 102 / 188 | 4.99e-07 |
| nothink sample | tokens | w4-awqclipstd | w4-awqclip | 300 | 421.810 | 418.393 | +3.417 | [-12.623, +20.820] | 136 / 143 | 0.72 |
| nothink sample | tokens | w4-awqclipstd | bf16 | 300 | 421.810 | 420.017 | +1.793 | [-19.337, +22.613] | 124 / 170 | 0.00857 |
| nothink sample | tokens | w4-awqclipstd | w4-awqonly | 300 | 421.810 | 422.177 | -0.367 | [-19.770, +18.703] | 140 / 151 | 0.558 |
| nothink sample | tokens | w4 | w4-awqonly | 300 | 452.683 | 422.177 | +30.507 | [+10.653, +50.617] | 170 / 119 | 0.0032 |
| nothink sample | tokens | w4-awqclip | w4-awqclipstd | 300 | 418.393 | 421.810 | -3.417 | [-20.820, +12.623] | 143 / 136 | 0.72 |
| think sample | correct | w4-awqonly | w4 | 300 | 0.820 | 0.807 | +0.013 | [-0.030, +0.053] | 24 / 20 | 0.652 |
| think sample | correct | w4-awqonly | w4-awqclip | 300 | 0.820 | 0.700 | +0.120 | [+0.077, +0.167] | 45 / 9 | 7.29e-07 |
| think sample | correct | w4-awqonly | bf16 | 300 | 0.820 | 0.827 | -0.007 | [-0.053, +0.040] | 26 / 28 | 0.892 |
| think sample | correct | w4-awqclipstd | w4 | 300 | 0.723 | 0.807 | -0.083 | [-0.130, -0.037] | 14 / 39 | 0.000802 |
| think sample | correct | w4-awqclipstd | w4-awqclip | 300 | 0.723 | 0.700 | +0.023 | [-0.027, +0.073] | 32 / 25 | 0.427 |
| think sample | correct | w4-awqclipstd | bf16 | 300 | 0.723 | 0.827 | -0.103 | [-0.160, -0.047] | 21 / 52 | 0.000371 |
| think sample | correct | w4-awqclipstd | w4-awqonly | 300 | 0.723 | 0.820 | -0.097 | [-0.143, -0.050] | 13 / 42 | 0.000114 |
| think sample | correct | w4 | w4-awqonly | 300 | 0.807 | 0.820 | -0.013 | [-0.053, +0.030] | 20 / 24 | 0.652 |
| think sample | correct | w4-awqclip | w4-awqclipstd | 300 | 0.700 | 0.723 | -0.023 | [-0.073, +0.027] | 25 / 32 | 0.427 |
| think sample | cap | w4-awqonly | w4 | 300 | 0.160 | 0.170 | -0.010 | [-0.053, +0.037] | 23 / 26 | 0.775 |
| think sample | cap | w4-awqonly | w4-awqclip | 300 | 0.160 | 0.290 | -0.130 | [-0.177, -0.083] | 9 / 48 | 1.52e-07 |
| think sample | cap | w4-awqonly | bf16 | 300 | 0.160 | 0.143 | +0.017 | [-0.030, +0.067] | 31 / 26 | 0.597 |
| think sample | cap | w4-awqclipstd | w4 | 300 | 0.263 | 0.170 | +0.093 | [+0.043, +0.140] | 42 / 14 | 0.000234 |
| think sample | cap | w4-awqclipstd | w4-awqclip | 300 | 0.263 | 0.290 | -0.027 | [-0.077, +0.023] | 26 / 34 | 0.366 |
| think sample | cap | w4-awqclipstd | bf16 | 300 | 0.263 | 0.143 | +0.120 | [+0.063, +0.180] | 58 / 22 | 7.01e-05 |
| think sample | cap | w4-awqclipstd | w4-awqonly | 300 | 0.263 | 0.160 | +0.103 | [+0.053, +0.153] | 45 / 14 | 6.53e-05 |
| think sample | cap | w4 | w4-awqonly | 300 | 0.170 | 0.160 | +0.010 | [-0.037, +0.053] | 26 / 23 | 0.775 |
| think sample | cap | w4-awqclip | w4-awqclipstd | 300 | 0.290 | 0.263 | +0.027 | [-0.023, +0.077] | 34 / 26 | 0.366 |
| think sample | loop | w4-awqonly | w4 | 300 | 0.020 | 0.000 | +0.020 | [+0.007, +0.037] | 6 / 0 | 0.0312 |
| think sample | loop | w4-awqonly | w4-awqclip | 300 | 0.020 | 0.013 | +0.007 | [-0.013, +0.027] | 5 / 3 | 0.727 |
| think sample | loop | w4-awqonly | bf16 | 300 | 0.020 | 0.000 | +0.020 | [+0.007, +0.037] | 6 / 0 | 0.0312 |
| think sample | loop | w4-awqclipstd | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w4-awqclipstd | w4-awqclip | 300 | 0.000 | 0.013 | -0.013 | [-0.027, -0.003] | 0 / 4 | 0.125 |
| think sample | loop | w4-awqclipstd | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w4-awqclipstd | w4-awqonly | 300 | 0.000 | 0.020 | -0.020 | [-0.037, -0.007] | 0 / 6 | 0.0312 |
| think sample | loop | w4 | w4-awqonly | 300 | 0.000 | 0.020 | -0.020 | [-0.037, -0.007] | 0 / 6 | 0.0312 |
| think sample | loop | w4-awqclip | w4-awqclipstd | 300 | 0.013 | 0.000 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| think sample | tokens | w4-awqonly | w4 | 300 | 6116.187 | 6554.023 | -437.837 | [-938.193, +108.717] | 114 / 161 | 0.00544 |
| think sample | tokens | w4-awqonly | w4-awqclip | 300 | 6116.187 | 8257.080 | -2140.893 | [-2727.723, -1566.210] | 79 / 182 | 1.59e-10 |
| think sample | tokens | w4-awqonly | bf16 | 300 | 6116.187 | 6132.770 | -16.583 | [-630.393, +597.743] | 137 / 146 | 0.634 |
| think sample | tokens | w4-awqclipstd | w4 | 300 | 8112.943 | 6554.023 | +1558.920 | [+991.020, +2118.160] | 149 / 114 | 0.0358 |
| think sample | tokens | w4-awqclipstd | w4-awqclip | 300 | 8112.943 | 8257.080 | -144.137 | [-781.017, +477.263] | 118 / 129 | 0.525 |
| think sample | tokens | w4-awqclipstd | bf16 | 300 | 8112.943 | 6132.770 | +1980.173 | [+1295.573, +2682.200] | 175 / 104 | 2.53e-05 |
| think sample | tokens | w4-awqclipstd | w4-awqonly | 300 | 8112.943 | 6116.187 | +1996.757 | [+1425.380, +2602.903] | 181 / 85 | 3.91e-09 |
| think sample | tokens | w4 | w4-awqonly | 300 | 6554.023 | 6116.187 | +437.837 | [-108.717, +938.193] | 161 / 114 | 0.00544 |
| think sample | tokens | w4-awqclip | w4-awqclipstd | 300 | 8257.080 | 8112.943 | +144.137 | [-477.263, +781.017] | 129 / 118 | 0.525 |

## Relative output error vs BF16 (mean over layers), per linear type

| set | mean | frob | NLL | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0038 | 0.1237 | 2.1073 | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w4-awqonly | 0.0071 | 0.1046 | 2.1529 | 0.0041 | 0.0026 | 0.0124 | 0.0091 | 0.0038 | 0.0081 | 0.0076 | 0.0199 | 0.0021 | 0.0071 |
| w4-awqclipstd | 0.0060 | 0.1033 | 2.1614 | 0.0041 | 0.0023 | 0.0093 | 0.0083 | 0.0033 | 0.0071 | 0.0075 | 0.0127 | 0.0021 | 0.0062 |
