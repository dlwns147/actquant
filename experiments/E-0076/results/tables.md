# E-0076 tables (finalize76.py; facts only; bf16 = E-0068 a0, w4 = E-0068 a4)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | nothink_greedy | 300 | 0.897 | 0.033 | 0.000 | 398 / 360 | - (0) | 11.75 | 0.109 | correct 269, wrong_number 21, cap_nothink 10 |
| bf16 | nothink_sample | 300 | 0.887 | 0.043 | 0.000 | 420 / 377 | - (0) | 11.50 | 0.116 | correct 266, wrong_number 21, cap_nothink 13 |
| bf16 | think_sample | 300 | 0.827 | 0.143 | 0.000 | 6133 / 4214 | 2954 (257) | 6.12 | 0.439 | correct 248, cap_open_think 43, wrong_number 9 |
| w4 | nothink_greedy | 300 | 0.867 | 0.070 | 0.000 | 426 / 372 | - (0) | 10.88 | 0.129 | correct 260, cap_nothink 21, wrong_number 19 |
| w4 | nothink_sample | 300 | 0.867 | 0.073 | 0.000 | 453 / 400 | - (0) | 10.50 | 0.130 | correct 260, cap_nothink 22, wrong_number 18 |
| w4 | think_sample | 300 | 0.807 | 0.170 | 0.000 | 6554 / 4458 | 3090 (253) | 5.25 | 0.474 | correct 242, cap_open_think 47, wrong_number 7, cap_after_think 4 |
| w3-awqgptq | nothink_greedy | 300 | 0.750 | 0.167 | 0.013 | 468 / 368 | - (0) | 6.50 | 0.251 | correct 225, cap_nothink 50, wrong_number 25 |
| w3-awqgptq | nothink_sample | 300 | 0.557 | 0.370 | 0.010 | 605 / 451 | - (0) | 5.31 | 0.363 | correct 167, cap_nothink 111, wrong_number 22 |
| w3-awqgptq | think_sample | 300 | 0.237 | 0.733 | 0.233 | 13148 / 16384 | 1474 (91) | 4.12 | 0.548 | cap_open_think 205, correct 71, cap_after_think 15, wrong_number 5, stop_open_think 4 |
| w3-awqclip | nothink_greedy | 300 | 0.823 | 0.047 | 0.000 | 377 / 330 | - (0) | 7.44 | 0.195 | correct 247, wrong_number 39, cap_nothink 14 |
| w3-awqclip | nothink_sample | 300 | 0.767 | 0.123 | 0.000 | 450 / 353 | - (0) | 6.75 | 0.243 | correct 230, cap_nothink 37, wrong_number 33 |
| w3-awqclip | think_sample | 300 | 0.740 | 0.247 | 0.013 | 7584 / 5198 | 3483 (231) | 4.00 | 0.559 | correct 222, cap_open_think 69, cap_after_think 5, wrong_number 4 |
| w3-ar | nothink_greedy | 300 | 0.840 | 0.080 | 0.010 | 431 / 366 | - (0) | 9.12 | 0.156 | correct 252, cap_nothink 24, wrong_number 24 |
| w3-ar | nothink_sample | 300 | 0.800 | 0.107 | 0.010 | 468 / 387 | - (0) | 8.62 | 0.180 | correct 240, cap_nothink 32, wrong_number 28 |
| w3-ar | think_sample | 300 | 0.463 | 0.520 | 0.043 | 9923 / 16384 | 1434 (159) | 4.50 | 0.518 | cap_open_think 141, correct 139, cap_after_think 15, wrong_number 5 |
| w2-awqclip | nothink_greedy | 300 | 0.000 | 0.997 | 0.980 | 1021 / 1024 | - (0) | 5.47 | 0.279 | cap_nothink 299, wrong_number 1 |
| w2-awqclip | nothink_sample | 300 | 0.000 | 0.950 | 0.847 | 985 / 1024 | - (0) | 4.75 | 0.440 | cap_nothink 285, wrong_number 15 |
| w2-ar | nothink_greedy | 300 | 0.133 | 0.537 | 0.623 | 680 / 1024 | - (0) | 5.00 | 0.537 | cap_nothink 161, wrong_number 86, correct 40, no_number 13 |
| w2-ar | nothink_sample | 300 | 0.073 | 0.237 | 0.213 | 475 / 375 | - (0) | 3.50 | 0.701 | wrong_number 173, cap_nothink 71, no_number 34, correct 22 |
| w2-awqclip-g32 | nothink_greedy | 300 | 0.183 | 0.453 | 0.440 | 576 / 292 | - (0) | 4.56 | 0.373 | cap_nothink 136, wrong_number 109, correct 55 |
| w2-awqclip-g32 | nothink_sample | 300 | 0.063 | 0.493 | 0.437 | 635 / 714 | - (0) | 4.00 | 0.505 | cap_nothink 148, wrong_number 133, correct 19 |
| w2-ar-g32 | nothink_greedy | 300 | 0.167 | 0.750 | 0.710 | 828 / 1024 | - (0) | 7.62 | 0.164 | cap_nothink 225, correct 50, wrong_number 25 |
| w2-ar-g32 | nothink_sample | 300 | 0.297 | 0.403 | 0.183 | 624 / 518 | - (0) | 5.25 | 0.369 | cap_nothink 121, wrong_number 90, correct 89 |

## Paired (arm - ref; discordant = arm-only / ref-only event)

| endpoint | metric | arm | ref | n | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|
| nothink greedy | correct | w3-awqgptq | w4 | 300 | -0.117 | [-0.167, -0.070] | 11 / 46 | 3.31e-06 |
| nothink greedy | correct | w3-awqclip | w4 | 300 | -0.043 | [-0.090, +0.000] | 16 / 29 | 0.0725 |
| nothink greedy | correct | w3-ar | w4 | 300 | -0.027 | [-0.067, +0.010] | 13 / 21 | 0.229 |
| nothink greedy | correct | w2-awqclip | w4 | 300 | -0.867 | [-0.903, -0.827] | 0 / 260 | 1.08e-78 |
| nothink greedy | correct | w2-ar | w4 | 300 | -0.733 | [-0.787, -0.683] | 2 / 222 | 1.87e-63 |
| nothink greedy | correct | w2-awqclip-g32 | w4 | 300 | -0.683 | [-0.737, -0.633] | 2 / 207 | 5.33e-59 |
| nothink greedy | correct | w2-ar-g32 | w4 | 300 | -0.700 | [-0.753, -0.647] | 1 / 211 | 6.47e-62 |
| nothink greedy | correct | w3-awqclip | w3-awqgptq | 300 | +0.073 | [+0.023, +0.123] | 41 / 19 | 0.00622 |
| nothink greedy | correct | w3-ar | w3-awqgptq | 300 | +0.090 | [+0.043, +0.137] | 42 / 15 | 0.00046 |
| nothink greedy | correct | w2-awqclip | w3-awqgptq | 300 | -0.750 | [-0.797, -0.700] | 0 / 225 | 3.71e-68 |
| nothink greedy | correct | w2-ar | w3-awqgptq | 300 | -0.617 | [-0.673, -0.557] | 5 / 190 | 9.12e-50 |
| nothink greedy | correct | w2-awqclip-g32 | w3-awqgptq | 300 | -0.567 | [-0.623, -0.510] | 3 / 173 | 1.9e-47 |
| nothink greedy | correct | w2-ar-g32 | w3-awqgptq | 300 | -0.583 | [-0.643, -0.523] | 5 / 180 | 7.17e-47 |
| nothink greedy | correct | w3-awqgptq | bf16 | 300 | -0.147 | [-0.190, -0.107] | 3 / 47 | 3.71e-11 |
| nothink greedy | correct | w3-awqclip | bf16 | 300 | -0.073 | [-0.117, -0.037] | 9 / 31 | 0.00068 |
| nothink greedy | correct | w3-ar | bf16 | 300 | -0.057 | [-0.097, -0.020] | 8 / 25 | 0.00455 |
| nothink greedy | correct | w2-awqclip | bf16 | 300 | -0.897 | [-0.930, -0.863] | 0 / 269 | 2.11e-81 |
| nothink greedy | correct | w2-ar | bf16 | 300 | -0.763 | [-0.813, -0.717] | 1 / 230 | 1.34e-67 |
| nothink greedy | correct | w2-awqclip-g32 | bf16 | 300 | -0.713 | [-0.767, -0.663] | 1 / 215 | 4.12e-63 |
| nothink greedy | correct | w2-ar-g32 | bf16 | 300 | -0.730 | [-0.780, -0.680] | 0 / 219 | 2.37e-66 |
| nothink greedy | cap | w3-awqgptq | w4 | 300 | +0.097 | [+0.057, +0.137] | 36 / 7 | 8.96e-06 |
| nothink greedy | cap | w3-awqclip | w4 | 300 | -0.023 | [-0.057, +0.007] | 8 / 15 | 0.21 |
| nothink greedy | cap | w3-ar | w4 | 300 | +0.010 | [-0.023, +0.043] | 14 / 11 | 0.69 |
| nothink greedy | cap | w2-awqclip | w4 | 300 | +0.927 | [+0.893, +0.953] | 278 / 0 | 4.12e-84 |
| nothink greedy | cap | w2-ar | w4 | 300 | +0.467 | [+0.407, +0.523] | 145 / 5 | 8.58e-37 |
| nothink greedy | cap | w2-awqclip-g32 | w4 | 300 | +0.383 | [+0.323, +0.447] | 122 / 7 | 3.11e-28 |
| nothink greedy | cap | w2-ar-g32 | w4 | 300 | +0.680 | [+0.623, +0.733] | 207 / 3 | 1.88e-57 |
| nothink greedy | cap | w3-awqclip | w3-awqgptq | 300 | -0.120 | [-0.163, -0.077] | 6 / 42 | 1.01e-07 |
| nothink greedy | cap | w3-ar | w3-awqgptq | 300 | -0.087 | [-0.130, -0.043] | 9 / 35 | 0.000106 |
| nothink greedy | cap | w2-awqclip | w3-awqgptq | 300 | +0.830 | [+0.787, +0.870] | 249 / 0 | 2.21e-75 |
| nothink greedy | cap | w2-ar | w3-awqgptq | 300 | +0.370 | [+0.307, +0.433] | 129 / 18 | 7.05e-22 |
| nothink greedy | cap | w2-awqclip-g32 | w3-awqgptq | 300 | +0.287 | [+0.217, +0.353] | 109 / 23 | 1.39e-14 |
| nothink greedy | cap | w2-ar-g32 | w3-awqgptq | 300 | +0.583 | [+0.523, +0.643] | 181 / 6 | 5.77e-46 |
| nothink greedy | cap | w3-awqgptq | bf16 | 300 | +0.133 | [+0.097, +0.173] | 41 / 1 | 1.96e-11 |
| nothink greedy | cap | w3-awqclip | bf16 | 300 | +0.013 | [-0.013, +0.040] | 11 / 7 | 0.481 |
| nothink greedy | cap | w3-ar | bf16 | 300 | +0.047 | [+0.017, +0.077] | 18 / 4 | 0.00434 |
| nothink greedy | cap | w2-awqclip | bf16 | 300 | +0.963 | [+0.940, +0.983] | 289 / 0 | 2.01e-87 |
| nothink greedy | cap | w2-ar | bf16 | 300 | +0.503 | [+0.443, +0.560] | 154 / 3 | 7.06e-42 |
| nothink greedy | cap | w2-awqclip-g32 | bf16 | 300 | +0.420 | [+0.367, +0.477] | 127 / 1 | 7.58e-37 |
| nothink greedy | cap | w2-ar-g32 | bf16 | 300 | +0.717 | [+0.667, +0.770] | 215 / 0 | 3.8e-65 |
| nothink greedy | loop | w3-awqgptq | w4 | 300 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| nothink greedy | loop | w3-awqclip | w4 | 300 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-ar | w4 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink greedy | loop | w2-awqclip | w4 | 300 | +0.980 | [+0.963, +0.993] | 294 / 0 | 6.28e-89 |
| nothink greedy | loop | w2-ar | w4 | 300 | +0.623 | [+0.570, +0.677] | 187 / 0 | 1.02e-56 |
| nothink greedy | loop | w2-awqclip-g32 | w4 | 300 | +0.440 | [+0.387, +0.497] | 132 / 0 | 3.67e-40 |
| nothink greedy | loop | w2-ar-g32 | w4 | 300 | +0.710 | [+0.657, +0.760] | 213 / 0 | 1.52e-64 |
| nothink greedy | loop | w3-awqclip | w3-awqgptq | 300 | -0.013 | [-0.027, -0.003] | 0 / 4 | 0.125 |
| nothink greedy | loop | w3-ar | w3-awqgptq | 300 | -0.003 | [-0.020, +0.013] | 3 / 4 | 1 |
| nothink greedy | loop | w2-awqclip | w3-awqgptq | 300 | +0.967 | [+0.947, +0.987] | 290 / 0 | 1.01e-87 |
| nothink greedy | loop | w2-ar | w3-awqgptq | 300 | +0.610 | [+0.557, +0.667] | 186 / 3 | 2.87e-51 |
| nothink greedy | loop | w2-awqclip-g32 | w3-awqgptq | 300 | +0.427 | [+0.373, +0.483] | 129 / 1 | 1.92e-37 |
| nothink greedy | loop | w2-ar-g32 | w3-awqgptq | 300 | +0.697 | [+0.643, +0.750] | 210 / 1 | 1.29e-61 |
| nothink greedy | loop | w3-awqgptq | bf16 | 300 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| nothink greedy | loop | w3-awqclip | bf16 | 300 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-ar | bf16 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink greedy | loop | w2-awqclip | bf16 | 300 | +0.980 | [+0.963, +0.993] | 294 / 0 | 6.28e-89 |
| nothink greedy | loop | w2-ar | bf16 | 300 | +0.623 | [+0.570, +0.677] | 187 / 0 | 1.02e-56 |
| nothink greedy | loop | w2-awqclip-g32 | bf16 | 300 | +0.440 | [+0.387, +0.497] | 132 / 0 | 3.67e-40 |
| nothink greedy | loop | w2-ar-g32 | bf16 | 300 | +0.710 | [+0.657, +0.760] | 213 / 0 | 1.52e-64 |
| nothink sample | correct | w3-awqgptq | w4 | 300 | -0.310 | [-0.370, -0.257] | 5 / 98 | 1.82e-23 |
| nothink sample | correct | w3-awqclip | w4 | 300 | -0.100 | [-0.150, -0.050] | 15 / 45 | 0.000135 |
| nothink sample | correct | w3-ar | w4 | 300 | -0.067 | [-0.110, -0.027] | 11 / 31 | 0.00289 |
| nothink sample | correct | w2-awqclip | w4 | 300 | -0.867 | [-0.903, -0.830] | 0 / 260 | 1.08e-78 |
| nothink sample | correct | w2-ar | w4 | 300 | -0.793 | [-0.840, -0.747] | 2 / 240 | 8.32e-69 |
| nothink sample | correct | w2-awqclip-g32 | w4 | 300 | -0.803 | [-0.847, -0.760] | 0 / 241 | 5.66e-73 |
| nothink sample | correct | w2-ar-g32 | w4 | 300 | -0.570 | [-0.630, -0.513] | 2 / 173 | 6.43e-49 |
| nothink sample | correct | w3-awqclip | w3-awqgptq | 300 | +0.210 | [+0.150, +0.273] | 86 / 23 | 9.59e-10 |
| nothink sample | correct | w3-ar | w3-awqgptq | 300 | +0.243 | [+0.190, +0.300] | 81 / 8 | 2.52e-16 |
| nothink sample | correct | w2-awqclip | w3-awqgptq | 300 | -0.557 | [-0.613, -0.497] | 0 / 167 | 1.07e-50 |
| nothink sample | correct | w2-ar | w3-awqgptq | 300 | -0.483 | [-0.547, -0.420] | 7 / 152 | 1.28e-36 |
| nothink sample | correct | w2-awqclip-g32 | w3-awqgptq | 300 | -0.493 | [-0.550, -0.433] | 4 / 152 | 5.34e-40 |
| nothink sample | correct | w2-ar-g32 | w3-awqgptq | 300 | -0.260 | [-0.323, -0.193] | 20 / 98 | 1.53e-13 |
| nothink sample | correct | w3-awqgptq | bf16 | 300 | -0.330 | [-0.390, -0.277] | 3 / 102 | 9.52e-27 |
| nothink sample | correct | w3-awqclip | bf16 | 300 | -0.120 | [-0.170, -0.073] | 10 / 46 | 1.25e-06 |
| nothink sample | correct | w3-ar | bf16 | 300 | -0.087 | [-0.130, -0.047] | 9 / 35 | 0.000106 |
| nothink sample | correct | w2-awqclip | bf16 | 300 | -0.887 | [-0.920, -0.850] | 0 / 266 | 1.69e-80 |
| nothink sample | correct | w2-ar | bf16 | 300 | -0.813 | [-0.857, -0.767] | 1 / 245 | 4.37e-72 |
| nothink sample | correct | w2-awqclip-g32 | bf16 | 300 | -0.823 | [-0.867, -0.777] | 2 / 249 | 1.75e-71 |
| nothink sample | correct | w2-ar-g32 | bf16 | 300 | -0.590 | [-0.650, -0.533] | 3 / 180 | 1.67e-49 |
| nothink sample | cap | w3-awqgptq | w4 | 300 | +0.297 | [+0.247, +0.350] | 91 / 2 | 8.83e-25 |
| nothink sample | cap | w3-awqclip | w4 | 300 | +0.050 | [+0.013, +0.090] | 26 / 11 | 0.0201 |
| nothink sample | cap | w3-ar | w4 | 300 | +0.033 | [-0.003, +0.070] | 22 / 12 | 0.121 |
| nothink sample | cap | w2-awqclip | w4 | 300 | +0.877 | [+0.833, +0.913] | 264 / 1 | 8.97e-78 |
| nothink sample | cap | w2-ar | w4 | 300 | +0.163 | [+0.110, +0.217] | 64 / 15 | 2.3e-08 |
| nothink sample | cap | w2-awqclip-g32 | w4 | 300 | +0.420 | [+0.360, +0.483] | 135 / 9 | 5.46e-30 |
| nothink sample | cap | w2-ar-g32 | w4 | 300 | +0.330 | [+0.263, +0.393] | 112 / 13 | 8.12e-21 |
| nothink sample | cap | w3-awqclip | w3-awqgptq | 300 | -0.247 | [-0.303, -0.190] | 12 / 86 | 5.93e-15 |
| nothink sample | cap | w3-ar | w3-awqgptq | 300 | -0.263 | [-0.320, -0.210] | 6 / 85 | 5.78e-19 |
| nothink sample | cap | w2-awqclip | w3-awqgptq | 300 | +0.580 | [+0.520, +0.640] | 179 / 5 | 1.4e-46 |
| nothink sample | cap | w2-ar | w3-awqgptq | 300 | -0.133 | [-0.200, -0.067] | 39 / 79 | 0.000293 |
| nothink sample | cap | w2-awqclip-g32 | w3-awqgptq | 300 | +0.123 | [+0.047, +0.200] | 88 / 51 | 0.00215 |
| nothink sample | cap | w2-ar-g32 | w3-awqgptq | 300 | +0.033 | [-0.043, +0.103] | 65 / 55 | 0.411 |
| nothink sample | cap | w3-awqgptq | bf16 | 300 | +0.327 | [+0.273, +0.383] | 100 / 2 | 2.07e-27 |
| nothink sample | cap | w3-awqclip | bf16 | 300 | +0.080 | [+0.047, +0.120] | 28 / 4 | 1.93e-05 |
| nothink sample | cap | w3-ar | bf16 | 300 | +0.063 | [+0.027, +0.100] | 26 / 7 | 0.00132 |
| nothink sample | cap | w2-awqclip | bf16 | 300 | +0.907 | [+0.870, +0.940] | 273 / 1 | 1.81e-80 |
| nothink sample | cap | w2-ar | bf16 | 300 | +0.193 | [+0.143, +0.243] | 67 / 9 | 4.33e-12 |
| nothink sample | cap | w2-awqclip-g32 | bf16 | 300 | +0.450 | [+0.390, +0.513] | 141 / 6 | 1.48e-34 |
| nothink sample | cap | w2-ar-g32 | bf16 | 300 | +0.360 | [+0.300, +0.420] | 116 / 8 | 1.11e-25 |
| nothink sample | loop | w3-awqgptq | w4 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink sample | loop | w3-awqclip | w4 | 300 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-ar | w4 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink sample | loop | w2-awqclip | w4 | 300 | +0.847 | [+0.807, +0.887] | 254 / 0 | 6.91e-77 |
| nothink sample | loop | w2-ar | w4 | 300 | +0.213 | [+0.170, +0.260] | 64 / 0 | 1.08e-19 |
| nothink sample | loop | w2-awqclip-g32 | w4 | 300 | +0.437 | [+0.383, +0.493] | 131 / 0 | 7.35e-40 |
| nothink sample | loop | w2-ar-g32 | w4 | 300 | +0.183 | [+0.140, +0.227] | 55 / 0 | 5.55e-17 |
| nothink sample | loop | w3-awqclip | w3-awqgptq | 300 | -0.010 | [-0.023, +0.000] | 0 / 3 | 0.25 |
| nothink sample | loop | w3-ar | w3-awqgptq | 300 | +0.000 | [-0.017, +0.017] | 3 / 3 | 1 |
| nothink sample | loop | w2-awqclip | w3-awqgptq | 300 | +0.837 | [+0.797, +0.877] | 251 / 0 | 5.53e-76 |
| nothink sample | loop | w2-ar | w3-awqgptq | 300 | +0.203 | [+0.160, +0.250] | 63 / 2 | 1.16e-16 |
| nothink sample | loop | w2-awqclip-g32 | w3-awqgptq | 300 | +0.427 | [+0.370, +0.483] | 129 / 1 | 1.92e-37 |
| nothink sample | loop | w2-ar-g32 | w3-awqgptq | 300 | +0.173 | [+0.127, +0.217] | 54 / 2 | 4.43e-14 |
| nothink sample | loop | w3-awqgptq | bf16 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink sample | loop | w3-awqclip | bf16 | 300 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-ar | bf16 | 300 | +0.010 | [+0.000, +0.023] | 3 / 0 | 0.25 |
| nothink sample | loop | w2-awqclip | bf16 | 300 | +0.847 | [+0.807, +0.887] | 254 / 0 | 6.91e-77 |
| nothink sample | loop | w2-ar | bf16 | 300 | +0.213 | [+0.170, +0.260] | 64 / 0 | 1.08e-19 |
| nothink sample | loop | w2-awqclip-g32 | bf16 | 300 | +0.437 | [+0.383, +0.493] | 131 / 0 | 7.35e-40 |
| nothink sample | loop | w2-ar-g32 | bf16 | 300 | +0.183 | [+0.140, +0.227] | 55 / 0 | 5.55e-17 |
| think sample | correct | w3-awqgptq | w4 | 300 | -0.570 | [-0.627, -0.517] | 2 / 173 | 6.43e-49 |
| think sample | correct | w3-awqclip | w4 | 300 | -0.067 | [-0.107, -0.027] | 12 / 32 | 0.00366 |
| think sample | correct | w3-ar | w4 | 300 | -0.343 | [-0.400, -0.290] | 5 / 108 | 2.83e-26 |
| think sample | correct | w3-awqclip | w3-awqgptq | 300 | +0.503 | [+0.450, +0.560] | 152 / 1 | 2.7e-44 |
| think sample | correct | w3-ar | w3-awqgptq | 300 | +0.227 | [+0.163, +0.290] | 87 / 19 | 1.4e-11 |
| think sample | correct | w3-awqgptq | bf16 | 300 | -0.590 | [-0.653, -0.527] | 9 / 186 | 3.9e-44 |
| think sample | correct | w3-awqclip | bf16 | 300 | -0.087 | [-0.140, -0.033] | 23 / 49 | 0.00294 |
| think sample | correct | w3-ar | bf16 | 300 | -0.363 | [-0.430, -0.300] | 16 / 125 | 3.95e-22 |
| think sample | cap | w3-awqgptq | w4 | 300 | +0.563 | [+0.510, +0.620] | 171 / 2 | 2.51e-48 |
| think sample | cap | w3-awqclip | w4 | 300 | +0.077 | [+0.037, +0.120] | 36 / 13 | 0.0014 |
| think sample | cap | w3-ar | w4 | 300 | +0.350 | [+0.293, +0.410] | 110 / 5 | 7.73e-27 |
| think sample | cap | w3-awqclip | w3-awqgptq | 300 | -0.487 | [-0.547, -0.430] | 3 / 149 | 2.05e-40 |
| think sample | cap | w3-ar | w3-awqgptq | 300 | -0.213 | [-0.277, -0.150] | 22 / 86 | 3.99e-10 |
| think sample | cap | w3-awqgptq | bf16 | 300 | +0.590 | [+0.530, +0.653] | 188 / 11 | 9.68e-43 |
| think sample | cap | w3-awqclip | bf16 | 300 | +0.103 | [+0.047, +0.160] | 55 / 24 | 0.000639 |
| think sample | cap | w3-ar | bf16 | 300 | +0.377 | [+0.313, +0.443] | 130 / 17 | 9.66e-23 |
| think sample | loop | w3-awqgptq | w4 | 300 | +0.233 | [+0.187, +0.280] | 70 / 0 | 1.69e-21 |
| think sample | loop | w3-awqclip | w4 | 300 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| think sample | loop | w3-ar | w4 | 300 | +0.043 | [+0.023, +0.067] | 13 / 0 | 0.000244 |
| think sample | loop | w3-awqclip | w3-awqgptq | 300 | -0.220 | [-0.270, -0.173] | 3 / 69 | 2.64e-17 |
| think sample | loop | w3-ar | w3-awqgptq | 300 | -0.190 | [-0.240, -0.137] | 10 / 67 | 1.7e-11 |
| think sample | loop | w3-awqgptq | bf16 | 300 | +0.233 | [+0.187, +0.280] | 70 / 0 | 1.69e-21 |
| think sample | loop | w3-awqclip | bf16 | 300 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| think sample | loop | w3-ar | bf16 | 300 | +0.043 | [+0.023, +0.067] | 13 / 0 | 0.000244 |

## Weights (packed-equivalent: b-bit codes + fp16 scale + fp16 zero per group; everything else BF16)

| set | GiB | linears GiB | quantization wall s | rel output error mean / median | rel Frobenius | NLL wikitext |
|---|---|---|---|---|---|---|
| bf16 | 7.834 | 6.641 | None | - / - | - | 2.1028 |
| w4 | 2.957 | 1.764 | 334.4 | 0.0038 / 0.0035 | 0.1237 | 2.1073 |
| w3-awqgptq | 2.542 | 1.349 | 339.5 | 0.0177 / 0.0166 | 0.2646 | 2.2636 |
| w3-awqclip | 2.542 | 1.349 | 403.6 | 0.0223 / 0.0218 | 0.1990 | 2.2854 |
| w3-ar | 2.542 | 1.349 | 1337.1 | 0.0277 / 0.0290 | 0.2098 | 2.2358 |
| w2-awqclip | 2.127 | 0.934 | 404.0 | 0.0922 / 0.0896 | 0.3910 | 3.3683 |
| w2-ar | 2.127 | 0.934 | 1331.6 | 0.1378 / 0.1390 | 0.4609 | 2.8335 |
| w2-awqclip-g32 | 2.438 | 1.245 | 445.7 | 0.0709 / 0.0687 | 0.3493 | 2.9284 |
| w2-ar-g32 | 2.438 | 1.245 | 1348.6 | 0.0969 / 0.0986 | 0.3924 | 2.5742 |

## Relative output error, mean over layers, per linear type

| set | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w3-awqgptq(E-0068) | 0.0099 | 0.0056 | 0.0320 | 0.0266 | 0.0100 | 0.0237 | 0.0138 | 0.0228 | 0.0043 | 0.0170 |
| w3-awqclip | 0.0138 | 0.0090 | 0.0336 | 0.0318 | 0.0130 | 0.0273 | 0.0236 | 0.0461 | 0.0070 | 0.0233 |
| w2-awqclip | 0.0592 | 0.0419 | 0.1338 | 0.1263 | 0.0565 | 0.1110 | 0.0992 | 0.1972 | 0.0360 | 0.0925 |
| w3-ar | 0.0210 | 0.0107 | 0.0444 | 0.0377 | 0.0135 | 0.0319 | 0.0339 | 0.0595 | 0.0115 | 0.0279 |
| w2-ar | 0.1183 | 0.0533 | 0.2284 | 0.1652 | 0.0657 | 0.1456 | 0.1764 | 0.3371 | 0.0951 | 0.1300 |
| w2-awqclip-g32 | 0.0453 | 0.0305 | 0.1025 | 0.0991 | 0.0432 | 0.0883 | 0.0731 | 0.1456 | 0.0251 | 0.0701 |
| w2-ar-g32 | 0.0766 | 0.0365 | 0.1594 | 0.1285 | 0.0475 | 0.1101 | 0.1114 | 0.2080 | 0.0528 | 0.0877 |

problems: none
