# E-0095 tables (finalize95.py; facts only)

| model | arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35_2b | ours | nothink | 300 | 0.677 | 0.097 | 0.000 | 425 / 352 | - (0) | 7.38 | 0.231 | correct 203, wrong_number 68, cap_nothink 29 |
| qwen35_2b | ours | think | 300 | 0.353 | 0.643 | 0.230 | 13135 / 16384 | 6068 (111) | 3.88 | 0.578 | cap_open_think 189, correct 106, cap_after_think 4, wrong_number 1 |
| qwen35_2b | awqonly | nothink | 300 | 0.717 | 0.093 | 0.003 | 450 / 387 | - (0) | 7.31 | 0.243 | correct 215, wrong_number 57, cap_nothink 28 |
| qwen35_2b | awqonly | think | 300 | 0.437 | 0.543 | 0.170 | 12127 / 16384 | 5938 (137) | 3.50 | 0.619 | cap_open_think 163, correct 131, wrong_number 6 |
| qwen35_4b | ours | nothink | 300 | 0.897 | 0.040 | 0.000 | 390 / 348 | - (0) | 10.50 | 0.130 | correct 269, wrong_number 19, cap_nothink 12 |
| qwen35_4b | ours | think | 300 | 0.810 | 0.177 | 0.000 | 7514 / 6613 | 5039.0 (248) | 4.12 | 0.539 | correct 243, cap_open_think 52, wrong_number 4, cap_after_think 1 |
| qwen35_4b | awqonly | nothink | 300 | 0.880 | 0.043 | 0.000 | 391 / 356 | - (0) | 11.00 | 0.118 | correct 264, wrong_number 23, cap_nothink 13 |
| qwen35_4b | awqonly | think | 300 | 0.767 | 0.207 | 0.020 | 7120 / 5063 | 3133 (241) | 5.56 | 0.461 | correct 230, cap_open_think 59, wrong_number 8, cap_after_think 3 |
| qwen3_1.7b | ours | nothink | 300 | 0.757 | 0.010 | 0.003 | 331 / 300 | - (0) | 11.75 | 0.137 | correct 227, wrong_number 70, cap_nothink 3 |
| qwen3_1.7b | ours | think | 300 | 0.873 | 0.000 | 0.000 | 2599 / 1907 | 1588.0 (300) | 7.12 | 0.238 | correct 262, wrong_number 38 |
| qwen3_1.7b | awqonly | nothink | 300 | 0.757 | 0.007 | 0.003 | 291 / 276 | - (0) | 11.75 | 0.138 | correct 227, wrong_number 71, cap_nothink 2 |
| qwen3_1.7b | awqonly | think | 300 | 0.887 | 0.000 | 0.000 | 2634 / 1812 | 1529.0 (300) | 7.19 | 0.248 | correct 266, wrong_number 34 |
| qwen3_4b | ours | nothink | 300 | 0.847 | 0.003 | 0.000 | 295 / 280 | - (0) | 13.62 | 0.114 | correct 254, wrong_number 45, cap_nothink 1 |
| qwen3_4b | ours | think | 300 | 0.930 | 0.000 | 0.000 | 2490 / 1739 | 1442.5 (300) | 6.88 | 0.264 | correct 279, wrong_number 21 |
| qwen3_4b | awqonly | nothink | 300 | 0.833 | 0.017 | 0.003 | 308 / 283 | - (0) | 12.81 | 0.128 | correct 250, wrong_number 45, cap_nothink 5 |
| qwen3_4b | awqonly | think | 300 | 0.930 | 0.000 | 0.000 | 2685 / 2082 | 1770.0 (300) | 5.88 | 0.298 | correct 279, wrong_number 21 |

## Paired ours - awqonly per model (95% paired bootstrap over items)

| model | endpoint | n | ours | awqonly | diff | 95% CI | ours-only / awqonly-only | discordance | cap diff (ours - awqonly) | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35_4b | nothink | 300 | 0.897 | 0.880 | +0.017 | [-0.010, +0.043] | 12 / 7 | 0.063 | -0.003 |  |
| qwen35_4b | think | 300 | 0.810 | 0.767 | +0.043 | [+0.000, +0.090] | 31 / 18 | 0.163 | -0.030 | NO HARM |
| qwen35_2b | nothink | 300 | 0.677 | 0.717 | -0.040 | [-0.090, +0.010] | 21 / 33 | 0.180 | +0.003 |  |
| qwen35_2b | think | 300 | 0.353 | 0.437 | -0.083 | [-0.140, -0.027] | 29 / 54 | 0.277 | +0.100 | HARM |
| qwen3_4b | nothink | 300 | 0.847 | 0.833 | +0.013 | [-0.020, +0.050] | 17 / 13 | 0.100 | -0.013 |  |
| qwen3_4b | think | 300 | 0.930 | 0.930 | +0.000 | [-0.023, +0.023] | 6 / 6 | 0.040 | +0.000 | NO HARM |
| qwen3_1.7b | nothink | 300 | 0.757 | 0.757 | +0.000 | [-0.043, +0.043] | 24 / 24 | 0.160 | +0.003 |  |
| qwen3_1.7b | think | 300 | 0.873 | 0.887 | -0.013 | [-0.043, +0.017] | 8 / 12 | 0.067 | +0.000 | NO HARM |
