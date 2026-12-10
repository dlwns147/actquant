## 1. Per arm
| arm | group | n | acc | cap | loop | tokens mean | median | unfinished at T_s | failure types | margin median | entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kv4 | all | 120 | 0.458 | 0.542 | 0.000 | 12544 | 16384 | 0.725 | {'cap_open_think': 62, 'cap_after_think': 3} | 6.13 | 0.393 |
| kv2 | all | 120 | 0.325 | 0.667 | 0.000 | 13519 | 16384 | 0.775 | {'cap_open_think': 77, 'cap_after_think': 3, 'wrong_answer': 1} | 5.85 | 0.405 |
| prog | all | 120 | 0.433 | 0.567 | 0.000 | 12562 | 16384 | 0.725 | {'cap_open_think': 67, 'cap_after_think': 1} | 6.10 | 0.395 |
| kv4 | Level 4 | 53 | 0.491 | 0.509 | 0.000 | 11807 | 16384 | 0.642 | {'cap_open_think': 26, 'cap_after_think': 1} | 6.30 | 0.392 |
| kv2 | Level 4 | 53 | 0.415 | 0.566 | 0.000 | 12283 | 16384 | 0.679 | {'cap_open_think': 30, 'wrong_answer': 1} | 5.93 | 0.404 |
| prog | Level 4 | 53 | 0.472 | 0.528 | 0.000 | 11715 | 16384 | 0.642 | {'cap_open_think': 28} | 6.26 | 0.392 |
| kv4 | Level 5 | 67 | 0.433 | 0.567 | 0.000 | 13127 | 16384 | 0.791 | {'cap_open_think': 36, 'cap_after_think': 2} | 5.99 | 0.393 |
| kv2 | Level 5 | 67 | 0.254 | 0.746 | 0.000 | 14497 | 16384 | 0.851 | {'cap_open_think': 47, 'cap_after_think': 3} | 5.79 | 0.405 |
| prog | Level 5 | 67 | 0.403 | 0.597 | 0.000 | 13232 | 16384 | 0.791 | {'cap_open_think': 39, 'cap_after_think': 1} | 5.97 | 0.397 |
| kv4 | algebra | 32 | 0.812 | 0.188 | 0.000 | 8640 | 6821 | 0.438 | {'cap_open_think': 6} | 6.90 | 0.349 |
| kv2 | algebra | 32 | 0.594 | 0.406 | 0.000 | 11109 | 11886 | 0.594 | {'cap_open_think': 12, 'cap_after_think': 1} | 6.24 | 0.374 |
| prog | algebra | 32 | 0.750 | 0.250 | 0.000 | 8693 | 6821 | 0.438 | {'cap_open_think': 8} | 6.87 | 0.350 |
| kv4 | counting_and_probability | 12 | 0.250 | 0.750 | 0.000 | 14528 | 16384 | 0.833 | {'cap_open_think': 8, 'cap_after_think': 1} | 4.85 | 0.507 |
| kv2 | counting_and_probability | 12 | 0.250 | 0.750 | 0.000 | 14742 | 16384 | 0.833 | {'cap_open_think': 8, 'cap_after_think': 1} | 4.89 | 0.519 |
| prog | counting_and_probability | 12 | 0.333 | 0.667 | 0.000 | 14124 | 16384 | 0.833 | {'cap_open_think': 7, 'cap_after_think': 1} | 4.96 | 0.501 |
| kv4 | geometry | 18 | 0.222 | 0.778 | 0.000 | 14116 | 16384 | 0.833 | {'cap_open_think': 14} | 5.40 | 0.448 |
| kv2 | geometry | 18 | 0.167 | 0.833 | 0.000 | 14565 | 16384 | 0.833 | {'cap_open_think': 15} | 5.34 | 0.452 |
| prog | geometry | 18 | 0.278 | 0.722 | 0.000 | 13843 | 16384 | 0.833 | {'cap_open_think': 13} | 5.42 | 0.449 |
| kv4 | intermediate_algebra | 21 | 0.000 | 1.000 | 0.000 | 16384 | 16384 | 1.000 | {'cap_open_think': 21} | 6.14 | 0.356 |
| kv2 | intermediate_algebra | 21 | 0.000 | 1.000 | 0.000 | 16384 | 16384 | 1.000 | {'cap_open_think': 21} | 5.57 | 0.386 |
| prog | intermediate_algebra | 21 | 0.000 | 1.000 | 0.000 | 16384 | 16384 | 1.000 | {'cap_open_think': 21} | 6.03 | 0.360 |
| kv4 | number_theory | 15 | 0.467 | 0.533 | 0.000 | 14486 | 16384 | 0.933 | {'cap_open_think': 6, 'cap_after_think': 2} | 5.94 | 0.394 |
| kv2 | number_theory | 15 | 0.133 | 0.800 | 0.000 | 15661 | 16384 | 1.000 | {'cap_open_think': 11, 'cap_after_think': 1, 'wrong_answer': 1} | 5.81 | 0.395 |
| prog | number_theory | 15 | 0.333 | 0.667 | 0.000 | 14772 | 16384 | 0.933 | {'cap_open_think': 10} | 5.78 | 0.400 |
| kv4 | prealgebra | 16 | 0.750 | 0.250 | 0.000 | 9586 | 7994 | 0.438 | {'cap_open_think': 4} | 6.05 | 0.409 |
| kv2 | prealgebra | 16 | 0.625 | 0.375 | 0.000 | 10344 | 8502 | 0.500 | {'cap_open_think': 6} | 6.26 | 0.397 |
| prog | prealgebra | 16 | 0.625 | 0.375 | 0.000 | 9840 | 7994 | 0.438 | {'cap_open_think': 6} | 6.12 | 0.408 |
| kv4 | precalculus | 6 | 0.500 | 0.500 | 0.000 | 14277 | 15672 | 1.000 | {'cap_open_think': 3} | 7.35 | 0.317 |
| kv2 | precalculus | 6 | 0.333 | 0.667 | 0.000 | 13872 | 16384 | 0.833 | {'cap_open_think': 4} | 7.31 | 0.305 |
| prog | precalculus | 6 | 0.667 | 0.333 | 0.000 | 14581 | 14618 | 1.000 | {'cap_open_think': 2} | 7.19 | 0.326 |

### Paired, all problems
| pair | group | diff [95% CI] | x only | y only |
|---|---|---|---|---|
| kv4-kv2 | all | +0.133 [+0.058, +0.208] | 19 | 3 |
| prog-kv2 | all | +0.108 [+0.033, +0.183] | 17 | 4 |
| kv4-prog | all | +0.025 [-0.025, +0.075] | 6 | 3 |
| kv4-kv2 | Level 4 | +0.075 [-0.019, +0.189] | 6 | 2 |
| prog-kv2 | Level 4 | +0.057 [-0.038, +0.151] | 5 | 2 |
| kv4-prog | Level 4 | +0.019 [-0.038, +0.094] | 2 | 1 |
| kv4-kv2 | Level 5 | +0.179 [+0.090, +0.284] | 13 | 1 |
| prog-kv2 | Level 5 | +0.149 [+0.045, +0.254] | 12 | 2 |
| kv4-prog | Level 5 | +0.030 [-0.045, +0.104] | 4 | 2 |
| kv4-kv2 | algebra | +0.219 [+0.062, +0.406] | 8 | 1 |
| prog-kv2 | algebra | +0.156 [+0.000, +0.312] | 6 | 1 |
| kv4-prog | algebra | +0.062 [+0.000, +0.156] | 2 | 0 |
| kv4-kv2 | counting_and_probability | +0.000 [-0.250, +0.250] | 1 | 1 |
| prog-kv2 | counting_and_probability | +0.083 [-0.167, +0.333] | 2 | 1 |
| kv4-prog | counting_and_probability | -0.083 [-0.250, +0.000] | 0 | 1 |
| kv4-kv2 | geometry | +0.056 [-0.111, +0.222] | 2 | 1 |
| prog-kv2 | geometry | +0.111 [+0.000, +0.278] | 2 | 0 |
| kv4-prog | geometry | -0.056 [-0.167, +0.000] | 0 | 1 |
| kv4-kv2 | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-kv2 | number_theory | +0.333 [+0.133, +0.600] | 5 | 0 |
| prog-kv2 | number_theory | +0.200 [-0.067, +0.467] | 4 | 1 |
| kv4-prog | number_theory | +0.133 [+0.000, +0.333] | 2 | 0 |
| kv4-kv2 | prealgebra | +0.125 [+0.000, +0.312] | 2 | 0 |
| prog-kv2 | prealgebra | +0.000 [-0.188, +0.188] | 1 | 1 |
| kv4-prog | prealgebra | +0.125 [+0.000, +0.312] | 2 | 0 |
| kv4-kv2 | precalculus | +0.167 [+0.000, +0.500] | 1 | 0 |
| prog-kv2 | precalculus | +0.333 [+0.000, +0.667] | 2 | 0 |
| kv4-prog | precalculus | -0.167 [-0.500, +0.000] | 0 | 1 |

prog == kv4 token-for-token through T_s+1: 120 of 120

## 2. Survivors (n_tokens > T_s in KV4 and KV2)
| T_s | set | eligible | rate | proj/450 | acc kv4 | acc prog | acc kv2 | ceiling kv4-kv2 | gain prog-kv2 | kv2 failures | prog failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 registered | all | 83 | 0.692 | 311 | 0.229 | 0.193 | 0.096 | +0.133 [+0.048, +0.217] (13/2) | +0.096 [+0.012, +0.181] (11/3) | {'cap_open_think': 72, 'cap_after_think': 2, 'wrong_answer': 1} | {'cap_open_think': 66, 'cap_after_think': 1} |
| 8192 registered | Level 4 | 31 | 0.585 | 263 | 0.161 | 0.129 | 0.097 | +0.065 [-0.065, +0.194] (3/1) | +0.032 [-0.065, +0.161] (2/1) | {'cap_open_think': 27, 'wrong_answer': 1} | {'cap_open_think': 27} |
| 8192 registered | Level 5 | 52 | 0.776 | 349 | 0.269 | 0.231 | 0.096 | +0.173 [+0.058, +0.288] (10/1) | +0.135 [+0.019, +0.269] (9/2) | {'cap_open_think': 45, 'cap_after_think': 2} | {'cap_open_think': 39, 'cap_after_think': 1} |
| 8192 registered | algebra | 13 | 0.406 | 183 | 0.538 | 0.385 | 0.231 | +0.308 [+0.000, +0.615] (5/1) | +0.154 [-0.154, +0.462] (3/1) | {'cap_open_think': 10} | {'cap_open_think': 8} |
| 8192 registered | counting_and_probability | 10 | 0.833 | 375 | 0.100 | 0.200 | 0.100 | +0.000 [-0.300, +0.300] (1/1) | +0.100 [-0.200, +0.400] (2/1) | {'cap_open_think': 8, 'cap_after_think': 1} | {'cap_open_think': 7, 'cap_after_think': 1} |
| 8192 registered | geometry | 14 | 0.778 | 350 | 0.071 | 0.071 | 0.000 | +0.071 [+0.000, +0.214] (1/0) | +0.071 [+0.000, +0.214] (1/0) | {'cap_open_think': 14} | {'cap_open_think': 13} |
| 8192 registered | intermediate_algebra | 21 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 21} | {'cap_open_think': 21} |
| 8192 registered | number_theory | 14 | 0.933 | 420 | 0.429 | 0.286 | 0.143 | +0.286 [+0.071, +0.500] (4/0) | +0.143 [-0.143, +0.429] (3/1) | {'cap_open_think': 10, 'cap_after_think': 1, 'wrong_answer': 1} | {'cap_open_think': 10} |
| 8192 registered | prealgebra | 6 | 0.375 | 169 | 0.333 | 0.167 | 0.167 | +0.167 [+0.000, +0.500] (1/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 5} | {'cap_open_think': 5} |
| 8192 registered | precalculus | 5 | 0.833 | 375 | 0.400 | 0.600 | 0.200 | +0.200 [+0.000, +0.600] (1/0) | +0.400 [+0.000, +0.800] (2/0) | {'cap_open_think': 4} | {'cap_open_think': 2} |
| 6000 post hoc (6K); prog still shrinks at 8192 | all | 95 | 0.792 | 356 | 0.316 | 0.295 | 0.168 | +0.147 [+0.063, +0.242] (17/3) | +0.126 [+0.042, +0.211] (15/3) | {'cap_open_think': 76, 'cap_after_think': 2, 'wrong_answer': 1} | {'cap_open_think': 66, 'cap_after_think': 1} |
| 6000 post hoc (6K); prog still shrinks at 8192 | Level 4 | 38 | 0.717 | 323 | 0.289 | 0.289 | 0.184 | +0.105 [-0.026, +0.237] (6/2) | +0.105 [+0.000, +0.237] (5/1) | {'cap_open_think': 30, 'wrong_answer': 1} | {'cap_open_think': 27} |
| 6000 post hoc (6K); prog still shrinks at 8192 | Level 5 | 57 | 0.851 | 383 | 0.333 | 0.298 | 0.158 | +0.175 [+0.070, +0.281] (11/1) | +0.140 [+0.035, +0.263] (10/2) | {'cap_open_think': 46, 'cap_after_think': 2} | {'cap_open_think': 39, 'cap_after_think': 1} |
| 6000 post hoc (6K); prog still shrinks at 8192 | algebra | 17 | 0.531 | 239 | 0.647 | 0.529 | 0.353 | +0.294 [+0.000, +0.588] (6/1) | +0.176 [-0.059, +0.412] (4/1) | {'cap_open_think': 11} | {'cap_open_think': 8} |
| 6000 post hoc (6K); prog still shrinks at 8192 | counting_and_probability | 11 | 0.917 | 412 | 0.182 | 0.273 | 0.182 | +0.000 [-0.273, +0.273] (1/1) | +0.091 [-0.182, +0.364] (2/1) | {'cap_open_think': 8, 'cap_after_think': 1} | {'cap_open_think': 7, 'cap_after_think': 1} |
| 6000 post hoc (6K); prog still shrinks at 8192 | geometry | 16 | 0.889 | 400 | 0.125 | 0.188 | 0.062 | +0.062 [-0.125, +0.250] (2/1) | +0.125 [+0.000, +0.312] (2/0) | {'cap_open_think': 15} | {'cap_open_think': 13} |
| 6000 post hoc (6K); prog still shrinks at 8192 | intermediate_algebra | 21 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 21} | {'cap_open_think': 21} |
| 6000 post hoc (6K); prog still shrinks at 8192 | number_theory | 15 | 1.000 | 450 | 0.467 | 0.333 | 0.133 | +0.333 [+0.133, +0.600] (5/0) | +0.200 [-0.067, +0.467] (4/1) | {'cap_open_think': 11, 'cap_after_think': 1, 'wrong_answer': 1} | {'cap_open_think': 10} |
| 6000 post hoc (6K); prog still shrinks at 8192 | prealgebra | 9 | 0.562 | 253 | 0.556 | 0.444 | 0.333 | +0.222 [+0.000, +0.556] (2/0) | +0.111 [+0.000, +0.333] (1/0) | {'cap_open_think': 6} | {'cap_open_think': 5} |
| 6000 post hoc (6K); prog still shrinks at 8192 | precalculus | 6 | 1.000 | 450 | 0.500 | 0.667 | 0.333 | +0.167 [+0.000, +0.500] (1/0) | +0.333 [+0.000, +0.667] (2/0) | {'cap_open_think': 4} | {'cap_open_think': 2} |

## 3. KV bytes per sequence
mean prompt 109 tokens. KV4 at 8K (prog max before the shrink) 82.03 MiB; after the shrink 49.78; KV2 at 16K 97.78; KV4 at 16K 162.03. prog whole-run peak 97.78. Largest T_s with KV4 peak <= KV2 16K peak: 9818.
packed real cache (longest prompt of the batch):
| arm | at | T | bits | packed B | formula B | codes | scales | FP window |
|---|---|---|---|---|---|---|---|---|
| kv4 | at_Ts | 8677 | 4 | 89686016 | 89686016 | 70778880 | 17694720 | 1212416 |
| kv4 | at_cap | 16868 | 4 | 173539328 | 173539328 | 137887744 | 34471936 | 1179648 |
| kv4 | at_Ts | 8456 | 4 | 87490560 | 87490560 | 68943872 | 17235968 | 1310720 |
| kv4 | at_cap | 16647 | 4 | 171343872 | 171343872 | 136052736 | 34013184 | 1277952 |
| kv2 | at_Ts | 8677 | 2 | 54296576 | 54296576 | 35389440 | 17694720 | 1212416 |
| kv2 | at_cap | 16868 | 2 | 104595456 | 104595456 | 68943872 | 34471936 | 1179648 |
| kv2 | at_Ts | 8456 | 2 | 53018624 | 53018624 | 34471936 | 17235968 | 1310720 |
| kv2 | at_cap | 16647 | 2 | 103317504 | 103317504 | 68026368 | 34013184 | 1277952 |
| prog | at_Ts | 8677 | 4 | 89686016 | 89686016 | 70778880 | 17694720 | 1212416 |
| prog | after_shrink | 8677 | 2 | 54296576 | 54296576 | 35389440 | 17694720 | 1212416 |
| prog | at_cap | 16868 | 2 | 104595456 | 104595456 | 68943872 | 34471936 | 1179648 |
| prog | at_Ts | 8456 | 4 | 87490560 | 87490560 | 68943872 | 17235968 | 1310720 |
| prog | after_shrink | 8456 | 2 | 53018624 | 53018624 | 34471936 | 17235968 | 1310720 |
| prog | at_cap | 16647 | 2 | 103317504 | 103317504 | 68026368 | 34013184 | 1277952 |

## 4. Precision and cost
{"proxy": "paired sd of prog - kv2 on joint survivors", "sd": 0.4016568682201538, "eligible_450": 311.25, "half_width": 0.04462277646927804, "eligible_needed_for_0p027": 850.1489245146802, "cost_450x4_gpu_h": 13.965612413485843}

## Decision rule
{"ceiling": 0.13253012048192772, "ceiling_lt_0p08": false, "proj_eligible": 311.25, "proj_lt_120": false, "outcome": "survivor-efficacy question only"}
