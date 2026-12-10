
## math / math  (finished in every arm, post-treatment: n = 71)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 100 | 84.0 | 7% | 7014 / 5802 | 90.1 | 10.30 | 0.051 | -0.150 | - | +0.0 [-5.0, +5.0] 3/3 | 191 | {'correct': 84, 'wrong_answer': 9, 'cap_open_think': 7} loops 0 |
| w4kv4 | 100 | 84.0 | 6% | 7077 / 5874 | 90.1 | 9.51 | 0.053 | -0.156 | +0.0 [-5.0, +5.0] 3/3 | - | - | {'correct': 84, 'wrong_answer': 10, 'cap_after_think': 2, 'cap_open_think': 4} loops 0 |
| w4kv3 | 100 | 84.0 | 7% | 6863 / 6026 | 90.1 | 9.65 | 0.053 | -0.154 | +0.0 [-5.0, +5.0] 3/3 | +0.0 [-5.0, +5.0] 3/3 | 191 | {'correct': 84, 'wrong_answer': 9, 'cap_after_think': 2, 'cap_open_think': 5} loops 1 |
| w4kv2 | 100 | 85.0 | 7% | 7011 / 6370 | 91.5 | 8.78 | 0.056 | -0.165 | +1.0 [-4.0, +6.0] 4/3 | +1.0 [-3.0, +6.0] 3/2 | 159 | {'correct': 85, 'wrong_answer': 8, 'cap_open_think': 7} loops 0 |
| knap5.155 | 100 | 74.0 | 17% | 8256 / 6764 | 90.1 | 7.53 | 0.061 | -0.178 | -10.0 [-17.0, -3.0] 2/12 | -10.0 [-18.0, -2.0] 3/13 | 476 | {'correct': 74, 'wrong_answer': 9, 'cap_open_think': 16, 'cap_after_think': 1} loops 6 |
| grid5.155 | 100 | 67.0 | 22% | 8747 / 7676 | 85.9 | 6.88 | 0.064 | -0.189 | -17.0 [-26.0, -9.0] 2/19 | -17.0 [-25.0, -9.0] 2/19 | 574 | {'correct': 67, 'wrong_answer': 11, 'cap_open_think': 21, 'cap_after_think': 1} loops 4 |

| arm | Level 4 | Level 5 |
|---|---|---|
| fp16 | 88.4 | 80.7 |
| w4kv4 | 90.7 | 78.9 |
| w4kv3 | 88.4 | 80.7 |
| w4kv2 | 88.4 | 82.5 |
| knap5.155 | 86.0 | 64.9 |
| grid5.155 | 69.8 | 64.9 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 95 (n22) | 92 (n12) | 80 (n15) | 69 (n16) | 100 (n9) | 85 (n13) | 69 (n13) |
| w4kv4 | 95 (n22) | 100 (n12) | 80 (n15) | 69 (n16) | 100 (n9) | 85 (n13) | 62 (n13) |
| w4kv3 | 95 (n22) | 100 (n12) | 80 (n15) | 62 (n16) | 89 (n9) | 92 (n13) | 69 (n13) |
| w4kv2 | 95 (n22) | 100 (n12) | 80 (n15) | 69 (n16) | 100 (n9) | 100 (n13) | 54 (n13) |
| knap5.155 | 91 (n22) | 50 (n12) | 73 (n15) | 62 (n16) | 78 (n9) | 100 (n13) | 54 (n13) |
| grid5.155 | 91 (n22) | 50 (n12) | 53 (n15) | 50 (n16) | 78 (n9) | 85 (n13) | 54 (n13) |

## long_think / vt  (finished in every arm, post-treatment: n = 40)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 50 | 99.6 | 0% | 986 / 880 | 99.5 | 12.04 | 0.043 | -0.127 | - | -0.4 [-1.2, +0.0] 0/1 | 3 | {'correct': 49, 'partial': 1} loops 0 |
| w4kv4 | 50 | 100.0 | 0% | 998 / 948 | 100.0 | 10.85 | 0.051 | -0.144 | +0.4 [+0.0, +1.2] 1/0 | - | - | {'correct': 50} loops 0 |
| w4kv3 | 50 | 100.0 | 0% | 969 / 949 | 100.0 | 10.83 | 0.050 | -0.142 | +0.4 [+0.0, +1.2] 1/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 50} loops 0 |
| w4kv2 | 50 | 97.6 | 2% | 1281 / 1017 | 99.5 | 9.36 | 0.056 | -0.157 | -2.0 [-6.8, +0.8] 1/2 | -2.4 [-6.8, +0.0] 0/2 | 65 | {'correct': 48, 'partial': 1, 'cap_open_think': 1} loops 1 |
| knap5.155 | 50 | 94.4 | 4% | 1630 / 1354 | 98.5 | 8.47 | 0.061 | -0.173 | -5.2 [-11.6, -0.4] 1/6 | -5.6 [-11.6, -0.8] 0/6 | 129 | {'correct': 44, 'partial': 4, 'cap_open_think': 2} loops 2 |
| grid5.155 | 50 | 85.2 | 14% | 2652 / 1598 | 99.0 | 9.79 | 0.051 | -0.151 | -14.4 [-24.8, -5.6] 1/9 | -14.8 [-24.8, -6.0] 0/9 | 384 | {'correct': 41, 'partial': 2, 'cap_open_think': 7} loops 9 |

## long_think / json_kv  (finished in every arm, post-treatment: n = 47)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 50 | 98.0 | 2% | 1290 / 1030 | 100.0 | 23.61 | 0.023 | -0.069 | - | +8.0 [+2.0, +16.0] 4/0 | 236 | {'correct': 49, 'cap_open_think': 1} loops 2 |
| w4kv4 | 50 | 90.0 | 0% | 1169 / 1047 | 91.5 | 23.91 | 0.024 | -0.069 | -8.0 [-16.0, -2.0] 0/4 | - | - | {'correct': 45, 'wrong': 5} loops 0 |
| w4kv3 | 50 | 84.0 | 0% | 1269 / 1138 | 83.0 | 23.22 | 0.026 | -0.078 | -14.0 [-26.0, -4.0] 1/8 | -6.0 [-20.0, +6.0] 4/7 | 693 | {'correct': 42, 'wrong': 8} loops 0 |
| w4kv2 | 50 | 40.0 | 2% | 2287 / 2112 | 40.4 | 16.57 | 0.035 | -0.100 | -58.0 [-72.0, -44.0] 0/29 | -50.0 [-64.0, -34.0] 1/26 | 928 | {'correct': 20, 'wrong': 29, 'cap_open_think': 1} loops 28 |
| knap5.155 | 50 | 80.0 | 2% | 1626 / 1377 | 83.0 | 18.90 | 0.040 | -0.117 | -18.0 [-30.0, -8.0] 0/9 | -10.0 [-22.0, +2.0] 2/7 | 544 | {'correct': 40, 'wrong': 9, 'cap_open_think': 1} loops 5 |
| grid5.155 | 50 | 48.0 | 0% | 1623 / 1377 | 51.1 | 17.39 | 0.045 | -0.133 | -50.0 [-64.0, -36.0] 0/25 | -42.0 [-56.0, -26.0] 1/22 | 908 | {'correct': 24, 'wrong': 26} loops 5 |

## long_nothink / vt  (finished in every arm, post-treatment: n = 23)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 50 | 99.6 | 0% | 17 / 17 | 100.0 | 18.36 | 0.000 | -0.003 | - | +1.6 [+0.0, +4.8] 1/0 | 41 | {'correct': 49, 'partial': 1} loops 0 |
| w4kv4 | 50 | 98.0 | 2% | 18 / 17 | 100.0 | 15.90 | 0.010 | -0.027 | -1.6 [-4.8, +0.0] 0/1 | - | - | {'correct': 48, 'partial': 1, 'cap_wrong': 1} loops 0 |
| w4kv3 | 50 | 98.4 | 2% | 18 / 17 | 100.0 | 15.86 | 0.011 | -0.027 | -1.2 [-4.8, +1.2] 1/1 | +0.4 [+0.0, +1.2] 1/0 | 3 | {'correct': 48, 'partial': 1, 'cap_correct': 1} loops 0 |
| w4kv2 | 50 | 99.6 | 0% | 17 / 17 | 99.1 | 14.99 | 0.016 | -0.035 | +0.0 [-1.2, +1.2] 1/1 | +1.6 [-0.8, +5.2] 2/1 | 46 | {'correct': 49, 'partial': 1} loops 0 |
| knap5.155 | 50 | 94.8 | 40% | 34 / 18 | 97.4 | 14.04 | 0.040 | -0.087 | -4.8 [-8.8, -1.6] 0/7 | -3.2 [-8.0, +1.6] 1/7 | 100 | {'partial': 3, 'correct': 27, 'cap_correct': 15, 'cap_wrong': 5} loops 3 |
| grid5.155 | 50 | 98.4 | 20% | 26 / 18 | 100.0 | 15.40 | 0.047 | -0.081 | -1.2 [-2.8, +0.4] 1/4 | +0.4 [-2.4, +4.4] 2/4 | 54 | {'correct': 39, 'cap_correct': 7, 'cap_wrong': 3, 'partial': 1} loops 0 |

## long_nothink / json_kv  (finished in every arm, post-treatment: n = 20)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 50 | 98.0 | 0% | 34 / 34 | 95.0 | 21.61 | 0.006 | -0.013 | - | +6.0 [-2.0, +14.0] 4/1 | 309 | {'correct': 49, 'wrong': 1} loops 0 |
| w4kv4 | 50 | 92.0 | 24% | 50 / 34 | 95.0 | 21.58 | 0.010 | -0.017 | -6.0 [-14.0, +2.0] 1/4 | - | - | {'correct': 36, 'wrong': 2, 'cap_correct': 10, 'cap_wrong': 2} loops 0 |
| w4kv3 | 50 | 92.0 | 24% | 50 / 34 | 95.0 | 21.94 | 0.010 | -0.018 | -6.0 [-14.0, +2.0] 1/4 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 37, 'cap_wrong': 3, 'cap_correct': 9, 'wrong': 1} loops 0 |
| w4kv2 | 50 | 68.0 | 32% | 57 / 35 | 75.0 | 19.46 | 0.044 | -0.104 | -30.0 [-44.0, -16.0] 1/16 | -24.0 [-36.0, -12.0] 0/12 | 584 | {'correct': 24, 'wrong': 10, 'cap_correct': 10, 'cap_wrong': 6} loops 0 |
| knap5.155 | 50 | 96.0 | 50% | 69 / 86 | 100.0 | 24.21 | 0.012 | -0.024 | -2.0 [-10.0, +4.0] 1/2 | +4.0 [-6.0, +14.0] 4/2 | 379 | {'correct': 25, 'cap_correct': 23, 'cap_wrong': 2} loops 0 |
| grid5.155 | 50 | 92.0 | 14% | 44 / 34 | 90.0 | 25.09 | 0.007 | -0.022 | -6.0 [-14.0, +2.0] 1/4 | +0.0 [-10.0, +10.0] 3/3 | 384 | {'correct': 39, 'wrong': 4, 'cap_correct': 7} loops 0 |

## Seconds per item (wall of the endpoint / items; batch size in the row)

| arm | endpoint | cap | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|---|
| fp16 | math | 16384 | 100 | 24 | 22.5 | 71 |
| w4kv4 | math | 16384 | 100 | 24 | 23.7 | 71 |
| fp16 | long_nothink | 60 | 50 | 10 | 2.8 | 68 |
| w4kv4 | long_nothink | 60 | 50 | 10 | 2.9 | 68 |
| fp16 | long_nothink | 100 | 50 | 10 | 3.0 | 68 |
| w4kv4 | long_nothink | 100 | 50 | 10 | 3.2 | 68 |
| w4kv4 | long_think | 8192 | 100 | 10 | 12.7 | 79 |
| fp16 | long_think | 8192 | 100 | 10 | 17.1 | 79 |
| w4kv2 | math | 16384 | 100 | 24 | 22.8 | 71 |
| w4kv2 | long_nothink | 60 | 50 | 10 | 2.9 | 68 |
| w4kv3 | math | 16384 | 100 | 24 | 22.5 | 71 |
| w4kv2 | long_nothink | 100 | 50 | 10 | 3.3 | 68 |
| w4kv3 | long_nothink | 60 | 50 | 10 | 2.9 | 68 |
| w4kv3 | long_nothink | 100 | 50 | 10 | 3.2 | 68 |
| w4kv3 | long_think | 8192 | 100 | 10 | 13.3 | 79 |
| w4kv2 | long_think | 8192 | 100 | 10 | 23.1 | 79 |
| knap5.155 | math | 16384 | 100 | 24 | 27.3 | 71 |
| knap5.155 | long_nothink | 60 | 50 | 10 | 3.1 | 68 |
| knap5.155 | long_nothink | 100 | 50 | 10 | 3.5 | 68 |
| grid5.155 | math | 16384 | 100 | 24 | 28.9 | 71 |
| grid5.155 | long_nothink | 60 | 50 | 10 | 3.1 | 68 |
| grid5.155 | long_nothink | 100 | 50 | 10 | 3.3 | 68 |
| knap5.155 | long_think | 8192 | 100 | 10 | 19.0 | 79 |
| grid5.155 | long_think | 8192 | 100 | 10 | 28.2 | 79 |
