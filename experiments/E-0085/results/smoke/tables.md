
## math / math  (finished in every arm, post-treatment: n = 1)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2 | 50.0 | 50% | 9082 / 9082 | 100.0 | 12.50 | 0.042 | -0.127 | - | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'correct': 1, 'cap_open_think': 1} loops 0 |
| w4kv4 | 2 | 100.0 | 0% | 8914 / 8914 | 100.0 | 10.50 | 0.051 | -0.144 | +50.0 [+0.0, +100.0] 1/0 | - | - | {'correct': 2} loops 0 |
| w4kv3 | 2 | 100.0 | 0% | 9135 / 9135 | 100.0 | 11.06 | 0.044 | -0.133 | +50.0 [+0.0, +100.0] 1/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv2 | 2 | 100.0 | 0% | 8283 / 8283 | 100.0 | 9.16 | 0.054 | -0.165 | +50.0 [+0.0, +100.0] 1/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| knap5.155 | 2 | 50.0 | 50% | 9326 / 9326 | 100.0 | 9.50 | 0.050 | -0.143 | +0.0 [+0.0, +0.0] 0/0 | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'correct': 1, 'cap_open_think': 1} loops 1 |
| grid5.155 | 2 | 50.0 | 0% | 6372 / 6372 | 100.0 | 7.31 | 0.059 | -0.184 | +0.0 [+0.0, +0.0] 0/0 | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'correct': 1, 'wrong_answer': 1} loops 0 |

| arm | Level 2 | Level 5 |
|---|---|---|
| fp16 | 100.0 | 0.0 |
| w4kv4 | 100.0 | 100.0 |
| w4kv3 | 100.0 | 100.0 |
| w4kv2 | 100.0 | 100.0 |
| knap5.155 | 100.0 | 0.0 |
| grid5.155 | 100.0 | 0.0 |

| arm | algebra | intermediate_algebra |
|---|---|---|
| fp16 | 100 (n1) | 0 (n1) |
| w4kv4 | 100 (n1) | 100 (n1) |
| w4kv3 | 100 (n1) | 100 (n1) |
| w4kv2 | 100 (n1) | 100 (n1) |
| knap5.155 | 100 (n1) | 0 (n1) |
| grid5.155 | 100 (n1) | 0 (n1) |

## long_think / vt  (finished in every arm, post-treatment: n = 2)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2 | 100.0 | 0% | 841 / 841 | 100.0 | 12.25 | 0.034 | -0.103 | - | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv4 | 2 | 100.0 | 0% | 864 / 864 | 100.0 | 11.56 | 0.046 | -0.144 | +0.0 [+0.0, +0.0] 0/0 | - | - | {'correct': 2} loops 0 |
| w4kv3 | 2 | 100.0 | 0% | 978 / 978 | 100.0 | 11.38 | 0.051 | -0.132 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv2 | 2 | 100.0 | 0% | 1115 / 1115 | 100.0 | 8.47 | 0.046 | -0.164 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| knap5.155 | 2 | 90.0 | 0% | 1600 / 1600 | 90.0 | 5.00 | 0.078 | -0.226 | -10.0 [-20.0, +0.0] 0/1 | -10.0 [-20.0, +0.0] 0/1 | 63 | {'correct': 1, 'partial': 1} loops 0 |
| grid5.155 | 2 | 100.0 | 0% | 1563 / 1563 | 100.0 | 9.94 | 0.052 | -0.148 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |

## long_think / json_kv  (finished in every arm, post-treatment: n = 2)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2 | 100.0 | 0% | 1260 / 1260 | 100.0 | 22.32 | 0.027 | -0.083 | - | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv4 | 2 | 100.0 | 0% | 1080 / 1080 | 100.0 | 25.25 | 0.017 | -0.049 | +0.0 [+0.0, +0.0] 0/0 | - | - | {'correct': 2} loops 0 |
| w4kv3 | 2 | 100.0 | 0% | 1072 / 1072 | 100.0 | 22.75 | 0.030 | -0.079 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv2 | 2 | 50.0 | 0% | 1680 / 1680 | 50.0 | 19.69 | 0.036 | -0.096 | -50.0 [-100.0, +0.0] 0/1 | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'correct': 1, 'wrong': 1} loops 0 |
| knap5.155 | 2 | 100.0 | 0% | 1097 / 1097 | 100.0 | 22.84 | 0.019 | -0.082 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| grid5.155 | 2 | 0.0 | 0% | 1271 / 1271 | 0.0 | 15.50 | 0.061 | -0.157 | -100.0 [-100.0, -100.0] 0/2 | -100.0 [-100.0, -100.0] 0/2 | 0 | {'wrong': 2} loops 0 |

## long_nothink / vt  (finished in every arm, post-treatment: n = 0)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2 | 100.0 | 0% | 16 / 16 | nan | 17.88 | 0.000 | -0.016 | - | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv4 | 2 | 100.0 | 0% | 16 / 16 | nan | 15.37 | 0.000 | -0.034 | +0.0 [+0.0, +0.0] 0/0 | - | - | {'correct': 2} loops 0 |
| w4kv3 | 2 | 100.0 | 0% | 16 / 16 | nan | 15.62 | 0.000 | -0.029 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv2 | 2 | 90.0 | 0% | 16 / 16 | nan | 14.09 | 0.031 | -0.069 | -10.0 [-20.0, +0.0] 0/1 | -10.0 [-20.0, +0.0] 0/1 | 63 | {'correct': 1, 'partial': 1} loops 0 |
| knap5.155 | 2 | 90.0 | 100% | 60 / 60 | nan | 6.75 | 0.067 | -0.142 | -10.0 [-20.0, +0.0] 0/1 | -10.0 [-20.0, +0.0] 0/1 | 63 | {'cap_correct': 1, 'cap_wrong': 1} loops 0 |
| grid5.155 | 2 | 80.0 | 50% | 39 / 39 | nan | 9.65 | 0.075 | -0.187 | -20.0 [-20.0, -20.0] 0/2 | -20.0 [-20.0, -20.0] 0/2 | 0 | {'partial': 1, 'cap_wrong': 1} loops 0 |

## long_nothink / json_kv  (finished in every arm, post-treatment: n = 0)

| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2 | 100.0 | 0% | 32 / 32 | nan | 23.09 | 0.000 | -0.016 | - | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv4 | 2 | 100.0 | 0% | 32 / 32 | nan | 21.22 | 0.000 | -0.017 | +0.0 [+0.0, +0.0] 0/0 | - | - | {'correct': 2} loops 0 |
| w4kv3 | 2 | 100.0 | 0% | 32 / 32 | nan | 21.81 | 0.000 | -0.019 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'correct': 2} loops 0 |
| w4kv2 | 2 | 50.0 | 50% | 67 / 67 | nan | 13.28 | 0.054 | -0.157 | -50.0 [-100.0, +0.0] 0/1 | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'wrong': 1, 'cap_correct': 1} loops 0 |
| knap5.155 | 2 | 100.0 | 100% | 100 / 100 | nan | 24.72 | 0.015 | -0.023 | +0.0 [+0.0, +0.0] 0/0 | +0.0 [+0.0, +0.0] 0/0 | 0 | {'cap_correct': 2} loops 0 |
| grid5.155 | 2 | 50.0 | 50% | 66 / 66 | nan | 26.00 | 0.020 | -0.054 | -50.0 [-100.0, +0.0] 0/1 | -50.0 [-100.0, +0.0] 0/1 | 1568 | {'correct': 1, 'cap_wrong': 1} loops 0 |

## Seconds per item (wall of the endpoint / items; batch size in the row)

| arm | endpoint | cap | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|---|
| fp16 | math | 16384 | 2 | 2 | 285.1 | 20 |
| fp16 | long_nothink | 60 | 2 | 2 | 3.3 | 32 |
| fp16 | long_nothink | 100 | 2 | 2 | 3.9 | 32 |
| w4kv4 | math | 16384 | 2 | 2 | 292.3 | 20 |
| w4kv4 | long_nothink | 60 | 2 | 2 | 3.4 | 32 |
| w4kv4 | long_nothink | 100 | 2 | 2 | 4.0 | 32 |
| w4kv4 | long_think | 8192 | 4 | 4 | 26.6 | 45 |
| fp16 | long_think | 8192 | 4 | 4 | 78.3 | 45 |
| w4kv3 | math | 16384 | 2 | 2 | 301.3 | 20 |
| w4kv3 | long_nothink | 60 | 2 | 2 | 3.4 | 32 |
| w4kv3 | long_nothink | 100 | 2 | 2 | 4.0 | 32 |
| grid5.155 | math | 16384 | 2 | 2 | 379.8 | 20 |
| grid5.155 | long_nothink | 60 | 2 | 2 | 10.3 | 32 |
| grid5.155 | long_nothink | 100 | 2 | 2 | 13.7 | 32 |
| w4kv3 | long_think | 8192 | 4 | 4 | 28.5 | 45 |
| w4kv2 | math | 16384 | 2 | 2 | 562.4 | 20 |
| knap5.155 | long_nothink | 60 | 2 | 2 | 10.1 | 32 |
| w4kv2 | long_nothink | 60 | 2 | 2 | 6.9 | 32 |
| grid5.155 | long_think | 8192 | 4 | 4 | 84.0 | 45 |
| w4kv2 | long_nothink | 100 | 2 | 2 | 8.3 | 32 |
| knap5.155 | long_nothink | 100 | 2 | 2 | 13.3 | 32 |
| w4kv2 | long_think | 8192 | 4 | 4 | 52.2 | 45 |
| knap5.155 | long_think | 8192 | 4 | 4 | 86.8 | 45 |
| knap5.155 | math | 16384 | 2 | 2 | 532.9 | 20 |
