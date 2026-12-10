
## T_hi = 6.3766 GiB (project formula, n = 16384, payload not measured peak; uniform arm w4kv4; finished in every arm of this tier and fp16, post-treatment: n = 184)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 200 | 93.0 | 2.5% | 5936 / 4884 | 96.2 | 10.77 | -0.142 | - | - | {'correct': 186, 'wrong_answer': 9, 'cap_open_think': 5} | 0 |
| w4kv4 | uniform (arm 1; = arms 4, 5 at T_hi) | 6.377 | 0.0 | 200 | 91.0 | 4.0% | 5993 / 4712 | 95.1 | 9.76 | -0.150 | -2.0 [-5.5, +1.5] 5/9 p=0.424 | - | {'correct': 182, 'wrong_answer': 10, 'cap_open_think': 8} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 285.6 | 200 | 89.5 | 3.5% | 6230 / 4762 | 93.5 | 9.00 | -0.158 | -3.5 [-7.0, -0.5] 2/9 p=0.065 | -1.5 [-5.5, +2.5] 7/10 p=0.629 | {'correct': 179, 'wrong_answer': 14, 'cap_after_think': 1, 'cap_open_think': 6} | 0 |

| arm | Level 3 | Level 4 | Level 5 |
|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 |
| w4kv4 | 92.9 | 91.8 | 88.4 |
| w4kv2 | 91.4 | 90.2 | 87.0 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| w4kv4 | 100 | 91 | 86 | 83 | 100 | 94 | 78 |
| w4kv2 | 100 | 95 | 86 | 74 | 100 | 100 | 65 |
- w4kv2: fewer bits than uniform at {'K 2b': 36, 'V 2b': 36}; items lost vs uniform {'lost': 10, 'by_type': {'wrong_answer': 5, 'cap_after_think': 1, 'cap_open_think': 4}}

## T_mid = 6.2371 GiB (project formula, n = 16384, payload not measured peak; uniform arm w4kv3; finished in every arm of this tier and fp16, post-treatment: n = 187)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 200 | 93.0 | 2.5% | 5936 / 4884 | 95.7 | 10.77 | -0.142 | - | - | {'correct': 186, 'wrong_answer': 9, 'cap_open_think': 5} | 0 |
| w4kv3 | uniform (arm 1; = arm 5 at T_mid) | 6.237 | 0.0 | 200 | 90.0 | 3.5% | 6148 / 5221 | 94.1 | 9.87 | -0.147 | -3.0 [-6.0, -0.5] 1/7 p=0.070 | - | {'correct': 180, 'wrong_answer': 13, 'cap_open_think': 6, 'cap_after_think': 1} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 142.8 | 200 | 89.5 | 3.5% | 6230 / 4762 | 93.0 | 9.00 | -0.158 | -3.5 [-7.0, -0.5] 2/9 p=0.065 | -0.5 [-4.0, +3.0] 6/7 p=1.000 | {'correct': 179, 'wrong_answer': 14, 'cap_after_think': 1, 'cap_open_think': 6} | 0 |

| arm | Level 3 | Level 4 | Level 5 |
|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 |
| w4kv3 | 92.9 | 88.5 | 88.4 |
| w4kv2 | 91.4 | 90.2 | 87.0 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| w4kv3 | 100 | 91 | 90 | 71 | 100 | 97 | 78 |
| w4kv2 | 100 | 95 | 86 | 74 | 100 | 100 | 65 |
- w4kv2: fewer bits than uniform at {'K 2b': 36, 'V 2b': 36}; items lost vs uniform {'lost': 7, 'by_type': {'wrong_answer': 4, 'cap_open_think': 3}}

## T_lo = 5.1550 GiB (project formula, n = 16384, payload not measured peak; uniform arm None; finished in every arm of this tier and fp16, post-treatment: n = 154)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 200 | 93.0 | 2.5% | 5936 / 4884 | 96.8 | 10.77 | -0.142 | - | - | {'correct': 186, 'wrong_answer': 9, 'cap_open_think': 5} | 0 |
| knap_lo | knapsack | 5.155 | 0.0 | 200 | 82.5 | 12.5% | 7216 / 5330 | 94.2 | 7.38 | -0.175 | -10.5 [-16.0, -5.0] 6/27 p=0.000 | - | {'correct': 165, 'wrong_answer': 10, 'cap_open_think': 24, 'cap_after_think': 1} | 8 |
| grid_lo | grid | 5.153 | 1.7 | 200 | 78.5 | 15.0% | 7674 / 6393 | 94.2 | 7.06 | -0.183 | -14.5 [-20.0, -9.0] 3/32 p=0.000 | - | {'correct': 157, 'wrong_answer': 13, 'cap_open_think': 29, 'cap_after_think': 1} | 11 |

| arm | Level 3 | Level 4 | Level 5 |
|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 |
| knap_lo | 90.0 | 88.5 | 69.6 |
| grid_lo | 82.9 | 78.7 | 73.9 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| knap_lo | 95 | 82 | 67 | 83 | 70 | 91 | 70 |
| grid_lo | 93 | 73 | 76 | 69 | 80 | 86 | 61 |

## Seconds per item (wall of the shard / items; batch in the row)

| arm | shard | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|
| fp16 | 1/2 | 100 | 24 | 16.6 | 71 |
| fp16 | 0/2 | 100 | 24 | 18.3 | 71 |
| w4kv2 | 0/2 | 100 | 24 | 19.6 | 71 |
| w4kv2 | 1/2 | 100 | 24 | 21.6 | 71 |
| w4kv4 | 1/2 | 100 | 24 | 19.9 | 71 |
| w4kv4 | 0/2 | 100 | 24 | 19.2 | 71 |
| knap_lo | 0/2 | 100 | 24 | 21.1 | 71 |
| w4kv3 | 0/2 | 100 | 24 | 19.5 | 71 |
| w4kv3 | 1/2 | 100 | 24 | 18.7 | 71 |
| grid_lo | 0/2 | 100 | 24 | 24.4 | 71 |
| grid_lo | 1/2 | 100 | 24 | 26.1 | 71 |
| knap_lo | 1/2 | 100 | 24 | 27.7 | 71 |
