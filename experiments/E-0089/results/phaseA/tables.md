
## T_hi = 6.3766 GiB (project formula, n = 16384, payload not measured peak; uniform arm None; finished in every arm of this tier and fp16, post-treatment: n = 190)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 200 | 93.0 | 2.5% | 5936 / 4884 | 95.8 | 10.77 | -0.142 | - | - | {'correct': 186, 'wrong_answer': 9, 'cap_open_think': 5} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 285.6 | 200 | 89.5 | 3.5% | 6230 / 4762 | 93.2 | 9.00 | -0.158 | -3.5 [-7.0, -0.5] 2/9 p=0.065 | - | {'correct': 179, 'wrong_answer': 14, 'cap_after_think': 1, 'cap_open_think': 6} | 0 |

| arm | Level 3 | Level 4 | Level 5 |
|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 |
| w4kv2 | 91.4 | 90.2 | 87.0 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| w4kv2 | 100 | 95 | 86 | 74 | 100 | 100 | 65 |

## T_mid = 6.2371 GiB (project formula, n = 16384, payload not measured peak; uniform arm None; finished in every arm of this tier and fp16, post-treatment: n = 190)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 200 | 93.0 | 2.5% | 5936 / 4884 | 95.8 | 10.77 | -0.142 | - | - | {'correct': 186, 'wrong_answer': 9, 'cap_open_think': 5} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 142.8 | 200 | 89.5 | 3.5% | 6230 / 4762 | 93.2 | 9.00 | -0.158 | -3.5 [-7.0, -0.5] 2/9 p=0.065 | - | {'correct': 179, 'wrong_answer': 14, 'cap_after_think': 1, 'cap_open_think': 6} | 0 |

| arm | Level 3 | Level 4 | Level 5 |
|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 |
| w4kv2 | 91.4 | 90.2 | 87.0 |

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| fp16 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| w4kv2 | 100 | 95 | 86 | 74 | 100 | 100 | 65 |

## Seconds per item (wall of the shard / items; batch in the row)

| arm | shard | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|
| fp16 | 1/2 | 100 | 24 | 16.6 | 71 |
| fp16 | 0/2 | 100 | 24 | 18.3 | 71 |
| w4kv2 | 0/2 | 100 | 24 | 19.6 | 71 |
| w4kv2 | 1/2 | 100 | 24 | 21.6 | 71 |
