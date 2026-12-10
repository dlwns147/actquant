
## T_hi = 6.3766 GiB (project formula, n = 16384, payload not measured peak; uniform arm w4kv4; finished in every arm of this tier and fp16, post-treatment: n = 3)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 3 | 100.0 | 0.0% | 5592 / 5670 | 100.0 | 10.92 | -0.135 | - | - | {'correct': 3} | 0 |
| w4kv4 | uniform (arm 1; = arms 4, 5 at T_hi) | 6.377 | 0.0 | 3 | 100.0 | 0.0% | 4486 / 4584 | 100.0 | 9.37 | -0.143 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | - | {'correct': 3} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 285.6 | 3 | 100.0 | 0.0% | 4355 / 4587 | 100.0 | 10.00 | -0.150 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | {'correct': 3} | 0 |

| arm | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| fp16 | 100.0 | 100.0 | 100.0 |
| w4kv4 | 100.0 | 100.0 | 100.0 |
| w4kv2 | 100.0 | 100.0 | 100.0 |

| arm | algebra | intermediate_algebra | precalculus |
|---|---|---|---|
| fp16 | 100 | 100 | 100 |
| w4kv4 | 100 | 100 | 100 |
| w4kv2 | 100 | 100 | 100 |
- w4kv2: fewer bits than uniform at {'K 2b': 36, 'V 2b': 36}; items lost vs uniform {'lost': 0, 'by_type': {}}

## T_mid = 6.2371 GiB (project formula, n = 16384, payload not measured peak; uniform arm w4kv3; finished in every arm of this tier and fp16, post-treatment: n = 3)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 3 | 100.0 | 0.0% | 5592 / 5670 | 100.0 | 10.92 | -0.135 | - | - | {'correct': 3} | 0 |
| w4kv3 | uniform (arm 1; = arm 5 at T_mid) | 6.237 | 0.0 | 3 | 100.0 | 0.0% | 4642 / 5494 | 100.0 | 9.79 | -0.136 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | - | {'correct': 3} | 0 |
| w4kv2 | reference W4+KV2 (family member) | 6.098 | 142.8 | 3 | 100.0 | 0.0% | 4355 / 4587 | 100.0 | 10.00 | -0.150 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | {'correct': 3} | 0 |

| arm | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| fp16 | 100.0 | 100.0 | 100.0 |
| w4kv3 | 100.0 | 100.0 | 100.0 |
| w4kv2 | 100.0 | 100.0 | 100.0 |

| arm | algebra | intermediate_algebra | precalculus |
|---|---|---|---|
| fp16 | 100 | 100 | 100 |
| w4kv3 | 100 | 100 | 100 |
| w4kv2 | 100 | 100 | 100 |
- w4kv2: fewer bits than uniform at {'K 2b': 36, 'V 2b': 36}; items lost vs uniform {'lost': 0, 'by_type': {}}

## T_lo = 5.1550 GiB (project formula, n = 16384, payload not measured peak; uniform arm None; finished in every arm of this tier and fp16, post-treatment: n = 3)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 3 | 100.0 | 0.0% | 5592 / 5670 | 100.0 | 10.92 | -0.135 | - | - | {'correct': 3} | 0 |
| knap_lo | knapsack | 5.155 | 0.0 | 3 | 66.7 | 0.0% | 4723 / 5129 | 66.7 | 5.96 | -0.189 | -33.3 [-100.0, +0.0] 0/1 p=1.000 | - | {'correct': 2, 'no_boxed': 1} | 0 |
| grid_lo | grid | 5.153 | 1.7 | 3 | 66.7 | 0.0% | 6661 / 4466 | 66.7 | 6.21 | -0.194 | -33.3 [-100.0, +0.0] 0/1 p=1.000 | - | {'correct': 2, 'no_boxed': 1} | 0 |

| arm | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| fp16 | 100.0 | 100.0 | 100.0 |
| knap_lo | 100.0 | 100.0 | 0.0 |
| grid_lo | 100.0 | 100.0 | 0.0 |

| arm | algebra | intermediate_algebra | precalculus |
|---|---|---|---|
| fp16 | 100 | 100 | 100 |
| knap_lo | 100 | 100 | 0 |
| grid_lo | 100 | 100 | 0 |

## Seconds per item (wall of the shard / items; batch in the row)

| arm | shard | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|
| fp16 | 0/1 | 3 | 3 | 63.3 | 22 |
| w4kv2 | 0/1 | 3 | 3 | 72.9 | 22 |
| knap_lo | 0/1 | 3 | 3 | 70.6 | 22 |
| u_mid | 0/1 | 3 | 3 | 210.8 | 22 |
| grid_lo | 0/1 | 3 | 3 | 163.4 | 22 |
| w4kv4 | 0/1 | 3 | 3 | 54.7 | 22 |
| w4kv3 | 0/1 | 3 | 3 | 62.0 | 22 |
