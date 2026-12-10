
## B_hi  (uniform arm w4kv2; finished in every arm of this budget and fp16, post-treatment: n = 3)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 3 | 100.0 | 0.0% | 5592 / 5670 | 100.0 | 10.92 | -0.135 | - | - | {'correct': 3} | 0 |
| w4kv2 | uniform | 6.098 | 0.0 | 3 | 100.0 | 0.0% | 4355 / 4587 | 100.0 | 10.00 | -0.150 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | - | {'correct': 3} | 0 |

| arm | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| fp16 | 100.0 | 100.0 | 100.0 |
| w4kv2 | 100.0 | 100.0 | 100.0 |

| arm | algebra | intermediate_algebra | precalculus |
|---|---|---|---|
| fp16 | 100 | 100 | 100 |
| w4kv2 | 100 | 100 | 100 |

## B_mid  (uniform arm u_mid; finished in every arm of this budget and fp16, post-treatment: n = 2)

| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | - | - | 3 | 100.0 | 0.0% | 5592 / 5670 | 100.0 | 10.92 | -0.135 | - | - | {'correct': 3} | 0 |
| u_mid | uniform | 5.155 | 0.3 | 3 | 66.7 | 33.3% | 7328 / 4468 | 100.0 | 6.08 | -0.208 | -33.3 [-100.0, +0.0] 0/1 p=1.000 | - | {'correct': 2, 'cap_after_think': 1} | 0 |
| knap_mid | knapsack | 5.155 | 0.0 | 3 | 66.7 | 0.0% | 4723 / 5129 | 100.0 | 5.96 | -0.189 | -33.3 [-100.0, +0.0] 0/1 p=1.000 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | {'correct': 2, 'no_boxed': 1} | 0 |
| grid_mid | grid | 5.153 | 1.7 | 3 | 66.7 | 0.0% | 6661 / 4466 | 100.0 | 6.21 | -0.194 | -33.3 [-100.0, +0.0] 0/1 p=1.000 | +0.0 [+0.0, +0.0] 0/0 p=1.000 | {'correct': 2, 'no_boxed': 1} | 0 |

| arm | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| fp16 | 100.0 | 100.0 | 100.0 |
| u_mid | 100.0 | 100.0 | 0.0 |
| knap_mid | 100.0 | 100.0 | 0.0 |
| grid_mid | 100.0 | 100.0 | 0.0 |

| arm | algebra | intermediate_algebra | precalculus |
|---|---|---|---|
| fp16 | 100 | 100 | 100 |
| u_mid | 100 | 100 | 0 |
| knap_mid | 100 | 100 | 0 |
| grid_mid | 100 | 100 | 0 |
- knap_mid: fewer bits than uniform at {'W mlp.down_proj 2b': 9, 'W mlp.gate_proj 2b': 17, 'W mlp.up_proj 2b': 9, 'K prune64': 11}; items lost vs uniform {'lost': 0, 'by_type': {}}
- grid_mid: fewer bits than uniform at {'W self_attn.q_proj 2b': 1, 'W self_attn.o_proj 2b': 2, 'W mlp.gate_proj 2b': 15, 'W mlp.up_proj 2b': 15, 'W mlp.down_proj 2b': 12, 'K prune64': 14}; items lost vs uniform {'lost': 0, 'by_type': {}}

## Seconds per item (wall of the shard / items; batch in the row)

| arm | shard | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|
| fp16 | 0/1 | 3 | 3 | 63.3 | 22 |
| w4kv2 | 0/1 | 3 | 3 | 72.9 | 22 |
| knap_mid | 0/1 | 3 | 3 | 70.6 | 22 |
| u_mid | 0/1 | 3 | 3 | 210.8 | 22 |
| grid_mid | 0/1 | 3 | 3 | 163.4 | 22 |
