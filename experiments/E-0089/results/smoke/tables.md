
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

## Seconds per item (wall of the shard / items; batch in the row)

| arm | shard | n | batch | s/item | peak GiB |
|---|---|---|---|---|---|
| fp16 | 0/1 | 3 | 3 | 63.3 | 22 |
| w4kv2 | 0/1 | 3 | 3 | 72.9 | 22 |
