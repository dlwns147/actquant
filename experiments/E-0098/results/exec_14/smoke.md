# exec_14 smoke / acceptance record (engine98j, KV group 128)

Code hash at hand-over (`find code -type f | sort | xargs sha256sum | sha256sum`, inside E-0098): 9c2ebe2cbbdf3fe2.
The attention kernel was reworked after the first tests (v1: chunked serial ring combine; v4: ring kernel with 2 parallel parts + merge).
Which test ran on which version is listed per row. The codec, arena layout, packing rule and ring width are the same in v1 and v4.

## Sanity tests (expected / actual / tolerance)
| test | version | expected | actual | tolerance |
|---|---|---|---|---|
| codec: ArenaLayer.put then get == fq oracle at group 128 (random data, 7 width layouts 16/8/4/3/2/2-4/3-2) | v1, v4 | 0 differing values | 0 of 13.6M-17.8M per layout | bitwise |
| known-answer contrast: the g32 oracle on the same K gives different values (the group really changed) | v4 | > 0 | 772k-963k of 1.05M K values differ (row 2) | - |
| attention (split + ring + merge) vs dense fp64 softmax over get() + ring, full ring (n - done = 255) included | v4 | ~1e-5 (fp32) | max 1.48e-5 .. 2.58e-5 | < 1e-4 |
| extra empty splits (34 vs 4) | v4 | bitwise | bitwise, every layout | bitwise |
| (a) KV known: stored K/V of U2, U4 (2 items x 700 tok, every attention layer) == gen98.FakeEngine.quantize_row at g128 on the engine's own rotated K/V | v1 (codec same in v4) | 0 | U2 0 of 10.5M + 8.4M; U4 0 of 10.5M + 8.4M; stored bytes re-packed: 0 differ; ring held up to 246 open tokens | bitwise |
| (b) teacher-forced logits packed-g128 vs fake-g128, U2, 8 items x 1,024 | v4 | top-1 >= 99 % | B8 99.04 %, mix 99.02 %; mean abs dlogit 0.075; max abs top-1 logit diff 4.25; every disagreement at ref margin <= 0.5 | brief: >= 99 % |
| (b) same, U4 | v4 (B8) | >= 99 % | B8 99.16 %, mean 0.036; mix OOM in the harness (see report) | |
| production runner run100j, K2Sb, 2 items x 512 (e90) | v1 | rows written, kvg 128, ring 256 | 2 rows, W4 check 0 differ, graph captured, coherent text | - |
| production runner run100j, R (U4), 130 short200 items x 128, B by formula | v4 | runs, B formula holds | B 128, peak 53.6 GiB, 130 rows, graph captured | no OOM |
| per-slice memory: measured allocation == modeled seq_bytes x MF | v4 | equal | U4 37.125 / 37.125 GiB, U2 20.125 / 20.125 (g32: 25.75 / 25.75) | exact |

No score.py check: this call adds an engine, not a registered metric. No per_unit.jsonl is produced by exec_14.
