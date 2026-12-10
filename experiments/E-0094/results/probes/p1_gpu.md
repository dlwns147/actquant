## 4. Measured peak (engine93x packed; prefill P = 832 then decode at lens near the full reservation 17,216)

Weights resident in the engine: 15.288 GiB (dense bf16 fake-quant copy, the same for every W width; the deployed W bytes are the formula's).

| cfg | B | peak alloc GiB | peak reserved GiB | non-weight peak GiB | formula KV GiB | overhead(B) GiB | formula total GiB (const+W+KV) | deployed peak = formula + overhead GiB |
|---|---|---|---|---|---|---|---|---|
| cheapest | 1 | 15.858 | 15.883 | 0.570 | 0.349 | 0.221 | 4.4965 | 4.7179 |
| cheapest | 24 | 24.427 | 24.469 | 9.139 | 8.365 | 0.774 | 12.5126 | 13.2871 |
| w4kv2 | 1 | 15.858 | 15.883 | 0.570 | 0.349 | 0.221 | 6.1137 | 6.3351 |
| w4kv2 | 24 | 24.427 | 24.469 | 9.139 | 8.365 | 0.774 | 14.1298 | 14.9043 |
| w4kv4 | 1 | 16.156 | 16.195 | 0.869 | 0.642 | 0.227 | 6.4069 | 6.6339 |
| w4kv4 | 24 | 31.599 | 31.637 | 16.311 | 15.401 | 0.910 | 21.1665 | 22.0761 |
| mixA | 1 | 16.132 | 16.156 | 0.844 | 0.617 | 0.226 | 6.3825 | 6.6090 |
| mixA | 24 | 31.001 | 31.031 | 15.713 | 14.815 | 0.898 | 20.5801 | 21.4785 |

Fit peak = formula + overhead(B): overhead(1) = 0.224 GiB (range over cfgs (0.2213277816772461, 0.2269582748413086)), overhead(24) = 0.839 GiB (range (0.7744722366333008, 0.9096040725708008)). Max spread = the fit residual (GiB).

| tier (measured ceiling) | B | ceiling GiB | formula-only tier GiB | cheapest deployed peak GiB | cheapest fits | W4K4V2-class? (W4+KV4 fits) |
|---|---|---|---|---|---|---|
| T1 | 1 | 5.3871 | 5.1967 | 4.7206 | True | False |
| T24b | 24 | 14.9690 | 14.1298 | 13.3518 | True | False |
| T24c | 24 | 12.7237 | 12.0103 | 13.3518 | False | False |

## 5. Throughput

| B | ctx | s/step | tok/s (aggregate) |
|---|---|---|---|
| 1 | 1024 | 0.0676 | 14.8 |
| 1 | 8192 | 0.0695 | 14.4 |
| 1 | 16384 | 0.0698 | 14.3 |
| 24 | 1024 | 0.0702 | 341.8 |
| 24 | 8192 | 0.1337 | 179.6 |
| 24 | 16384 | 0.2366 | 101.4 |

| teacher-forced forward (K/V fake-quant cache path, per-token NLL, 1 trace) | s | peak GiB |
|---|---|---|
| 6144 tokens | 0.41 | 20.2 |
| 16384 tokens | 1.20 | 24.5 |

K/V component switch None s; W component switch (ev.sample, one linear of one layer) None s. The forward is the model's own KIVI-cache prefill path: a lower bound for the decode-exact scorer (the decode-exact simulation is new code and is not timed here).

Generation (w4kv2 packed, B = 24 rows, 8 items, cap 16,384, greedy, limit 25 min): finished 8/8, total tokens 100220, wall 1204 s, aggregate 83.2 tok/s; per finished item (n_tokens, hit_cap): [(1419, False), (1524, False), (3930, False), (4920, False), (7377, False), (15516, False), (16384, True), (16384, True)]; unfinished (idx, tokens) [[4, 16383], [1, 16383]]. B = 1 s/item is the per-step timing above x tokens (a real 8-item B = 1 run does not fit the cap).

## 6. GPU-h per branch (conservative: every arm distinct; B = 24 aggregate rate at ctx 16,384 for all evaluations; mean 8,000 tokens per item; fp16 gen of 48 calibration traces at 16K x 48; scoring 324 x 48 forwards at the 6K time + 324 x 48 prefix forwards at 1/6 of it + switches)

| branch | tiers (surviving) | n | calibration gen h | scoring h | evaluation h | total GPU-h | <= 40 |
|---|---|---|---|---|---|---|---|
| (i) | ['T1', 'T24b'] | 500 | 2.15 | 2.06 | 131.46 | 135.7 | False |
| (ii) | ['T24b'] | 500 | 2.15 | 2.06 | 76.69 | 80.9 | False |
| (iii) | ['T24b'] | 300 | 2.15 | 2.06 | 46.01 | 50.2 | False |
| (iv) | [] | 300 | 2.15 | 2.06 | 6.57 | None | False |

First branch <= 40 GPU-h: **none**.
