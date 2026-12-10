## 1. Prompt tokens (production template, thinking on, suffix as E-0089)

| set | n | max | mean | note |
|---|---|---|---|---|
| MATH-500 | 500 | 814 | 94.2 | P = max rounded up to 64 = **832** |
| calibration candidates (MATH train, L3-5, pool 5586, seed 94094) | 48 | 340 | 101.8 | levels {'Level 3': 14, 'Level 4': 11, 'Level 5': 23}; overlap with MATH-500 (whitespace-normalized text) 0 |

Reservation = P + 16,384 = **17216** tokens. Candidate items: `results/calib_candidates.json` (the 48 are candidates; calib.json is frozen after the fp16 traces).

## 2. Byte cost (project formula e0013_frame at n = reservation, g128, no pruning, one layer; 36 layers; constant = 2500403200 B)

| part | width | bytes / layer (per sequence for K, V) | x 36 GiB (K, V: B = 1) |
|---|---|---|---|
| W (7 linears) | 2 | 54263808 | 1.8193 |
| W (7 linears) | 3 | 78381056 | 2.6279 |
| W (7 linears) | 4 | 102498304 | 3.4365 |
| K | 2 | 5197568 | 0.1743 |
| K | 3 (conditional on E-0093 step 6) | 7383808 | 0.2476 |
| K | 4 | 9570048 | 0.3209 |
| K | 8 | 18315008 | 0.6141 |
| V | 2 | 5197568 | 0.1743 |
| V | 3 (conditional on E-0093 step 6) | 7383808 | 0.2476 |
| V | 4 | 9570048 | 0.3209 |
| V | 8 | 18315008 | 0.6141 |

Cheapest config (W2, K2, V2 every layer): B=1 4.4965 GiB; B=24 12.5126 GiB. Mixed config (W4, mixA K, V of accept93x_cfgs, no 3-bit): B=1 6.3825; B=24 20.5801.

| uniform W,K,V (formula GiB) | B=1 | B=24 |
|---|---|---|
| W2K2V2 | 4.4965 | 12.5126 |
| W2K3V3 | 4.6431 | 16.0310 |
| W2K4V4 | 4.7897 | 19.5493 |
| W2K8V8 | 5.3761 | 33.6228 |
| W3K2V2 | 5.3051 | 13.3212 |
| W3K3V3 | 5.4517 | 16.8396 |
| W3K4V4 | 5.5983 | 20.3579 |
| W3K8V8 | 6.1847 | 34.4314 |
| W4K2V2 | 6.1137 | 14.1298 |
| W4K2V4 | 6.2603 | 17.6482 |
| W4K2V8 | 6.5535 | 24.6849 |
| W4K3V3 | 6.2603 | 17.6482 |
| W4K4V2 | 6.2603 | 17.6482 |
| W4K4V4 | 6.4069 | 21.1665 |
| W4K8V2 | 6.5535 | 24.6849 |
| W4K8V8 | 6.9933 | 35.2400 |

(all 48 W,K,V uniform combinations are in p1_cpu.json; K = V ones listed. 3-bit rows conditional.)

## 3. Formula tiers

| tier | B | cap GiB | feasible uniform (K=V) | arm-1 pick | slack MiB | trade less-W-more-KV (m layers W-1, u layers KV up) | trade more-W-less-KV (m W+1, u KV down) | both from arm-1 pick / pairwise exists | cheapest fits | knap/grid/short applicable | arm 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 1 | 5.1967 | 3 (W2K4V4, W2K3V3, W2K2V2...) | W2K4V4 | 416.7 | None | (31, 36) | False / True | True | True | not applicable (R1) |
| T24b | 24 | 14.1298 | 3 (W4K2V2, W3K2V2, W2K2V2...) | W4K2V2 | 0.0 | (36, 4) | None | False / True | True | True | {'s': 8320, 'status': 'distinct', 'peak_gib': 14.129783630371094} |
| T24c | 24 | 12.0103 | 0 (...) | None | None | None | None | None / None | False | False | {'status': 'infeasible (W4+KV2 at full reservation exceeds the tier)'} |
