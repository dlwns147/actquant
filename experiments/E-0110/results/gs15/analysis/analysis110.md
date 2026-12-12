# E-0110 exec_1: LS vs K3S5 vs K per budget (memory-budget re-read)

## Budget M = 100 MB per sequence

- L(M) (total length, KV3 + state): K 7431, K3S5 13586 (= LS ceiling after the switch); L* = 7024
- LS items finished: 220 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 133): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.143 | 114 (0.857) | 114 | 6953 |
| K3S5 | 0.286 | 95 (0.714) | 93 | 11299 |
| LS | 0.308 | 92 (0.692) | 90 | 11374 |
| LS_uncut | 0.323 | 90 (0.677) | 88 | 13334 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.023 [-0.045, +0.090] (+11/-8); LS - K: +0.165 [+0.105, +0.233] (+22/-0); K - K3S5: -0.143 [-0.211, -0.083] (+2/-21)

### zebra (n 87): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.011 | 86 (0.989) | 86 | 6230 |
| K3S5 | 0.172 | 72 (0.828) | 72 | 12000 |
| LS | 0.241 | 67 (0.770) | 66 | 11808 |
| LS_uncut | 0.401 | 54 (0.621) | 55 | 14617 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.068 [-0.012, +0.149] (+10/-5); LS - K: +0.229 [+0.148, +0.321] (+20/-0); K - K3S5: -0.161 [-0.241, -0.092] (+0/-14)

### all (n 220): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.091 | 200 (0.909) | 200 | 6667 |
| K3S5 | 0.241 | 167 (0.759) | 165 | 11576 |
| LS | 0.282 | 159 (0.723) | 156 | 11546 |
| LS_uncut | 0.354 | 144 (0.655) | 143 | 13841 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.041 [-0.009, +0.095] (+21/-13); LS - K: +0.191 [+0.141, +0.245] (+42/-0); K - K3S5: -0.150 [-0.200, -0.100] (+2/-35)

**PARK count (LS failures, memory-truncated at K3S5 ceiling): 159 of 220 = 0.723** (threshold: < 6 % of eligible = 13.2); uncut LS failures 144
- LS rows token-identical to K over the whole output: 0; first divergence from K at or after the switch index: 0; before it: 220

## Budget M = 125 MB per sequence

- L(M) (total length, KV3 + state): K 11152, K3S5 17409 (= LS ceiling after the switch); L* = 10745
- LS items finished: 248 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 154): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.299 | 108 (0.701) | 107 | 9546 |
| K3S5 | 0.383 | 95 (0.617) | 91 | 12509 |
| LS | 0.442 | 86 (0.558) | 83 | 12276 |
| LS_uncut | 0.442 | 86 (0.558) | 83 | 12279 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.058 [+0.006, +0.117] (+14/-5); LS - K: +0.143 [+0.084, +0.201] (+24/-2); K - K3S5: -0.084 [-0.143, -0.026] (+5/-18)

### zebra (n 94): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.170 | 79 (0.840) | 79 | 9767 |
| K3S5 | 0.403 | 58 (0.617) | 57 | 14482 |
| LS | 0.466 | 54 (0.574) | 50 | 13689 |
| LS_uncut | 0.466 | 54 (0.574) | 50 | 13817 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.063 [-0.021, +0.147] (+11/-7); LS - K: +0.296 [+0.210, +0.392] (+28/-2); K - K3S5: -0.234 [-0.320, -0.148] (+2/-24)

### all (n 248): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.250 | 187 (0.754) | 186 | 9629 |
| K3S5 | 0.391 | 153 (0.617) | 148 | 13256 |
| LS | 0.451 | 140 (0.565) | 133 | 12812 |
| LS_uncut | 0.451 | 140 (0.565) | 133 | 12862 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.060 [+0.015, +0.107] (+25/-12); LS - K: +0.201 [+0.149, +0.253] (+52/-4); K - K3S5: -0.141 [-0.193, -0.089] (+7/-42)

**PARK count (LS failures, memory-truncated at K3S5 ceiling): 140 of 248 = 0.565** (threshold: < 6 % of eligible = 14.9); uncut LS failures 140
- LS rows token-identical to K over the whole output: 0; first divergence from K at or after the switch index: 0; before it: 248

## Budget M = 150 MB per sequence

- L(M) (total length, KV3 + state): K 14873, K3S5 21130 (= LS ceiling after the switch); L* = 14568
- LS items finished: 268 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 168): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.405 | 100 (0.595) | 96 | 11582 |
| K3S5 | 0.423 | 97 (0.577) | 93 | 12264 |
| LS | 0.506 | 83 (0.494) | 79 | 11909 |
| LS_uncut | 0.506 | 83 (0.494) | 79 | 11909 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.083 [+0.024, +0.143] (+22/-8); LS - K: +0.101 [+0.042, +0.161] (+22/-5); K - K3S5: -0.018 [-0.077, +0.042] (+12/-15)

### zebra (n 100): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.480 | 53 (0.530) | 53 | 12178 |
| K3S5 | 0.449 | 57 (0.570) | 56 | 14405 |
| LS | 0.538 | 49 (0.490) | 47 | 13853 |
| LS_uncut | 0.538 | 49 (0.490) | 47 | 13853 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.089 [+0.029, +0.158] (+11/-4); LS - K: +0.059 [-0.020, +0.138] (+12/-8); K - K3S5: +0.030 [-0.060, +0.120] (+13/-10)

### all (n 268): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.433 | 153 (0.571) | 149 | 11804 |
| K3S5 | 0.432 | 154 (0.575) | 149 | 13063 |
| LS | 0.518 | 132 (0.493) | 126 | 12635 |
| LS_uncut | 0.518 | 132 (0.493) | 126 | 12635 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.085 [+0.041, +0.134] (+33/-12); LS - K: +0.085 [+0.038, +0.134] (+34/-13); K - K3S5: +0.000 [-0.052, +0.052] (+25/-25)

**PARK count (LS failures, memory-truncated at K3S5 ceiling): 132 of 268 = 0.493** (threshold: < 6 % of eligible = 16.1); uncut LS failures 132
- LS rows token-identical to K over the whole output: 0; first divergence from K at or after the switch index: 0; before it: 268
