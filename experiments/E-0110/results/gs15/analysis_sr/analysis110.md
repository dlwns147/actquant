# E-0110 exec_2 (same runner): LS vs K3S5 vs K per budget (memory-budget re-read)

## Budget M = 100 MB per sequence

- L(M) (total length, KV3 + state): K 7431, K3S5 13586 (= LS ceiling after the switch); L* = 7024
- LS items finished: 271 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 171): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.269 | 125 (0.731) | 125 | 6628 |
| K3S5 | 0.415 | 100 (0.585) | 98 | 10636 |
| LS | 0.421 | 99 (0.579) | 97 | 10506 |
| LS_uncut | 0.439 | 96 (0.561) | 93 | 12126 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.006 [-0.047, +0.053] (+10/-9); LS - K: +0.152 [+0.094, +0.216] (+29/-3); K - K3S5: -0.146 [-0.205, -0.088] (+3/-28)

### zebra (n 100): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.019 | 99 (0.990) | 98 | 6255 |
| K3S5 | 0.189 | 83 (0.830) | 81 | 11955 |
| LS | 0.309 | 71 (0.710) | 69 | 11621 |
| LS_uncut | 0.468 | 56 (0.560) | 56 | 14136 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.120 [+0.041, +0.200] (+16/-4); LS - K: +0.289 [+0.201, +0.379] (+30/-0); K - K3S5: -0.169 [-0.249, -0.098] (+1/-18)

### all (n 271): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.177 | 224 (0.827) | 223 | 6491 |
| K3S5 | 0.332 | 183 (0.675) | 179 | 11122 |
| LS | 0.380 | 170 (0.627) | 166 | 10917 |
| LS_uncut | 0.450 | 152 (0.561) | 149 | 12868 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.048 [+0.004, +0.092] (+26/-13); LS - K: +0.203 [+0.152, +0.254] (+59/-3); K - K3S5: -0.155 [-0.206, -0.107] (+4/-46)

- first divergence LS vs K (same runner), items whose LS output passes the switch: 229; identical to K throughout 0; diverged BEFORE the switch 137; at/after: 92
  (fd - switch index, tokens) quantiles min/10/25/50/75/90/max: -6956, -6698, -5861, -5355, 32, 83, 235; fraction of post-switch divergences within 100 tokens of the switch: 0.32, within 1000: 0.40
**PARK count (LS failures, memory-truncated at K3S5 ceiling): 170 of 271 = 0.627** (threshold: < 6 % of eligible = 16.3); uncut LS failures 152
- LS rows token-identical to K over the whole output: 5; first divergence from K at or after the switch index: 92; before it: 174

## Budget M = 125 MB per sequence

- L(M) (total length, KV3 + state): K 11152, K3S5 17409 (= LS ceiling after the switch); L* = 10745
- LS items finished: 271 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 171): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.368 | 108 (0.632) | 106 | 9131 |
| K3S5 | 0.456 | 93 (0.544) | 90 | 12262 |
| LS | 0.480 | 89 (0.520) | 86 | 11944 |
| LS_uncut | 0.480 | 89 (0.520) | 86 | 11946 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.023 [-0.035, +0.082] (+15/-11); LS - K: +0.111 [+0.058, +0.164] (+21/-2); K - K3S5: -0.088 [-0.146, -0.029] (+6/-21)

### zebra (n 100): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.179 | 83 (0.830) | 83 | 9683 |
| K3S5 | 0.419 | 60 (0.600) | 59 | 14538 |
| LS | 0.498 | 54 (0.540) | 50 | 13521 |
| LS_uncut | 0.498 | 54 (0.540) | 50 | 13641 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.079 [-0.001, +0.160] (+13/-6); LS - K: +0.319 [+0.229, +0.409] (+32/-2); K - K3S5: -0.239 [-0.329, -0.150] (+2/-25)

### all (n 271): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.299 | 191 (0.705) | 189 | 9335 |
| K3S5 | 0.442 | 153 (0.565) | 149 | 13102 |
| LS | 0.486 | 143 (0.528) | 136 | 12526 |
| LS_uncut | 0.486 | 143 (0.528) | 136 | 12572 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.044 [-0.004, +0.092] (+28/-17); LS - K: +0.188 [+0.140, +0.239] (+53/-4); K - K3S5: -0.144 [-0.195, -0.095] (+8/-46)

- first divergence LS vs K (same runner), items whose LS output passes the switch: 188; identical to K throughout 0; diverged BEFORE the switch 99; at/after: 89
  (fd - switch index, tokens) quantiles min/10/25/50/75/90/max: -10625, -9671, -9176, -5827, 47, 93, 487; fraction of post-switch divergences within 100 tokens of the switch: 0.38, within 1000: 0.47
**PARK count (LS failures, memory-truncated at K3S5 ceiling): 143 of 271 = 0.528** (threshold: < 6 % of eligible = 16.3); uncut LS failures 143
- LS rows token-identical to K over the whole output: 8; first divergence from K at or after the switch index: 89; before it: 174

## Budget M = 150 MB per sequence

- L(M) (total length, KV3 + state): K 14873, K3S5 21130 (= LS ceiling after the switch); L* = 14568
- LS items finished: 271 of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: 0

### math (n 171): acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.462 | 92 (0.538) | 88 | 11228 |
| K3S5 | 0.456 | 93 (0.544) | 90 | 12264 |
| LS | 0.515 | 83 (0.485) | 79 | 11810 |
| LS_uncut | 0.515 | 83 (0.485) | 79 | 11810 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.058 [+0.000, +0.117] (+19/-9); LS - K: +0.053 [+0.012, +0.099] (+12/-3); K - K3S5: +0.006 [-0.053, +0.064] (+13/-12)

### zebra (n 100): cell acc

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.400 | 61 (0.610) | 60 | 12336 |
| K3S5 | 0.429 | 59 (0.590) | 58 | 14667 |
| LS | 0.538 | 49 (0.490) | 47 | 13853 |
| LS_uncut | 0.538 | 49 (0.490) | 47 | 13853 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.109 [+0.029, +0.192] (+17/-6); LS - K: +0.139 [+0.060, +0.219] (+17/-4); K - K3S5: -0.029 [-0.120, +0.070] (+11/-13)

### all (n 271): acc (MATH) / cell acc (Zebra) pooled

| arm | score | failures (not right) | capped | mean gen tokens |
|---|---|---|---|---|
| K | 0.439 | 153 (0.565) | 148 | 11637 |
| K3S5 | 0.446 | 152 (0.561) | 148 | 13151 |
| LS | 0.523 | 132 (0.487) | 126 | 12564 |
| LS_uncut | 0.523 | 132 (0.487) | 126 | 12564 |

paired bootstrap (95%), diff of score: LS - K3S5: +0.077 [+0.029, +0.125] (+36/-15); LS - K: +0.084 [+0.044, +0.125] (+29/-7); K - K3S5: -0.007 [-0.055, +0.044] (+24/-25)

- first divergence LS vs K (same runner), items whose LS output passes the switch: 148; identical to K throughout 0; diverged BEFORE the switch 64; at/after: 84
  (fd - switch index, tokens) quantiles min/10/25/50/75/90/max: -14273, -12865, -11311, 11, 62, 115, 298; fraction of post-switch divergences within 100 tokens of the switch: 0.43, within 1000: 0.57
**PARK count (LS failures, memory-truncated at K3S5 ceiling): 132 of 271 = 0.487** (threshold: < 6 % of eligible = 16.3); uncut LS failures 132
- LS rows token-identical to K over the whole output: 12; first divergence from K at or after the switch index: 84; before it: 175
