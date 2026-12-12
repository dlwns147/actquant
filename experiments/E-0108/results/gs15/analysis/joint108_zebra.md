### ZebraLogic cell accuracy (100 puzzles, cap 16,384; bins by A0 generated length)

| bin | n (paired) | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|---|
| <4K | 0 | - | - | - | - | - | - | - |
| 4-8K | 8 | 1.000 / 298.1 MB | 1.000 / 135.0 MB | 1.000 / 118.2 MB | 0.750 / 112.5 MB | 0.875 / 98.6 MB | 0.992 / 87.7 MB | 0.367 / 82.5 MB |
| 8-16K | 54 | 0.998 / 469.3 MB | 0.758 / 170.5 MB | 0.832 / 141.7 MB | 0.406 / 126.0 MB | 0.704 / 138.5 MB | 0.648 / 109.1 MB | 0.221 / 88.0 MB |
| cap | 38 | 0.000 / 629.8 MB | 0.158 / 203.0 MB | 0.158 / 167.3 MB | 0.000 / 133.5 MB | 0.105 / 163.2 MB | 0.052 / 127.8 MB | 0.000 / 92.2 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| <4K | - | - | - | - | - | - | - |
| 4-8K | 1.000 (n 8) | 1.000 (n 8) | 1.000 (n 8) | 0.750 (n 8) | 0.875 (n 8) | 0.992 (n 8) | 0.367 (n 8) |
| 8-16K | 0.998 (n 54) | 0.758 (n 54) | 0.832 (n 54) | 0.406 (n 54) | 0.704 (n 54) | 0.648 (n 54) | 0.221 (n 54) |
| cap | 0.000 (n 38) | 0.158 (n 38) | 0.158 (n 38) | 0.000 (n 38) | 0.105 (n 38) | 0.052 (n 38) | 0.000 (n 38) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| <4K |  |  |  |
| 4-8K | K2S5 < K3S5 < K | K2S5 < K3S5 < K | K3S5 - K2S5: +0.625 [+0.250, +0.875] (n 8); K - K3S5: +0.008 [+0.000, +0.023] (n 8) |
| 8-16K | K2S5 < K3S5 < S5 < K < A0 | K2S5 < K3S5 < S5 < K < A0 | K3S5 - K2S5: +0.427 [+0.279, +0.575] (n 54); S5 - K3S5: +0.056 [-0.074, +0.185] (n 54); K - S5: +0.128 [+0.033, +0.240] (n 54); A0 - K: +0.167 [+0.073, +0.276] (n 54) |
| cap | K2S5 < K3S5 < S5 < K | K2S5 < K3S5 < S5 < K | K3S5 - K2S5: +0.052 [+0.000, +0.130] (n 38); S5 - K3S5: +0.054 [-0.050, +0.159] (n 38); K - S5: +0.053 [-0.053, +0.158] (n 38) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | <4K | 4-8K | 8-16K | cap | changes with length? |
|---|---|---|---|---|---|
| 100 | - | K3S5 | K2S5 | K2S5 | yes |
| 125 | - | K | K3S5 | K2S5 | yes |
| 150 | - | K | K | K3S5 | yes |
| 200 | - | K | K | K | no |
| 250 | - | K | K | K | no |
| 300 | - | K | K | K | no |
| 400 | - | K | K | K | no |
| 500 | - | K | A0 | K | yes |
| 750 | - | K | A0 | K | yes |
| 1000 | - | K | A0 | K | yes |
| 1500 | - | K | A0 | K | yes |

### ZebraLogic cell accuracy (bins by puzzle size = rows x columns)

| bin | n (paired) | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|---|
| size<=12 | 0 | - | - | - | - | - | - | - |
| size 13-20 | 28 | 0.961 / 411.5 MB | 0.927 / 152.2 MB | 0.927 / 132.1 MB | 0.568 / 120.2 MB | 0.750 / 122.9 MB | 0.819 / 99.2 MB | 0.282 / 85.6 MB |
| size 21-25 | 35 | 0.771 / 507.8 MB | 0.657 / 178.3 MB | 0.685 / 147.8 MB | 0.314 / 127.9 MB | 0.600 / 145.6 MB | 0.457 / 114.2 MB | 0.143 / 89.3 MB |
| size>=26 | 37 | 0.216 / 604.4 MB | 0.161 / 202.7 MB | 0.243 / 164.3 MB | 0.027 / 133.3 MB | 0.189 / 160.3 MB | 0.161 / 126.4 MB | 0.054 / 91.8 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| size<=12 | - | - | - | - | - | - | - |
| size 13-20 | 0.961 (n 28) | 0.927 (n 28) | 0.927 (n 28) | 0.568 (n 28) | 0.750 (n 28) | 0.819 (n 28) | 0.282 (n 28) |
| size 21-25 | 0.771 (n 35) | 0.657 (n 35) | 0.685 (n 35) | 0.314 (n 35) | 0.600 (n 35) | 0.457 (n 35) | 0.143 (n 35) |
| size>=26 | 0.216 (n 37) | 0.161 (n 37) | 0.243 (n 37) | 0.027 (n 37) | 0.189 (n 37) | 0.161 (n 37) | 0.054 (n 37) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| size<=12 |  |  |  |
| size 13-20 | K2S5 < K3S5 < K < A0 | K2S5 < K3S5 < K < A0 | K3S5 - K2S5: +0.537 [+0.323, +0.750] (n 28); K - K3S5: +0.108 [-0.037, +0.253] (n 28); A0 - K: +0.034 [-0.077, +0.148] (n 28) |
| size 21-25 | K2S5 < K3S5 < S5 < K < A0 | K2S5 < K3S5 < S5 < K < A0 | K3S5 - K2S5: +0.314 [+0.143, +0.486] (n 35); S5 - K3S5: +0.143 [+0.000, +0.286] (n 35); K - S5: +0.085 [-0.001, +0.196] (n 35); A0 - K: +0.087 [-0.056, +0.230] (n 35) |
| size>=26 | K2S5 < K3S5 < S5 < K | K2S5 < K3S5 < S5 < K | K3S5 - K2S5: +0.107 [+0.026, +0.215] (n 37); S5 - K3S5: +0.028 [-0.080, +0.136] (n 37); K - S5: +0.054 [-0.054, +0.162] (n 37) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | size<=12 | size 13-20 | size 21-25 | size>=26 | changes with length? |
|---|---|---|---|---|---|
| 100 | - | K3S5 | K2S5 | K2S5 | yes |
| 125 | - | K3S5 | K3S5 | K2S5 | yes |
| 150 | - | K | K | K3S5 | yes |
| 200 | - | K | K | K | no |
| 250 | - | K | K | K | no |
| 300 | - | K | K | K | no |
| 400 | - | K | K | K | no |
| 500 | - | A0 | K | K | yes |
| 750 | - | A0 | A0 | K | yes |
| 1000 | - | A0 | A0 | K | yes |
| 1500 | - | A0 | A0 | K | yes |

### ZebraLogic cell accuracy (all puzzles)

| bin | n (paired) | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|---|
| all | 100 | 0.619 / 516.6 MB | 0.549 / 180.0 MB | 0.589 / 149.5 MB | 0.279 / 127.8 MB | 0.490 / 144.7 MB | 0.449 / 114.5 MB | 0.149 / 89.2 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| all | 0.619 (n 100) | 0.549 (n 100) | 0.589 (n 100) | 0.279 (n 100) | 0.490 (n 100) | 0.449 (n 100) | 0.149 (n 100) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| all | K2S5 < K3S5 < S5 < K < A0 | K2S5 < K3S5 < S5 < K < A0 | K3S5 - K2S5: +0.300 [+0.201, +0.400] (n 100); S5 - K3S5: +0.041 [-0.039, +0.121] (n 100); K - S5: +0.099 [+0.029, +0.170] (n 100); A0 - K: +0.030 [-0.049, +0.110] (n 100) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | all | changes with length? |
|---|---|---|
| 100 | K2S5 | no |
| 125 | K3S5 | no |
| 150 | K | no |
| 200 | K | no |
| 250 | K | no |
| 300 | K | no |
| 400 | K | no |
| 500 | K | no |
| 750 | A0 | no |
| 1000 | A0 | no |
| 1500 | A0 | no |

whole-puzzle value / parsed / hit cap (own n):

| arm | n | value | parsed | hit cap |
|---|---|---|---|---|
| A0 | 100 | 0.600 | 0.62 | 0.38 |
| R | 100 | 0.530 | 0.55 | 0.45 |
| K | 100 | 0.570 | 0.59 | 0.42 |
| K2 | 100 | 0.260 | 0.28 | 0.73 |
| S5 | 100 | 0.490 | 0.49 | 0.51 |
| K3S5 | 100 | 0.430 | 0.45 | 0.56 |
| K2S5 | 100 | 0.130 | 0.15 | 0.85 |
