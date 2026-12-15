## E-0136 p3 accuracy A (DP) vs G (GGA+PW rule), bf16 KV, uncapped, cap 16,384

### math 7 MB (seeds [0, 1], A rows 240, G rows 240)

- seeds [0, 1] acc: A 40.4 (cap-hit 58.8 %) | G 24.2 (75.8 %) | **A − G +16.2 ± 2.9 pt** (120 items, +5.6 SE)
- seeds [0] acc: A 39.2 (cap-hit 60.0 %) | G 24.2 (75.8 %) | **A − G +15.0 ± 3.7 pt** (120 items, +4.1 SE)
- seeds [1] acc: A 41.7 (cap-hit 57.5 %) | G 24.2 (75.8 %) | **A − G +17.5 ± 3.9 pt** (120 items, +4.5 SE)

| n_gen bin | items | A | G | A − G (pt ± SE) |
|---|---|---|---|---|
| <4K | 7 | 100.0 | 100.0 | +0.0 ± 0.0 |
| 4-8K | 13 | 100.0 | 100.0 | +0.0 ± 0.0 |
| capped | 100 | 28.5 | 9.0 | +19.5 ± 3.4 |

### math 9.09 MB (seeds [0, 1], A rows 240, G rows 240)

- seeds [0, 1] acc: A 76.7 (cap-hit 20.0 %) | G 72.5 (24.6 %) | **A − G +4.2 ± 2.3 pt** (120 items, +1.8 SE)
- seeds [0] acc: A 75.8 (cap-hit 21.7 %) | G 74.2 (22.5 %) | **A − G +1.7 ± 3.3 pt** (120 items, +0.5 SE)
- seeds [1] acc: A 77.5 (cap-hit 18.3 %) | G 70.8 (26.7 %) | **A − G +6.7 ± 3.7 pt** (120 items, +1.8 SE)

| n_gen bin | items | A | G | A − G (pt ± SE) |
|---|---|---|---|---|
| <4K | 25 | 100.0 | 100.0 | +0.0 ± 0.0 |
| 4-8K | 36 | 97.2 | 97.2 | +0.0 ± 2.0 |
| 8-16K | 11 | 81.8 | 81.8 | +0.0 ± 0.0 |
| capped | 48 | 47.9 | 37.5 | +10.4 ± 5.4 |

### math 12 MB (seeds [0, 1, 2], A rows 360, G rows 360)

- seeds [0, 1, 2] acc: A 76.7 (cap-hit 20.3 %) | G 74.4 (23.3 %) | **A − G +2.2 ± 1.8 pt** (120 items, +1.2 SE)
- seeds [0] acc: A 78.3 (cap-hit 19.2 %) | G 71.7 (25.8 %) | **A − G +6.7 ± 3.5 pt** (120 items, +1.9 SE)
- seeds [1] acc: A 73.3 (cap-hit 24.2 %) | G 74.2 (23.3 %) | **A − G -0.8 ± 3.6 pt** (120 items, -0.2 SE)
- seeds [2] acc: A 78.3 (cap-hit 17.5 %) | G 77.5 (20.8 %) | **A − G +0.8 ± 3.6 pt** (120 items, +0.2 SE)

| n_gen bin | items | A | G | A − G (pt ± SE) |
|---|---|---|---|---|
| <4K | 15 | 100.0 | 100.0 | +0.0 ± 0.0 |
| 4-8K | 34 | 100.0 | 100.0 | +0.0 ± 0.0 |
| 8-16K | 15 | 95.6 | 93.3 | +2.2 ± 2.2 |
| capped | 56 | 51.2 | 47.0 | +4.2 ± 3.8 |

### zebra 7 MB (seeds [0, 1], A rows 240, G rows 240)

- seeds [0, 1] exact: A 3.3 (cap-hit 97.5 %) | G 0.0 (99.6 %) | **A − G +3.3 ± 1.4 pt** (120 items, +2.4 SE)
- seeds [0, 1] cell: A 4.1 (cap-hit 97.5 %) | G 0.4 (99.6 %) | **A − G +3.7 ± 1.4 pt** (120 items, +2.5 SE)
- seeds [0] exact: A 2.5 (cap-hit 97.5 %) | G 0.0 (99.2 %) | **A − G +2.5 ± 1.4 pt** (120 items, +1.7 SE)
- seeds [0] cell: A 3.3 (cap-hit 97.5 %) | G 0.8 (99.2 %) | **A − G +2.6 ± 1.4 pt** (120 items, +1.8 SE)
- seeds [1] exact: A 4.2 (cap-hit 97.5 %) | G 0.0 (100.0 %) | **A − G +4.2 ± 1.8 pt** (120 items, +2.3 SE)
- seeds [1] cell: A 4.8 (cap-hit 97.5 %) | G 0.0 (100.0 %) | **A − G +4.8 ± 1.9 pt** (120 items, +2.5 SE)

| n_gen bin | items | A | G | A − G (pt ± SE) |
|---|---|---|---|---|
| capped | 120 | 3.3 | 0.0 | +3.3 ± 1.4 |

### zebra 12 MB (seeds [0, 1], A rows 240, G rows 240)

- seeds [0, 1] exact: A 30.0 (cap-hit 67.1 %) | G 31.2 (67.1 %) | **A − G -1.2 ± 3.2 pt** (120 items, -0.4 SE)
- seeds [0, 1] cell: A 33.2 (cap-hit 67.1 %) | G 32.9 (67.1 %) | **A − G +0.3 ± 3.1 pt** (120 items, +0.1 SE)
- seeds [0] exact: A 30.0 (cap-hit 65.8 %) | G 28.3 (70.0 %) | **A − G +1.7 ± 4.4 pt** (120 items, +0.4 SE)
- seeds [0] cell: A 34.0 (cap-hit 65.8 %) | G 29.9 (70.0 %) | **A − G +4.0 ± 4.3 pt** (120 items, +0.9 SE)
- seeds [1] exact: A 30.0 (cap-hit 68.3 %) | G 34.2 (64.2 %) | **A − G -4.2 ± 4.6 pt** (120 items, -0.9 SE)
- seeds [1] cell: A 32.3 (cap-hit 68.3 %) | G 35.8 (64.2 %) | **A − G -3.4 ± 4.7 pt** (120 items, -0.7 SE)

| n_gen bin | items | A | G | A − G (pt ± SE) |
|---|---|---|---|---|
| 4-8K | 7 | 92.9 | 100.0 | -7.1 ± 7.1 |
| 8-16K | 9 | 88.9 | 100.0 | -11.1 ± 7.3 |
| capped | 104 | 20.7 | 20.7 | +0.0 ± 3.6 |
