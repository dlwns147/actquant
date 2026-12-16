bin weights [0.228 0.187 0.26  0.326]
## fraction of 96 groups with |JSD cost| < 2 SE (SE from st_se)
| width | bin 0-2K | 2-4K | 4-8K | 8-16K | bin-weighted | weighted raw cost <= 0 | median cost | median SE |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.00 | 0.14 | 0.18 | 0.14 | 0.00 | 0.00 | 1.03e-05 | 2.88e-07 |
| 4 | 0.00 | 0.36 | 0.42 | 0.32 | 0.00 | 0.00 | 2.79e-06 | 1.83e-07 |
| 6 | 0.00 | 0.55 | 0.61 | 0.50 | 0.00 | 0.00 | 1.42e-06 | 1.66e-07 |
| 8 | 0.00 | 0.83 | 0.85 | 0.73 | 0.00 | 0.00 | 1.22e-06 | 1.61e-07 |
| 16 | 0.00 | 0.86 | 0.89 | 0.77 | 0.01 | 0.00 | 1.11e-06 | 1.63e-07 |

reproduce DW82: heads differing from results/p26b/bits_DW82.npy = 0 / 768
DW82 vs DG82: groups with different width 24/96 (DG82 is per-group uniform: True)

### noisy->0 (merge: no penalty): noisy cells 1; groups changed vs DW82: 0/96 (0 heads); vs DG82 differing groups 24 (DW82: 24); hist {w: n} {2: 35, 4: 24, 6: 22, 8: 15, 16: 0, 32: 0}

### noisy->gradient-rank-matched JSD value: noisy cells 1; groups changed vs DW82: 0/96 (0 heads); vs DG82 differing groups 24 (DW82: 24); hist {w: n} {2: 35, 4: 24, 6: 22, 8: 15, 16: 0, 32: 0}

### all cells at 8,16 bits gradient-rank-matched: noisy cells 1; groups changed vs DW82: 6/96 (48 heads); vs DG82 differing groups 26 (DW82: 24); hist {w: n} {2: 35, 4: 22, 6: 26, 8: 13, 16: 0, 32: 0}

### 8,16-bit costs -> 0: noisy cells 1; groups changed vs DW82: 6/96 (48 heads); vs DG82 differing groups 20 (DW82: 24); hist {w: n} {2: 35, 4: 27, 6: 16, 8: 18, 16: 0, 32: 0}

noisy-cell counts per width: {2: 0, 4: 0, 6: 0, 8: 0, 16: 1, 32: 0}

## per-bin noise replacement (cells with |cost| < 2 SE in a bin, before bin weighting)
check builder reproduces stc: max abs diff 0.00e+00
noisy cells (bin x group x width) per width 2,4,6,8,16: [43, 106, 160, 232, 242] of 384 each
### per-bin noisy -> 0: groups changed vs DW82 2/96 (16 heads); differing groups vs DG82 24 (DW82: 24); hist {2: 35, 4: 24, 6: 22, 8: 15, 16: 0, 32: 0}
### per-bin noisy -> gradient-rank-matched: groups changed vs DW82 8/96 (64 heads); differing groups vs DG82 30 (DW82: 24); hist {2: 35, 4: 24, 6: 22, 8: 15, 16: 0, 32: 0}
### bins 2-4K..16K only (bin 0 weight 0), raw: groups changed vs DW82 2/96 (16 heads); differing groups vs DG82 24 (DW82: 24); hist {2: 35, 4: 25, 6: 20, 8: 16, 16: 0, 32: 0}
### bins 1-3 only, noisy -> 0: groups changed vs DW82 4/96 (32 heads); differing groups vs DG82 22 (DW82: 24); hist {2: 35, 4: 25, 6: 20, 8: 16, 16: 0, 32: 0}