n heads 768, 16 calib seqs x 2048 tokens. phi = mean_t fraction of entries with |S_t-S_(t-1)| < Delta_b/2 (Delta: GGA dual-axis step, uniform width, fit on final state; b=2: level spacing 2rc).
phi over heads: mean / 10-50-90 pct per width b2: 0.890 / 0.62-0.98-1.00; b4: 0.721 / 0.27-0.81-1.00; b6: 0.503 / 0.08-0.45-0.96; b8: 0.311 / 0.02-0.17-0.79
fraction of heads with phi > 0.05: b2: 1.00, b4: 1.00, b6: 0.98, b8: 0.75

## Spearman(phi_group(b), gradient-rank - JSD-rank of group cost at b), 96 groups, bootstrap SE
| b | rho (all 96) | SE | rho (24 DW82/DG82-differing groups) | SE |
|---|---|---|---|---|
| 2 | -0.13 | 0.11 | -0.38 | 0.18 |
| 4 | +0.08 | 0.12 | -0.48 | 0.19 |
| 6 | +0.45 | 0.09 | +0.29 | 0.22 |
| 8 | +0.77 | 0.04 | +0.80 | 0.08 |

## phi: heads in the 24 differing groups (192 heads) vs the rest (576)
| b | differing | rest | diff-rest (group-level bootstrap SE) |
|---|---|---|---|
| 2 | 0.933 | 0.876 | +0.057 ± 0.024 |
| 4 | 0.796 | 0.696 | +0.100 ± 0.050 |
| 6 | 0.577 | 0.479 | +0.099 ± 0.068 |
| 8 | 0.360 | 0.295 | +0.064 ± 0.062 |

## plan-level phi: sum over heads of phi_h(b_h) (heads at b>=16: 0) ; mean per head; erased write energy mu (unweighted, sum over heads) ; state MB from p26/p27/p28 ledgers where known
| plan | sum phi | mean phi | sum mu | mean width | heads at 2 / 4 / 6 / 8 / >=16 |
|---|---|---|---|---|---|
| P82_K3u2 (cliff, 6.8MB) | 674.8 | 0.879 | 31.669 | 2.77 | 556 / 137 / 65 / 10 / 0 |
| P93_K3u12 (cliff, 6.3MB) | 680.8 | 0.886 | 32.982 | 2.43 | 643 / 87 / 37 / 1 / 0 |
| GJ82 (collapse) | 673.0 | 0.876 | 30.784 | 2.77 | 560 / 120 / 88 / 0 / 0 |
| GJ72 (collapse) | 671.4 | 0.874 | 30.423 | 2.81 | 560 / 104 / 104 / 0 / 0 |
| GJ93 (collapse) | 653.0 | 0.850 | 29.051 | 3.25 | 440 / 216 / 72 / 40 / 0 |
| P82_K3u0 (9.1MB ok) | 584.7 | 0.761 | 25.885 | 4.35 | 298 / 189 / 165 / 107 / 9 |
| P93_K3u8 (10.9MB ok) | 468.5 | 0.610 | 17.243 | 5.57 | 176 / 201 / 172 / 177 / 42 |
| P82_K2u8 (18MB ok) | 98.7 | 0.129 | 7.127 | 10.38 | 15 / 55 / 128 / 283 / 287 |
| DG82 | 578.0 | 0.753 | 24.662 | 4.35 | 280 / 184 / 192 / 112 / 0 |
| DW82 | 583.5 | 0.760 | 24.968 | 4.35 | 280 / 192 / 176 / 120 / 0 |
| JG72 | 575.2 | 0.749 | 25.144 | 4.40 | 296 / 136 / 224 / 112 / 0 |