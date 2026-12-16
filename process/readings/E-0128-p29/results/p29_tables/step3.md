log-decay per step at a_t=0: median -0.035, range [-10.262, -0.000]; memory length 1/(-log decay) median 28.2 steps, 10-90% 1.3-954.3, max 8772; heads with memory > 512 steps: 138/768
groups differing between DW82 and DG82: 24/96; DG82 wider in 12, narrower in 12
differing groups: by layer [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 18, 20, 21, 23]

## Spearman (rho +- bootstrap SE) of group mean log memory length vs quantity
| quantity | rho | SE |
|---|---|---|
| width(DG82) - width(DW82), 24 differing groups | -0.29 | 0.20 |
| width(DG82) - width(DW82), all 96 groups | -0.12 | 0.09 |
| grad-rank - JSD-rank of group cost at width 2, all 96 | -0.09 | 0.11 |
| grad-rank - JSD-rank at width 2, 24 differing groups | -0.19 | 0.21 |
| grad-rank - JSD-rank of group cost at width 4, all 96 | +0.07 | 0.12 |
| grad-rank - JSD-rank at width 4, 24 differing groups | -0.48 | 0.18 |
| grad-rank - JSD-rank of group cost at width 6, all 96 | +0.42 | 0.09 |
| grad-rank - JSD-rank at width 6, 24 differing groups | +0.19 | 0.24 |
| grad-rank - JSD-rank of group cost at width 8, all 96 | +0.72 | 0.05 |
| grad-rank - JSD-rank at width 8, 24 differing groups | +0.74 | 0.11 |
| grad-rank - JSD-rank (mean over widths 2-8), all 96 | +0.59 | 0.08 |
| same, 24 differing | +0.44 | 0.20 |
| log cost (gradient) at w4 vs memory, all 96 | +0.93 | 0.01 |
| log cost (JSD) at w4 vs memory, all 96 | +0.85 | 0.04 |
| log cost (gradient) at w8 vs memory | +0.93 | 0.01 |
| log cost (JSD) at w8 vs memory | +0.18 | 0.11 |

mean log10 memory length of groups: JSD plan narrower than gradient plan (12): 1.54; JSD wider (12): 2.01; same (72): 1.43; all: 1.52
per-layer mean log10 memory: L0:1.84 L1:1.13 L2:1.05 L3:1.26 L4:1.30 L5:1.55 L6:1.66 L7:1.92 L8:1.77 L9:1.97 L10:1.57 L11:1.66 L12:2.06 L13:1.65 L14:1.83 L15:1.91 L16:1.60 L17:1.27 L18:1.57 L19:1.28 L20:0.99 L21:1.02 L22:1.09 L23:1.44