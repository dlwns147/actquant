# E-0152 p2 re-score (PI, CPU, from results/scores.json and the frozen results/forecasts.json; no new run)
p2.md scored the 2K and 4K (E-0138) forecasts only. The third frozen forecast, `eq8_clean_s0_dcost`, is the cost that built the base plan (the method in use).

| split | decisive | base better (decisive) | 2K sign | 4K sign | clean-s0 sign | 'base always better' sign | Spearman 2K / 4K / clean-s0 [95% bootstrap over exchanges] |
|---|---|---|---|---|---|---|---|
| all | 10 | 9 | 4/10 | 7/10 | 9/10 | 9/10 | 0.02 [-0.37,0.42] / 0.19 [-0.16,0.49] / 0.17 [-0.26,0.53] |
| early | 4 | 4 | 3/4 | 3/4 | 4/4 | 4/4 | -0.37 [-0.66,0.03] / -0.17 [-0.51,0.23] / 0.26 [-0.20,0.61] |
| late | 11 | 10 | 5/11 | 7/11 | 10/11 | 10/11 | -0.01 [-0.39,0.40] / 0.11 [-0.26,0.45] / 0.12 [-0.27,0.48] |

- clean-s0 forecasts all 24 exchanges as worse than the base (the base is its DP plan), so its sign score equals the constant rule's by construction.
- All 24 changes are measured against the same base run on the same 2 documents: their signs are not independent.
- Ranking among exchanges removes the shared base term. Rough reliability of the measured changes (1 - mean SE^2 / variance across exchanges): all 0.75, early 0.37, late 0.77 (SE over 28 correlated blocks, so an upper value).
- Mean change over the base JSD: all 2.8%, early 1.0%, late 4.9%.
