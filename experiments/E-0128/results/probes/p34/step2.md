Whole-trace mean JSD (x1e-4) vs bf16 teacher, W16 student, W16-generated cost traces (sub40 ids that finished with W16), mean +- SE over traces; last-512 JSD in brackets
| plan | stride 128 | stride 1 |
|---|---|---|
| D82 | 4.003±0.216 [2.639] | 18.267±1.290 [12.585] |
| DG82 | 4.096±0.240 [2.697] | 18.873±1.239 [12.039] |
| DW82 | 3.917±0.211 [2.566] | 16.388±1.018 [10.798] |
| JG72 | 9.905±0.516 [6.859] | 24.166±1.492 [15.891] |
| JW72 | 9.737±0.498 [6.778] | 21.912±1.252 [15.084] |

Paired differences (A - B) x1e-6, mean ± SE over traces (negative = A has lower JSD)
| A - B | stride 128 | stride 1 |
|---|---|---|
| DW82 - DG82 | -17.88±4.21 | -248.53±30.81 |
| DW82 - D82 | -8.56±2.60 | -187.86±34.38 |
| DG82 - D82 | +9.33±3.25 | +60.67±15.04 |
| JW72 - JG72 | -16.77±5.85 | -225.38±30.76 |

Accuracy order to match: DG82 >= D82 > DW82 (6-seed acc 79.3 / 77.5 / 73.6); JG72 > JW72 (74.9 / 67.5). A stride "orders like accuracy" if JSD(DG82) <= JSD(D82) < JSD(DW82) and JSD(JG72) < JSD(JW72).