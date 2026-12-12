## Verdict (S arm, GGA@44): INCONCLUSIVE; (Sb arm, bf16): INCONCLUSIVE
MB freed per sequence: S 42.87, Sb 25.17; K = 2,048 B x mean total length per bin: <4K 5.6, 4-8K 12.5, 8-16K 23.9, 16-32K 47.6, cap 67.5

## d(b) per bin, points per MB (negative = state cheaper per MB)

| state arm | bin | n | R / K / X acc % | cost_X pts | cost_K pts | MB_X | MB_K | d | 95% | Holm-level interval | p (Holm) | MDD | resolved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | <4K | 76 | 98.7 / 97.4 / 85.5 | +13.2 | +1.3 | 42.9 | 5.6 | +0.073 | [-0.511, +0.460] | [-0.761, +0.522] | 0.656 | 0.873 | no |
| S | 4-8K | 106 | 88.7 / 88.7 / 52.8 | +35.8 | +0.0 | 42.9 | 12.5 | +0.836 | [+0.524, +1.144] | [+0.416, +1.244] | 0.001 | 0.544 | pos |
| S | 8-16K | 101 | 86.1 / 85.1 / 13.9 | +72.3 | +1.0 | 42.9 | 23.9 | +1.645 | [+1.367, +1.903] | [+1.273, +1.979] | 0.001 | 0.465 | pos |
| S | 16-32K | 82 | 53.7 / 48.8 / 1.2 | +52.4 | +4.9 | 42.9 | 47.6 | +1.121 | [+0.883, +1.358] | [+0.813, +1.428] | 0.001 | 0.410 | pos |
| S | cap | 35 | 34.3 / 31.4 / 11.4 | +22.9 | +2.9 | 42.9 | 67.5 | +0.491 | [+0.224, +0.788] | [+0.151, +0.879] | 0.001 | 0.498 | no |
| Sb | <4K | 76 | 98.7 / 97.4 / 97.4 | +1.3 | +1.3 | 25.2 | 5.6 | -0.181 | [-0.752, +0.209] | [-0.990, +0.261] | 0.619 | 0.853 | no |
| Sb | 4-8K | 106 | 88.7 / 88.7 / 80.2 | +8.5 | +0.0 | 25.2 | 12.5 | +0.337 | [+0.077, +0.602] | [-0.002, +0.709] | 0.034 | 0.454 | no |
| Sb | 8-16K | 101 | 86.1 / 85.1 / 39.6 | +46.5 | +1.0 | 25.2 | 23.9 | +1.808 | [+1.404, +2.210] | [+1.287, +2.325] | 0.001 | 0.706 | pos |
| Sb | 16-32K | 82 | 53.7 / 48.8 / 12.2 | +41.5 | +4.9 | 25.2 | 47.6 | +1.545 | [+1.179, +1.913] | [+1.058, +2.032] | 0.001 | 0.649 | pos |
| Sb | cap | 35 | 34.3 / 31.4 / 22.9 | +11.4 | +2.9 | 25.2 | 67.5 | +0.412 | [-0.029, +0.868] | [-0.157, +1.037] | 0.141 | 0.787 | no |

## Arms (n common items; capped = 0)

| arm | n | acc | cap % | closed % | tokens mean / median | failure types | rep capped / finished | margin med | low-margin % | entropy | lp | tail1k margin / entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 400 | 78.0 | 17.5 | 83.8 | 15818 / 12158 | {'correct': 312, 'cap_open_think': 65, 'wrong_answer': 18, 'cap_after_think': 5} | 0.324 / 0.191 | 6.30 | 8.1 | 0.385 | -0.313 | 8.46 / 0.280 |
| K | 400 | 76.2 | 19.5 | 83.0 | 15861 / 12866 | {'correct': 305, 'cap_open_think': 68, 'wrong_answer': 17, 'cap_after_think': 10} | 0.322 / 0.190 | 6.25 | 8.1 | 0.386 | -0.314 | 8.17 / 0.290 |
| S | 400 | 35.0 | 63.5 | 37.0 | 24959 / 32768 | {'cap_open_think': 252, 'correct': 140, 'wrong_answer': 6, 'cap_after_think': 2} | 0.361 / 0.206 | 5.22 | 9.1 | 0.436 | -0.355 | 5.84 / 0.405 |
| Sb | 400 | 54.2 | 42.2 | 58.5 | 20091 / 20100 | {'correct': 217, 'cap_open_think': 166, 'wrong_answer': 14, 'cap_after_think': 3} | 0.295 / 0.182 | 6.03 | 8.4 | 0.399 | -0.325 | 7.38 / 0.332 |

## By fp length bin: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| <4K | 76 | 98.7 / 1.3 / 5427 | 97.4 / 2.6 / 5459 | 85.5 / 14.5 / 11657 | 97.4 / 2.6 / 7187 |
| 4-8K | 106 | 88.7 / 4.7 / 9330 | 88.7 / 2.8 / 9264 | 52.8 / 42.5 / 21523 | 80.2 / 14.2 / 13342 |
| 8-16K | 101 | 86.1 / 5.0 / 17082 | 85.1 / 7.9 / 17672 | 13.9 / 85.1 / 30639 | 39.6 / 53.5 / 25331 |
| 16-32K | 82 | 53.7 / 43.9 / 27403 | 48.8 / 50.0 / 27064 | 1.2 / 98.8 / 32755 | 12.2 / 86.6 / 30993 |
| cap | 35 | 34.3 / 65.7 / 27238 | 31.4 / 68.6 / 26950 | 11.4 / 88.6 / 29591 | 22.9 / 77.1 / 27889 |

## By part: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| e90 | 200 | 79.5 / 18.0 / 15552 | 78.0 / 19.0 / 15949 | 36.0 / 63.0 / 24464 | 54.0 / 43.5 / 19959 |
| new200 | 200 | 76.5 / 17.0 / 16083 | 74.5 / 20.0 / 15772 | 34.0 / 64.0 / 25455 | 54.5 / 41.0 / 20223 |

## By level: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| Level 3 | 148 | 85.1 / 9.5 / 11707 | 87.2 / 8.1 / 11519 | 47.3 / 50.7 / 21246 | 68.2 / 27.7 / 15993 |
| Level 4 | 107 | 75.7 / 19.6 / 16381 | 70.1 / 24.3 / 16493 | 30.8 / 68.2 / 26724 | 48.6 / 46.7 / 21061 |
| Level 5 | 145 | 72.4 / 24.1 / 19597 | 69.7 / 27.6 / 19826 | 25.5 / 73.1 / 27447 | 44.1 / 53.8 / 23558 |

## Transitions R state -> arm state (capped / correct / finished_wrong), per fp bin

| arm | bin | transitions |
|---|---|---|
| K | <4K | {'capped->capped': 1, 'correct->capped': 1, 'correct->correct': 74} |
| K | 4-8K | {'capped->capped': 1, 'capped->correct': 2, 'capped->finished_wrong': 2, 'correct->capped': 2, 'correct->correct': 92, 'finished_wrong->finished_wrong': 7} |
| K | 8-16K | {'capped->capped': 2, 'capped->correct': 3, 'correct->capped': 6, 'correct->correct': 81, 'finished_wrong->correct': 2, 'finished_wrong->finished_wrong': 7} |
| K | 16-32K | {'capped->capped': 26, 'capped->correct': 9, 'capped->finished_wrong': 1, 'correct->capped': 14, 'correct->correct': 30, 'finished_wrong->capped': 1, 'finished_wrong->correct': 1} |
| K | cap | {'capped->capped': 20, 'capped->correct': 3, 'correct->capped': 4, 'correct->correct': 8} |
| S | <4K | {'capped->correct': 1, 'correct->capped': 11, 'correct->correct': 64} |
| S | 4-8K | {'capped->capped': 3, 'capped->correct': 1, 'capped->finished_wrong': 1, 'correct->capped': 39, 'correct->correct': 55, 'finished_wrong->capped': 3, 'finished_wrong->finished_wrong': 4} |
| S | 8-16K | {'capped->capped': 4, 'capped->correct': 1, 'correct->capped': 74, 'correct->correct': 13, 'finished_wrong->capped': 8, 'finished_wrong->finished_wrong': 1} |
| S | 16-32K | {'capped->capped': 36, 'correct->capped': 43, 'correct->correct': 1, 'finished_wrong->capped': 2} |
| S | cap | {'capped->capped': 22, 'capped->correct': 1, 'correct->capped': 9, 'correct->correct': 3} |
| Sb | <4K | {'capped->correct': 1, 'correct->capped': 2, 'correct->correct': 73} |
| Sb | 4-8K | {'capped->capped': 2, 'capped->correct': 2, 'capped->finished_wrong': 1, 'correct->capped': 11, 'correct->correct': 83, 'finished_wrong->capped': 2, 'finished_wrong->finished_wrong': 5} |
| Sb | 8-16K | {'capped->capped': 4, 'capped->correct': 1, 'correct->capped': 48, 'correct->correct': 39, 'finished_wrong->capped': 2, 'finished_wrong->finished_wrong': 7} |
| Sb | 16-32K | {'capped->capped': 35, 'capped->correct': 1, 'correct->capped': 34, 'correct->correct': 9, 'correct->finished_wrong': 1, 'finished_wrong->capped': 2} |
| Sb | cap | {'capped->capped': 21, 'capped->correct': 2, 'correct->capped': 6, 'correct->correct': 6} |

## Pooled

{"S": {"cost_pts": 43.0, "cost_per_mb": 1.0031338835670434}, "Sb": {"cost_pts": 23.75, "cost_per_mb": 0.9437402089436848}, "K": {"cost_pts": 1.7500000000000002, "cost_per_mb_mean_len": 0.06710698419673011}}
