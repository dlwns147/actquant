## Verdict (S arm, GGA@44): INCONCLUSIVE; (Sb arm, bf16): INCONCLUSIVE
MB freed per sequence: S 42.87, Sb 25.17; K = 2,048 B x mean total length per bin: <4K 7.7, 16-32K 37.5

## d(b) per bin, points per MB (negative = state cheaper per MB)

| state arm | bin | n | R / K / X acc % | cost_X pts | cost_K pts | MB_X | MB_K | d | 95% | Holm-level interval | p (Holm) | MDD | resolved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | <4K | 2 | 50.0 / 0.0 / 0.0 | +50.0 | +50.0 | 42.9 | 7.7 | -5.359 | [-11.928, +0.000] | [-11.928, +0.000] | 0.939 | 12.839 | no |
| S | 16-32K | 2 | 0.0 / 0.0 / 0.0 | +0.0 | +0.0 | 42.9 | 37.5 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | 1.000 | 0.000 | no |
| Sb | <4K | 2 | 50.0 / 0.0 / 0.0 | +50.0 | +50.0 | 25.2 | 7.7 | -4.538 | [-10.287, +0.000] | [-10.287, +0.000] | 0.909 | 11.057 | no |
| Sb | 16-32K | 2 | 0.0 / 0.0 / 0.0 | +0.0 | +0.0 | 25.2 | 37.5 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | 1.000 | 0.000 | no |

## Arms (n common items; capped = 0)

| arm | n | acc | cap % | closed % | tokens mean / median | failure types | rep capped / finished | margin med | low-margin % | entropy | lp | tail1k margin / entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 4 | 25.0 | 75.0 | 25.0 | 3804 / 4096 | {'cap_open_think': 3, 'correct': 1} | 0.115 / 0.074 | 5.53 | 9.0 | 0.410 | -0.339 | 4.41 / 0.491 |
| K | 4 | 0.0 | 100.0 | 25.0 | 4096 / 4096 | {'cap_open_think': 3, 'cap_after_think': 1} | 0.117 / nan | 5.03 | 9.0 | 0.423 | -0.350 | 3.83 / 0.529 |
| S | 4 | 0.0 | 100.0 | 0.0 | 4096 / 4096 | {'cap_open_think': 4} | 0.152 / nan | 4.69 | 9.4 | 0.434 | -0.355 | 3.78 / 0.490 |
| Sb | 4 | 0.0 | 100.0 | 0.0 | 4096 / 4096 | {'cap_open_think': 4} | 0.119 / nan | 5.19 | 9.4 | 0.431 | -0.343 | 3.86 / 0.513 |

## By fp length bin: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| <4K | 2 | 50.0 / 50.0 / 3512 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 |
| 16-32K | 2 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 |

## By part: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| e90 | 4 | 25.0 / 75.0 / 3804 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 |

## By level: n; acc % / cap % / mean tokens per arm

| level | n | R | K | S | Sb |
|---|---|---|---|---|---|
| Level 3 | 1 | 100.0 / 0.0 / 2928 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 |
| Level 5 | 3 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 | 0.0 / 100.0 / 4096 |

## Transitions R state -> arm state (capped / correct / finished_wrong), per fp bin

| arm | bin | transitions |
|---|---|---|
| K | <4K | {'capped->capped': 1, 'correct->capped': 1} |
| K | 16-32K | {'capped->capped': 2} |
| S | <4K | {'capped->capped': 1, 'correct->capped': 1} |
| S | 16-32K | {'capped->capped': 2} |
| Sb | <4K | {'capped->capped': 1, 'correct->capped': 1} |
| Sb | 16-32K | {'capped->capped': 2} |

## Pooled

{"S": {"cost_pts": 25.0, "cost_per_mb": 0.5832173741668856}, "Sb": {"cost_pts": 25.0, "cost_per_mb": 0.9934107462565104}, "K": {"cost_pts": 25.0, "cost_per_mb_mean_len": 1.1069627068691905}}
