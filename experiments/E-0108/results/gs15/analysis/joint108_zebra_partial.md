### ZebraLogic cell accuracy (100 puzzles, cap 16,384; bins by A0 generated length)

| bin | n (paired) | A0 |
|---|---|---|
| <4K | 0 | - |
| 4-8K | 8 | 1.000 / 298.1 MB |
| 8-16K | 54 | 0.998 / 469.3 MB |
| cap | 38 | 0.000 / 629.8 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 |
|---|---|
| <4K | - |
| 4-8K | 1.000 (n 8) |
| 8-16K | 0.998 (n 54) |
| cap | 0.000 (n 38) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| <4K |  |  |  |
| 4-8K | A0 | A0 |  |
| 8-16K | A0 | A0 |  |
| cap | A0 | A0 |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | <4K | 4-8K | 8-16K | cap | changes with length? |
|---|---|---|---|---|---|
| 300 | - | A0 | - | - | no |
| 400 | - | A0 | - | - | no |
| 500 | - | A0 | A0 | - | no |
| 750 | - | A0 | A0 | A0 | no |
| 1000 | - | A0 | A0 | A0 | no |
| 1500 | - | A0 | A0 | A0 | no |

### ZebraLogic cell accuracy (bins by puzzle size = rows x columns)

| bin | n (paired) | A0 |
|---|---|---|
| size<=12 | 0 | - |
| size 13-20 | 28 | 0.961 / 411.5 MB |
| size 21-25 | 35 | 0.771 / 507.8 MB |
| size>=26 | 37 | 0.216 / 604.4 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 |
|---|---|
| size<=12 | - |
| size 13-20 | 0.961 (n 28) |
| size 21-25 | 0.771 (n 35) |
| size>=26 | 0.216 (n 37) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| size<=12 |  |  |  |
| size 13-20 | A0 | A0 |  |
| size 21-25 | A0 | A0 |  |
| size>=26 | A0 | A0 |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | size<=12 | size 13-20 | size 21-25 | size>=26 | changes with length? |
|---|---|---|---|---|---|
| 500 | - | A0 | - | - | no |
| 750 | - | A0 | A0 | A0 | no |
| 1000 | - | A0 | A0 | A0 | no |
| 1500 | - | A0 | A0 | A0 | no |

### ZebraLogic cell accuracy (all puzzles)

| bin | n (paired) | A0 |
|---|---|---|
| all | 100 | 0.619 / 516.6 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 |
|---|---|
| all | 0.619 (n 100) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| all | A0 | A0 |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | all | changes with length? |
|---|---|---|
| 750 | A0 | no |
| 1000 | A0 | no |
| 1500 | A0 | no |

whole-puzzle value / parsed / hit cap (own n):

| arm | n | value | parsed | hit cap |
|---|---|---|---|---|
| A0 | 100 | 0.600 | 0.62 | 0.38 |
