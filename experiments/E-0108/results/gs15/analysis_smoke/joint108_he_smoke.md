### HELMET (11 judge-free tasks pooled, each item weight 1; bins = input length; mixed metrics: EM / NDCG@10 / accuracy / rougeL)

| bin | n (paired) | A0 | K2S5 |
|---|---|---|---|
| 16K | 22 | 0.440 / 507.2 MB | 0.431 / 74.7 MB |
| 32K | 22 | 0.532 / 972.2 MB | 0.513 / 140.6 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | K2S5 |
|---|---|---|
| 16K | 0.440 (n 22) | 0.431 (n 22) |
| 32K | 0.532 (n 22) | 0.513 (n 22) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| 16K | K2S5 < A0 | K2S5 < A0 | A0 - K2S5: +0.009 [-0.023, +0.050] (n 22) |
| 32K | K2S5 < A0 | K2S5 < A0 | A0 - K2S5: +0.019 [+0.000, +0.056] (n 22) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | 16K | 32K | changes with length? |
|---|---|---|---|
| 80 | K2S5 | - | no |
| 100 | K2S5 | - | no |
| 125 | K2S5 | - | no |
| 150 | K2S5 | K2S5 | no |
| 200 | K2S5 | K2S5 | no |
| 250 | K2S5 | K2S5 | no |
| 300 | K2S5 | K2S5 | no |
| 400 | K2S5 | K2S5 | no |
| 500 | K2S5 | K2S5 | no |
| 750 | A0 | K2S5 | yes |
| 1000 | A0 | A0 | no |
| 1500 | A0 | A0 | no |


HELMET per task (own n; * = small-n task: MS MARCO n 39 at 16K, InfBench-MC n 76 at 16K, read as indicative only):

| task @ bin | A0 | K2S5 |
|---|---|---|
| he_banking77 @ 16K | 0.500 (2) | 0.500 (2) |
| he_banking77 @ 32K | 1.000 (2) | 1.000 (2) |
| he_clinic150 @ 16K | 0.000 (2) | 0.000 (2) |
| he_clinic150 @ 32K | 0.000 (2) | 0.000 (2) |
| he_hotpotqa @ 16K | 0.000 (2) | 0.000 (2) |
| he_hotpotqa @ 32K | 0.500 (2) | 0.500 (2) |
| he_infbench_mc* @ 16K | 1.000 (2) | 1.000 (2) |
| he_infbench_mc* @ 32K | 1.000 (2) | 1.000 (2) |
| he_infbench_qa @ 16K | 0.071 (2) | 0.071 (2) |
| he_infbench_qa @ 32K | 0.143 (2) | 0.143 (2) |
| he_msmarco* @ 16K | 0.270 (2) | 0.170 (2) |
| he_msmarco* @ 32K | 0.204 (2) | 0.000 (2) |
| he_nq @ 16K | 1.000 (2) | 1.000 (2) |
| he_nq @ 32K | 1.000 (2) | 1.000 (2) |
| he_popqa @ 16K | 0.500 (2) | 0.500 (2) |
| he_popqa @ 32K | 0.000 (2) | 0.000 (2) |
| he_trec_coarse @ 16K | 0.500 (2) | 0.500 (2) |
| he_trec_coarse @ 32K | 0.500 (2) | 0.500 (2) |
| he_trec_fine @ 16K | 0.000 (2) | 0.000 (2) |
| he_trec_fine @ 32K | 0.500 (2) | 0.500 (2) |
| he_triviaqa @ 16K | 1.000 (2) | 1.000 (2) |
| he_triviaqa @ 32K | 1.000 (2) | 1.000 (2) |

### HELMET pooled without the small-n tasks (MS MARCO, InfBench-MC)

| bin | n (paired) | A0 | K2S5 |
|---|---|---|---|
| 16K | 18 | 0.397 / 502.6 MB | 0.397 / 74.0 MB |
| 32K | 18 | 0.516 / 964.2 MB | 0.516 / 139.6 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | K2S5 |
|---|---|---|
| 16K | 0.397 (n 18) | 0.397 (n 18) |
| 32K | 0.516 (n 18) | 0.516 (n 18) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| 16K | K2S5 | K2S5 |  |
| 32K | K2S5 | K2S5 |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | 16K | 32K | changes with length? |
|---|---|---|---|
| 80 | K2S5 | - | no |
| 100 | K2S5 | - | no |
| 125 | K2S5 | - | no |
| 150 | K2S5 | K2S5 | no |
| 200 | K2S5 | K2S5 | no |
| 250 | K2S5 | K2S5 | no |
| 300 | K2S5 | K2S5 | no |
| 400 | K2S5 | K2S5 | no |
| 500 | K2S5 | K2S5 | no |
| 750 | K2S5 | K2S5 | no |
| 1000 | K2S5 | K2S5 | no |
| 1500 | K2S5 | K2S5 | no |


HELMET chain wall time per arm and length (min):

| arm | 16k | 32k |
|---|---|---|
| A0 | running | - |
| R | - | - |
| K | - | - |
| K2 | - | - |
| S5 | - | - |
| K3S5 | - | - |
| K2S5 | - | - |
