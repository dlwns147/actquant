### HELMET (11 judge-free tasks pooled, each item weight 1; bins = input length; mixed metrics: EM / NDCG@10 / accuracy / rougeL)

| bin | n (paired) | A0 |
|---|---|---|
| 16K | 1015 | 0.557 / 512.9 MB |
| 32K | 0 | - |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 |
|---|---|
| 16K | 0.557 (n 1015) |
| 32K | - |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| 16K | A0 | A0 |  |
| 32K |  |  |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | 16K | 32K | changes with length? |
|---|---|---|---|
| 750 | A0 | - | no |
| 1000 | A0 | - | no |
| 1500 | A0 | - | no |


HELMET per task (own n; * = small-n task: MS MARCO n 39 at 16K, InfBench-MC n 76 at 16K, read as indicative only):

| task @ bin | A0 |
|---|---|
| he_banking77 @ 16K | 0.500 (100) |
| he_banking77 @ 32K | - |
| he_clinic150 @ 16K | 0.420 (100) |
| he_clinic150 @ 32K | - |
| he_hotpotqa @ 16K | 0.570 (100) |
| he_hotpotqa @ 32K | - |
| he_infbench_mc* @ 16K | 0.447 (76) |
| he_infbench_mc* @ 32K | - |
| he_infbench_qa @ 16K | 0.276 (100) |
| he_infbench_qa @ 32K | - |
| he_msmarco* @ 16K | 0.632 (39) |
| he_msmarco* @ 32K | - |
| he_nq @ 16K | 0.610 (100) |
| he_nq @ 32K | - |
| he_popqa @ 16K | 0.570 (100) |
| he_popqa @ 32K | - |
| he_trec_coarse @ 16K | 0.740 (100) |
| he_trec_coarse @ 32K | - |
| he_trec_fine @ 16K | 0.550 (100) |
| he_trec_fine @ 32K | - |
| he_triviaqa @ 16K | 0.830 (100) |
| he_triviaqa @ 32K | - |

### HELMET pooled without the small-n tasks (MS MARCO, InfBench-MC)

| bin | n (paired) | A0 |
|---|---|---|
| 16K | 900 | 0.563 / 511.9 MB |
| 32K | 0 | - |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 |
|---|---|
| 16K | 0.563 (n 900) |
| 32K | - |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| 16K | A0 | A0 |  |
| 32K |  |  |  |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | 16K | 32K | changes with length? |
|---|---|---|---|
| 750 | A0 | - | no |
| 1000 | A0 | - | no |
| 1500 | A0 | - | no |


HELMET chain wall time per arm and length (min):

| arm | 16k | 32k |
|---|---|---|
| A0 | 8.6 | - |
| R | running | - |
| K | - | - |
| K2 | - | - |
| S5 | - | - |
| K3S5 | - | - |
| K2S5 | - | - |

expected end of the chain: 2026-12-12 20:40 (latest event + mean time of finished runs of the same length; 32k before any finished = 2.2 x 16k)
