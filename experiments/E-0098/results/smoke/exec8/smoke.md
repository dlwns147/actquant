# exec_8 batch-invariance check (real model, gs15 RTXPro6000, freeze98s.py --check; calibration traces only)
Expected: dNLL of a row identical (difference 0, tolerance 0) in a 16-row batch and alone. Actual: all equal.

| check | row (trace length gen) | batched | alone |
|---|---|---|---|
| S2 last batch (inv_s2.json) | 1689 | 0.012443714370332783 | 0.012443714370332783 |
| S2 last batch | 2510 | 0.01101314300106263 | 0.01101314300106263 |
| S4 HQ last batch (inv_s4.json) | 1689 | 0.741846981287272 | 0.741846981287272 |
| S4 HQ last batch | 1689 | 0.03370752452852422 | 0.03370752452852422 |
| S4 HQ last batch | 1948 | 0.06574765766131124 | 0.06574765766131124 |
| S4 HQ row scored by the MAIN run in its batch (inv_s4_main.json) | 20876 | 0.11634613601484267 | 0.11634613601484267 |

Across processes / GPUs (max |diff| 0.0): S2 shard2 vs inv_s2 batch 16/16; S4 shard0 vs inv_s4 batch 16/16; S2 shard2 vs the PI's stage-3s smoke (other batch composition) 3/3.
Not checked: an S2 row against a value of the main S2 run (its finished rows are 30k+ tokens, ~1 h each alone). The merge's duplicate check covers any overlap.
Attention backend: sdpa entry of ALL_ATTENTION_FUNCTIONS (same code path as the main runs).
No per_unit.jsonl / score.py: calibration scorer only, no verdict units.
