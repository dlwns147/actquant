# E-0098 exec_11 smoke: fast state stores (code/state98f.py, engine98g.py), gs15 GPU 7 (RTXPro6000, aqrl_main, sdpa)

Code hash at the smoke (code/, no __pycache__): `06457a8071787891`. Changed after the smoke (none touches the S2 / S3 decode path):
test98g.py Bmax formula (+ state bytes, 16 GiB margin); gdn98f.py (GQA + cu_seqlens=None, OFF by default); state98f.py Sb check (check mode only).
Hash at hand-over: `e8490f7d2b9edb18`.

## Sanity tests (expected, actual, tolerance)
| test | expected | actual | tolerance |
|---|---|---|---|
| unit (results/exec_11/gs15/unit/unit_codec.json): encode kernel ('exact') -> decode vs statecodecs.fit_codes, 24 layers x 128 rows x 32 heads, synthetic heavy-tailed states | 0 differing values | 0 / 1,610,612,736 (0 / 98,304 heads) | bitwise |
| same, encode kernel 'fused' (E98G_ENC=fused, single kernel) | 0 | 163,045 values, 1,631 / 98,304 heads (1.66 %), max rel per head 0.015 | not accepted (other summation order) |
| join packing (torch codes -> store layout -> decode kernel) | 0 | 0 / 1.61e9 | bitwise |
| PW decode kernel O + sum_j p_j v_j^T (8 entries, 3 zero) vs torch | 0 | 0 / 3.22e9 | bitwise |
| FP8 queue codes x scale vs statequant fp8_vec | 0 | 0 / 2.01e8 | bitwise |
| in-model known S3 (math|40, 64 tokens, B 1, check=True): stored state vs torch codec on the same input, every decode step and layer | 0 | 0 / 792,723,456 (1,512 layer steps), join 0 / 12.6M | bitwise |
| in-model known S2 (same) + PW queue vs fp8_vec | 0 | state 0 / 792.7M, queue 0 / 7.13e9, join 0 | bitwise |
| in-model known Sb | 0 | the smoke counted values only (no comparison: check added after the smoke; the chain's `known` part runs it) | - |

## Known-answer contrast
The fused encoder vs the exact one on the same inputs: differing heads 1,631 vs 0 (predicted: > 0 for fused because the row-mean /
column-sum reductions are summed in another order before an fp16 rounding; 0 for exact because those reductions are torch's own ops
on the same shapes). Observed as predicted.

## Speed probe (B 256 x 128 tokens, prefill of 256 items included, graph on)
S3 287 tok/s (peak 68.9 GiB, graph 2 captured / 252 replays), S2 237 tok/s (69.9 GiB), Sb: OOM at B 256 (batch test now sizes B with the state bytes).
score.py: not applicable (no production row or verdict item in this call).
