# E-0097 exec_1 smoke / known answers (code hash 36559b26b9a012cb (my 8 files: engine97 env job known97 lib97 mem97 score97 test97; code/prep97*.py and run97.py were added by another session during this call, not run or reviewed by me); GPU 0 and 3, RTX PRO 6000; Qwen3.5-4B, W4 awqclipstd packed, wcheck {'n': 200, 'linears_differ': 0, 'values_differ': 0})
Engine-only call: no arm, pick or MATH item was run, so there is no per_unit.jsonl / score.py smoke (prereg predictions are not touched).
Attention layers [3, 7, 11, 15, 19, 23, 27, 31]. Mixed config: K widths [4, 2, 3, 4, 2, 3, 4, 2], V widths [2, 4, 3, 2, 4, 3, 2, 4].

| known answer | expected | actual | tolerance | result |
|---|---|---|---|---|
| (a) all layers 4 == engine93hq kv4, 4 items, cap 1,024, greedy | tokens + per-step max logit identical | tokens equal 4/4, max-logit lists equal 4/4 (max abs 0.0), lengths [1024, 1024, 1024, 1024] | 0 | PASS |
| (a) all layers 3 == engine93hq kv3, same | same | tokens equal 4/4, max-logit equal 4/4 | 0 | PASS |
| (b) stored codes (dequantized) per layer == e61 fq_masked (K, width bk) / fq_asym (V, width bv) on the rotated BF16 inputs, 2 prompts, 200 decode steps (ring pack path included) | 0 differing values | 16 (layer,row) pairs, 224 tokens each, k_diff 0, v_diff 0 | 0 | PASS |
| (c) mixed config B 1 vs B 16, 8 items cap 1,024 | identical tokens | tokens equal 8/8, max-logit lists equal 8/8 | 0 | PASS |
| (d) scorer: teacher-forced dNLL vs production decode (EngineR fake rotated KIVI, one component, trace forced), 8 components x 4 fp traces (2,048 tokens) | abs diff <= 0.002 per pair | max abs diff 0.00193, sd 0.00050, mean -0.00035, n 32 | 0.002 | PASS (margin 0.00007) |

Known-answer contrast (scorer): the K width contrast on layer 3, width 2, mean over the 4 traces: dNLL_tf 0.00090, dNLL_decode 0.00128; V width 4 on layer 31: -0.00010 / 0.00023. Same sign and size by both routes; width 2 > width 4 as the formula predicts. (No registered win/kill difference exists at this call.)
Note: a first run of test (d) had a harness bug (the driver used item 0's choose for every row; max diff 0.0024, fp TF-vs-decode mean abs lp 0.5-0.67 on rows 1-3). Fixed in test97.py (per-item dispatch); old output kept as test97_harness_bug.json.

## exec_8: finalize smoke (production scorer, 2 items per part = 4 units per arm)
- code hash 5bac8bd232bd5e24 (all of code/). `bash code/finalize.sh --smoke 2`; `python3 scripts/score.py experiments/E-0097 --results results/smoke`: verdict hold, problems [], units_short {'acc/T/knap_long': 4, 'acc/T/knap': 4} (expected for a smoke); win value -0.25 not met n {'T/knap_long': 4, 'T/knap': 4}; kill value -0.25 met n {'T/knap_long': 4, 'T/knap': 4}.
- Sanity (expected / actual / tolerance): E-0090-200 fp accuracy 87.5 (E-0096 report) / 87.5 / 0.
- Known-answer contrast: fp - uniform KV2 on E-0090's 200 = +22.5 points (PI re-score, decisions Q-045) / +22.5 (from the full run's metrics.json) / 0. Sign: positive, as group - rival predicts.
- Decision-rule function: 4 synthetic interval cases asserted inside finalize97.py (REPLACE, UNRESOLVED by non-inferiority, LOSS, UNRESOLVED), all pass.
