# E-0084 smoke
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, run in experiments/E-0084): 38de943d3d99bffcb747609f61bc4dae4bac6e275be2bd7175c04b56ce5508e1

## Sanity (reproduction)
a2 (KIVI KV4, S8EF, W4) through E-0084's code, nothink greedy 1K, E-0068's first batch (first 100 test items, bs 100).
Expected: token ids identical to E-0068's stored a2 outputs (tolerance: exact). Actual: identical_ids 100/100, same_correct 100/100,
acc 0.89 vs 0.89 (results/smoke/repro.json; run E-0084-smoke-repro-a2). PASS.
Layer check: attention layers of the 4B are [3,7,11,15,19,23,27,31]; a2mix gives layers 27, 31 KV4 and the other six KV2 (mean 2.5 b).

## Production run on 2 items
2 GSM8K TRAIN smoke items (items 51, 156; never test items), arms a2k3, a2mix, a2, a3, nothink greedy / sampled 1K and think sampled
(cap overridden to 2048, smoke only): run E-0084-smoke-lane, rc 0. finalize84.py --smoke --expect 2: problems []. 
python scripts/score.py experiments/E-0084 --results results/smoke: verdict none, problems ["no predictions block with rows in prereg.md"]
(measurement prereg, by design), lock_ok true, source results/smoke/per_unit.jsonl.

## Known-answer contrast
Constructed arms x (correct on 70 of 100 units) and y (50 of 100, subset of x's): registered paired difference (arm - ref) predicted
+0.20, arm-only 20, ref-only 0. code/contrast.py: diff +0.20, arm_only 20, ref_only 0, CI95 [0.13, 0.28], sign p 1.9e-6. PASS (results/smoke/contrast.txt).
