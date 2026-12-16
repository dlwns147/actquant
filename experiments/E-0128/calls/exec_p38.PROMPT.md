# E-0128 p38 — Is the DG82 − DW82 gap real? Seed-batch split (records only, CPU, fast)
No GPU. Executor: sonnet. Write results/probes/p38.md (Korean, paired SE) + report.md p38 section. Finish within 30 min.
Contrast: kind attribution. Varied: seed batch (seeds 0-3 vs 4-5) and run batch (launch time / code version). Held fixed: plans, items (p12 120), cap 16,384. Shared unit: item x seed.
Already measured: p37 A: DG82 − DW82 = +8.96±1.84 on seeds 0-3 but −0.83±2.29 on seeds 4-5 (+5.69±1.39 overall); 93 % of the gap is cap rows. p24 noted JW82 seed halves differ by 5.8 pt.
Plan: one call. Seeds 4-5 runs differ in setup (code / vLLM / codec version, fp8 clamp, GPU, harness flags) -> the 6-seed gap is a bundle; report which seeds are comparable and recompute every p24/p27 pair on comparable seeds only. Same setup -> the split is noise; report the binomial / item-level variance that explains it.
Do:
1. For every p24 / p27 accuracy arm (D82, DG82, DW82, JW82, J72, JG72, JW72, G82, D93): per seed, the launch time, host GPU, script + code version (file mtimes / hashes of the harness, fq125, codec, plan file), vLLM flags, cap; from jobs.jsonl lines, logs and the pu files' own metadata. Table: arm x seed -> setup fingerprint. Flag any arm whose seeds 4-5 (or any seed) differ in fingerprint from its seeds 0-3.
2. Per-seed accuracy and cap-hit per arm; paired DG82 − DW82, JG72 − JW72, D82 − DW82, DG82 − D82 per seed (SE over items) and per seed group; test of heterogeneity across seeds (item-level permutation).
3. Cap rows: for DW82 vs DG82, are the extra cap rows the same items across seeds (item-driven) or different items each seed (seed-driven)? Count items capped in >= 3 of 6 seeds per plan; overlap between plans.
4. One line per pair: the gap on fingerprint-comparable seeds only.
