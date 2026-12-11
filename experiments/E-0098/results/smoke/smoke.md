# exec_1 smoke (arm w4fp = A0 anchor)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum): 778f835d1e59e3f2
Run E-0098-A0-smoke, GPU 6, 2 items of E-0090 items.json, cap 256, B 2: finished rc 0, 14 s, peak 5.3 GiB; both items hit the 256 cap (expected at cap 256).
Known answer 1 (W4 linears equal the kv4 arm's): W4Swap.check expected {linears_differ 0, values_differ 0}, actual {n 200, linears_differ 0, values_differ 0} (same line in the kv2 / kv4 runs of E-0097); tolerance 0.
Known answer 2 (KV bf16 = fp-run KV): by construction, the arm uses the same hyb93b.Engine(kvb=None) class as the fp arm (bf16 K/V, fp32 state) on the W4Swap model; layout: kv_alloc 0.5 GiB = 8 attn layers x 2 x nkv x D x Tmax x 2 bytes (bf16), state fp32 1.5 GiB. No separate bitwise compare of cache tensors was run (not done; stated).
Not done: registered scorer score.py smoke (E-0098 prereg has no per-arm win/kill rows for A0; A0 is attribution only), B 1 vs B 16 identity.

## exec_5: cluster port (Slurm, tf5 image, sdpa) vs gs15. Full values: results/smoke/cluster_vs_gs15.json (code/compare_cluster.py)
| check | expected | actual on RTXPro6000 | actual on H200 NVL | tolerance |
|---|---|---|---|---|
| A0 (w4fp), 2 items x 256 tokens, B 2 | gs15 tokens / margins / lps / ents | identical (max diff 0) | math|40 same tokens (max d margin 0.38, d lp 0.158); math|90 differs from token 134 | exact |
| stage 3s, 10 shared keys | gs15 dNLL | 10 / 10 bitwise | 0 / 10; abs diff 5.3e-4 to 4.2e-3 | exact |
| pick (Tc_4) and pg (Tc_6), 2 items x 256, B 2 | gs15 E-0097 smoke7 | identical (max diff 0) | not run | exact |
| weight files (4), sha256 | gs15 | 4 / 4 OK | - | exact |
No per_unit.jsonl / score.py check and no known-answer contrast: no verdict units were scored (port only).
Code hash (find code -type f, __pycache__ excluded): 363da3c868ce7a4c
