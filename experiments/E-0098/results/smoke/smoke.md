# exec_1 smoke (arm w4fp = A0 anchor)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum): 778f835d1e59e3f2
Run E-0098-A0-smoke, GPU 6, 2 items of E-0090 items.json, cap 256, B 2: finished rc 0, 14 s, peak 5.3 GiB; both items hit the 256 cap (expected at cap 256).
Known answer 1 (W4 linears equal the kv4 arm's): W4Swap.check expected {linears_differ 0, values_differ 0}, actual {n 200, linears_differ 0, values_differ 0} (same line in the kv2 / kv4 runs of E-0097); tolerance 0.
Known answer 2 (KV bf16 = fp-run KV): by construction, the arm uses the same hyb93b.Engine(kvb=None) class as the fp arm (bf16 K/V, fp32 state) on the W4Swap model; layout: kv_alloc 0.5 GiB = 8 attn layers x 2 x nkv x D x Tmax x 2 bytes (bf16), state fp32 1.5 GiB. No separate bitwise compare of cache tensors was run (not done; stated).
Not done: registered scorer score.py smoke (E-0098 prereg has no per-arm win/kill rows for A0; A0 is attribution only), B 1 vs B 16 identity.
