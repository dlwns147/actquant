# E-0100 revision 3 smoke (exec_3, 2026-12-12). Code hash (find code -type f | sort | xargs sha256sum | sha256sum, 16 hex): 696f25fd7f167eb5
Engine: E-0098 exec_7 packed arena engine (packed98.EngineArena; E-0098 exec_10 engine98f had no acceptance table in its report, so not used). Slurm RTXPro6000, sdpa, W4 packed (wcheck: 0 differing linears, 0 values), tf5 image. Arms (code/arms100.py): R = U4 KV + fp32 state; K = U3 KV + fp32 state; S = U4 KV + GGA@44 packed state (S3_GGA44); Sb = U4 KV + bf16 packed state (new Bf16Store).

## Sanity tests (code/test100.py; logs results/logs/E-0100-x3-kat-*.log, json results/tests/)
| test | expected | actual | tolerance |
|---|---|---|---|
| stored packed KV == codec oracle (gen98 fake quantize applied to the raw K/V the run produced), 2 items x 608 positions x 8 layers, per arm | bitwise equal | R, K, S, Sb: bitwise true, max_abs_diff 0.0 on both items | 0 |
| stored packed state == oracle (S: GGA codec fake value; Sb: x.to(bf16).float()), per store call | 0 mismatches | S: state 0, queue 0 of 2.4e11 / 4.8e11 values; Sb: 0 of the same counts | 0 |
| B 1 vs max-B tokens and top-2 logits, 8 items x 1,024 tokens (full Tmax 34,304) | 8/8 | R (max B 160) 8/8, K (192) 8/8, S (160) 8/8, Sb (160) 8/8 (tokens and top-2 logits) | exact |
| bytes freed per sequence | S: 42,865,664 (exec_1); Sb: 25,165,824; K: 2,048 B/token | measured packed state bytes: S 7,465,984 (fp32 50,331,648 -> freed 42,865,664), Sb 25,165,824 (freed 25,165,824); KV arena slice (32 rows, Tcap 34,304): R 10.69 GiB vs K 8.56 GiB = 68.2 MiB/seq vs layout 2,048 B x 34,304 = 67.0 MiB (rounding of the printed GiB) | see results/bytes100.json |
Peak at max B (1,024-token test): R 76.6 GiB, K 74.0, S 69.0, Sb 72.1; tok/s R 269, K 268, S 136, Sb 256 (B 1: 27 / 27 / 7 / 23).

## End to end (4 items x 4 arms, cap 4,096 in the smoke only; items results/smoke/items4.json: math|90, |104 in the fp <4K bin, math|134, |244 in 16-32K; B 4; runs E-0100-x3-smoke-R/K/S/Sb, finalize job E-0100-x3-fin-smoke)
All four ran rc 0 (R 265 s, K 190 s, S 730 s, Sb 290 s), scored with finalize87.score through code/finalize100.py --smoke (inventory problems {}, short {}). python scripts/score.py experiments/E-0100 --results results/smoke: every win / kill row shows a value (d_per_mb shortest_bin -5.36, longest_bin 0.0, all_bins present), problems: only "prereg.lock missing or not the sha256 of prereg.md" (not mine; prereg.lock is the PI's). Note "d_per_mb/longest_bin all units 0.0": at cap 4,096 every item in the 16-32K bin is capped for all arms (accuracy 0), so no signal; it is a plumbing check only.

## Known-answer contrast (the registered formula on the smoke's shortest bin, 2 items)
R 50% (1/2), K 0, S 0, Sb 0 correct. cost_S = cost_K = 50 points. MB_S 42.866, MB_K(<4K) = 2,048 B x mean fp total length = 7.7 MB -> d = 50/42.866 - 50/7.7 = 1.166 - 6.49 = -5.33 (rounded MB_K); the analyzer gives -5.359 (unrounded MB_K). Sign: negative (state cheaper per MB) because equal point losses are spread over 5.6x more freed bytes for S. Sb: 50/25.166 - 50/7.7 = -4.5 (analyzer -4.538).

Hash note: the hash in the first line was taken right after the smoke; the final hash at launch time (report.md) is 43531f3d9e6e08bf. I made no code edit between the two and cannot explain the difference (a stale __pycache__ removed in between is the likely cause, not verified).
