# E-0096 p3 smoke (descriptive probe; not part of the locked verdict)

Runs: E-0096-p3smoke-a (GPU 2: fp [per-token decode version], hf_pad_pace, hf_one_fp, eng_fp) and E-0096-p3smoke-b (GPU 4: hf_pad_fp, hf_one_pace,
eng_pace), both rc 0, the 4 traces cut to their first 300 generated tokens (--maxlen 300); outputs results/p3/smoke/. Then E-0096-p3smoke2 (GPU 2, rc 0,
results/p3/smoke2/): the final fp variant (one chunked teacher-forced pass, 2048-token calls) and the per-trace form (hf_one_fp --idx 309).

Sanity checks (expected / actual / tolerance):
- Prompt token counts recomputed from items.json == prompt_len of the fp rows: asserted for all 4 traces (91: 141, 309: 38, 407: 74, 427: 84). pass.
- W4 packed vs fake (W4Swap.check, engine variants): expected 0 differing linears / 0 differing values; actual {n: 200, linears_differ: 0, values_differ: 0}. pass.
- Chunked fp pass vs per-token decode fp (same model, no quantizer; only the GDN chunk vs recurrent kernel and the sdpa call shapes differ):
  mean NLL per trace, expected equal within 0.005 nats; actual chunked [0.2040, 0.1815, 0.2511, 0.1145] vs decode [0.2040, 0.1826, 0.2514, 0.1141]
  (max |diff| 0.0011). pass.
- Per-trace process (hf_one_fp --idx 309) vs the 4-trace sequential process: expected identical (same batch-1 generate); actual 0.2025 vs 0.2025. pass.
- Teacher forcing: every variant records exactly len(gen_ids) predictions per trace (asserted).
- Known-answer contrast: hf_pad_fp vs hf_one_fp differ only by left padding and give 300-token mean NLL deltas within 0.002 of each other
  (+0.0151 vs +0.0139), and hf_one_fp vs eng_fp (both W4 + KIVI4 + fp32 state, no rotation, no padding) agree per trace within 0.0015
  (0.2162/0.2162, 0.2025/0.2040, 0.2696/0.2693, 0.1194/0.1190): the two implementations of the same rule give the same NLL at 300 tokens.
- analyze3.py ran on the smoke outputs (results/p3/smoke/p3_table.md).
Code hash (find code -type f, no .pyc | sort | sha256sum, first 16): 68a9d24468762e1b (after the lane3.sh / launch3.sh wrappers were written; tf3.py / analyze3.py = smoked versions).
