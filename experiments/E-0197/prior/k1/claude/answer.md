```
VERDICT: GO — at an equal 60 MB peak, nobody has compared "lower KV blocks only when memory is full" with a static 2-bit plan that spends its spare bytes on the first blocks at 3 bit, on a hybrid with recurrent state, so the size is unknown and this comparison is the first measurement.

Steps: (1) fix a hard cap on KV plus recurrent state; (2a) keep the KV in high precision and lower it only when the cap is reached, or (2b) a static 2-bit code, with the spare bytes going to the prompt and the first own tokens at 3 bit; (3) 8K-token hard maths and puzzles, then compare accuracy.

Closest works
- PM-KVQ, arXiv:2505.18610v2 (2026-07), full HTML opened. Same as step 2a. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy", going 16→8→4→2. Differs at step 2b: it is compared only with KIVI at a fixed bit width. App. C.3 says PM-KVQ "occupies more memory than KIVI before the KV cache bit-width is reduced", so the static arm never spends its spare bytes. Both arms keep the first and last 128 tokens at 16 bit (§4.1.2). Gain: 2-bit Qwen-7B AIME24 40.00 vs 32.08 (Table 2). Dense models only, no recurrent state, simulated quantization.
- Kitty, arXiv:2511.18643 (2025-11), HTML opened. Same as step 2b for the prefix: keeping the first 32 tokens at full precision over KIVI-K2V2 lifts Qwen3-8B MATH from 47.29 to 74.92 and AIME24 from 57.00 to 67.67 (§3.1, Table 2), +8.28 on average. Differs: static only, prefix bytes not counted against a cap, no progressive arm.
- Downshift, arXiv:2612.18060 (2026-12), abstract only. Lowers nested INT8 KV codes to INT4 or 2 bit "to memory pressure and decode latency". It measures SLO misses, not reasoning accuracy against a static plan at equal memory.

Ids
2505.18610 / v2 PM-KVQ: part (step 2b missing)
2511.18643 Kitty: part (step 2a missing)
2612.18060 Downshift: part (step 3)
2603.08727 ARKV: part (step 2b, BF16/FP8/evict; listing only)
2611.29497 Gossamer: part (step 2b; listing only)
2608.23599 Geodesia-KV: part (one-way demotion, PPL only, step 3)
2609.33536 ElasticKV: part (step 3)
2403.01241 IntactKV: part (step 2b only, no cap)
2510.10964 Not All Bits Are Equal: different (step 2, tokens vs bits)
2502.04420 KVTuner: different (layer plan, step 2b)
2609.07966 MetaKV: different (one choice at admission)
rStation kv_cache_pareto_frontier/1: different (question-guided pages)
NeurIPS2026-LCFM-173810 / 2610.15139: different (state only)
2411.13476: different (BF16 RoPE)
sglang#51531: different (state dtype)

Is the need real (from what I opened)? Yes. Under a hard cap, PM-KVQ's gains over a static plan with the first and last 128 tokens at 16 bit come from early tokens being written at high precision (App. C.8: "the first 16K tokens are generated using a higher-precision KV cache"). Kitty shows the prefix alone is worth up to 27 MATH points. Whether early dynamic precision is worth more than a static early-block boost of the same peak is not measured anywhere. On a hybrid, recurrent writes also compete for those bytes, which none of these works include. Today people pick one side, either progressive (PM-KVQ) or a static sink/prefix (KIVI, Kitty).

Strongest baseline a plan must compare with: PM-KVQ, run with its block allocation and its 128-token 16-bit sink and recent window, at the same measured peak. The static arm should also keep the Kitty-style prefix.

Seen only in a listing: ARKV, Gossamer, Geodesia-KV, ElasticKV, IntactKV, KVTuner. Downshift: abstract only. Nothing failed to open. The web search found no paper making this equal-budget comparison.
```

Sources:
- [PM-KVQ v2](https://arxiv.org/html/2505.18610v2)
- [Kitty](https://arxiv.org/html/2511.18643)
- [Downshift](https://arxiv.org/abs/2612.18060)
- Search listing: [2502.15075](https://arxiv.org/html/2502.15075v3), [2412.12706](https://arxiv.org/abs/2412.12706), [2604.04722](https://arxiv.org/pdf/2604.04722), [2506.08018](https://arxiv.org/pdf/2506.08018v3)
