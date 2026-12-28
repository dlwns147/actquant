```
VERDICT: GO
What is still lost: no published work allocates recurrent-state and KV precision together under one shared cap with gradient scores corrected by measured divergence on the model's own sampled texts, so the gap between GGA's proxy ranking and the measured ranking on a hybrid is size unknown, and measuring it is the first experiment. Transferable sizes from non-hybrid models: AMQ 3.0-bit avg acc 65.59 vs greedy 62.57 (Table 12); KVSteer −12.10 % natural KL vs local ranking, +1.65 pp task (§5.3, Table 2).
Caution: proxy-then-measured correction is itself published (below). Only the joint state/KV unit is new, so this is not "theory-grounded" novelty on its own.

Closest works (full text opened unless marked):
- GGA+PW, arXiv:2610.39931 (2026-10). Eq. 8 squared writeback-adjoint cost, adjoint "on an unquantized calibration trajectory" (§4.2.1), solved by "global dynamic programming" (§4.2.3). Accounting "excludes weights, full-attention KV caches" (App. B.5). No measured-KL correction, no randomization. Shares step 1 (gradient score); differs at replay, revision and the joint cap. Last 21 % of HTML unread.
- MixQuant, arXiv:2607.23047 (2026-07). "Upstream bitwidths drawn independently and uniformly" (K=10, §4.1); greedy anchor plans at I=3 budget intervals feed back into quantizer parameters only, not into the scores (§4.2). Uses NMSE, weights only, KV is future work (§6). Shares random plans, several budgets and greedy; differs because scores are never revised from output divergence.
- AMQ, arXiv:2509.12019 (2025-09). Measured JSD trains an RBF predictor, which is retrained on evaluated candidates (§3.5). Sensitivity is a fixed prior (§3.2). Shares measured revision; weights only.
- KVSteer, arXiv:2612.40477 (2026-12). "measures the functional response of the complete swap relative to the current center" (§4.4); single-group gains change across backgrounds (§3.2). Shares whole-configuration KL revision; MoE KV only, no state, PDF unreadable, HTML 75 % read.
- HIGGS, arXiv:2411.17525 (2024-11). Fits α_l from measured PPL or KL under noise levels (§5, Alg. 3), then CP-SAT. Shares measured fitting of per-unit coefficients; weights, no interactions.

IDs from files:
2610.39931 part (no replay or revision, no KV) | 2611.38968 part (joint state/KV but uniform grid) | 2505.18610 part (Taylor score + IP, KV only) | 2607.23047 part (random plans, no revision) | 2509.12019 part (measured revision, weights) | 2610.25431 part (measured search, eviction) | 2410.14649 part (measured evolutionary search) | 2502.04420 part (screen + search, KV) | 2506.08018 different (static gradient) | 2610.18642 part (gradient surrogate "not predictive") | 2611.35589 different (Fisher knapsack) | 2609.25916 part (local search on end-to-end loss) | OpenReview:Ha1JYBbjAn part (sensitivity reversal) | 2609.30950 different (Gramian, state only) | 2608.27513 different (decay score) | 2609.24298 part (surrogate DP raised PPL) | 2612.21564 part (coupled codecs, exhaustive) | 2605.06675 part (gradient beats activation proxy) | 2608.06564 different (flip prediction).

Is the need real: yes. Hybrid serving with a fixed per-request cap must split bytes between state and KV. Today people use fixed FP8/BF16 state and pick KV by hand (2609.04098; llama.cpp issue 21385, listing only), or a uniform grid (2611.38968).

Strongest comparator: GGA+PW plus KVSteer-style measured swap search (or AMQ surrogate) over the same joint menu at equal cap. It is needed to show that the gradient prior adds anything beyond measured search.

Settings that published work sets otherwise:
- PM-KVQ widths 16>8>4>2 and first token exact (paper) vs 4>3>2 here (inherited from the user).
- GGA calibrates on an unquantized trajectory (§4.2.1), not on quantized replay.
- 2611.38968 uses error feedback, left out here.
- MixQuant draws upstream plans uniformly with K=10; your perturbation scale is not set by any paper.
- The remaining settings (AWQ W4, KIVI code, cap ledger, sampling) are not set otherwise in what I opened.
```

Sources: [GGA](https://arxiv.org/html/2610.39931v1), [MixQuant](https://arxiv.org/html/2607.23047), [AMQ](https://arxiv.org/html/2509.12019), [KVSteer](https://arxiv.org/html/2612.40477), [HIGGS](https://arxiv.org/html/2411.17525v1), [RateQuant](https://arxiv.org/html/2605.06675v2), [2609.04098](https://arxiv.org/pdf/2609.04098), [llama.cpp #21385](https://github.com/ggml-org/llama.cpp/issues/21385)
