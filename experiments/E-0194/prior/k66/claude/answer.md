```
VERDICT: GO — no published allocator uses a signed, outcome-based value for each head to choose bits for recurrent state and KV under a runtime cap; how much accuracy that adds over GGA+PW at equal peak is unmeasured. The first measurement: does the signed per-head estimate predict measured accuracy changes better than item noise (200 items × 2 seeds)?

Closest works (full text opened unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2.2 Eq. 8: cost is "squared candidate quantization residuals coordinatewise [weighted] with squared gradients", on 32×2048 WikiText-2, DP knapsack. Shares heads, state and DP. Differs at the value step: never negative, loss not outcome, fixed text not own samples, no KV.
- PM-KVQ, arXiv 2505.18610v2 (2026-07), §3.2 Eq. 5: s = ‖G_K⊙(K−Q_b(K))‖₁ + …, integer program over blocks, RedPajama calibration. Same steps for KV blocks; L1 norm so never negative; no state.
- RateQuant, arXiv 2605.06675 (2026-05), §3.2/Alg. 1: squared gradient per head, greedy marginal gain. Table 3: wrong distortion model takes KIVI 2.5 b PPL 49→87. Differs at sign and outcome.
- 2611.38968 (2026-11), §4.5: "measuring ℒ on a grid of (b_kv, b_s)", one width per memory; §2 leaves mixed precision "to future work". Differs at the head step.
- RLKV, arXiv 2510.08525 (2025-10; seen in listing only): picks heads from rollout correctness rewards, but full vs local attention, trained gates, no bits.
No paper found that uses Cov(correct, Δlog p) on self-generated text to rank compression units (3 searches, 1 extended).

Ids from files:
2610.39931 part (value step: never negative, loss-based) | 2505.18610v2/2505.18610 part (never negative, KV only) | 2611.38968 different (no per-head) | 2510.08525 part (outcome signal, eviction not bits) | OpenReview:34VlQmtqkM part (predicts accuracy from block margins, labelled items, MMLU) | NeurIPS2026:flips-not-random part (W→R ≈ R→W flips, so signed effects exist; no allocation) | NeurIPS2026-156960 part (first-order flip theory under-predicts 3.5–454×: a risk for this method) | 2611.35589, 2611.37751, 2506.08018, 2609.24298 different (Fisher/KL, never negative) | 2611.28318 part (NLL gain → accuracy loss: why outcome beats loss) | 2609.02029, 2612.29580 different | 2611.26322, 2607.00686 part (signed first-order goal errors, PDE only)

Need is real: PM-KVQ, GGA and RateQuant all minimise a non-negative proxy. 2611.28318 shows such a proxy can lower NLL while accuracy drops (ARC-C 156 vs 163/400). Today people use GGA's DP, or uniform widths.

Strongest comparison: GGA+PW cost with DP at equal bytes (arm G), plus a squared-gradient greedy (RateQuant) with KV in the same queue.

Settings:
- Error feedback (2611.38968): 6-bit state GSM8K .105→.560 with it. Left out of S, so S is weakened; inherited from the user.
- Calibration text: GGA WikiText-2 32×2048, PM-KVQ RedPajama 512×2048 with positional interpolation (×4). Ours uses the model's own texts in X only, so the comparison mixes signal and data.
- KV distortion model: RateQuant shows a mismatch can flip the allocation; KIVI+Hadamard cost per head should be fitted, not carried over.
- Exact sink token: KVSink 2508.04257 (on-file note) cuts key error by up to 81%; PM-KVQ keeps the first token exact; ours does not.
- PM-KVQ widths: paper 16>8>4>2 vs ours 4>3>2 (inherited from the user).
- Cap-hit metric: sglang#51531 (on-file note), bf16 state takes cut-offs 285→370 per 1,000, so natural end matters.
Sampling, clip/λ and kappa-2 forgetting: inherited and OPEN; no published value checked.
Not opened: 2610.39931 last 21K chars; RateQuant past 100K chars; OpenReview:34VlQmtqkM, flips-not-random and 156960 from on-file notes only.
```

Sources: [2610.39931](https://arxiv.org/html/2610.39931) · [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [RateQuant](https://arxiv.org/html/2605.06675v2) · [2611.38968](https://arxiv.org/html/2611.38968) · [RLKV](https://arxiv.org/html/2510.08525v2)
