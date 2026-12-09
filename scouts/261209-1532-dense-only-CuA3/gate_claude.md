I've read the charter, theses, experiments index and claims index, and checked the nearest published work. Here is the review of the one candidate in the batch.

## K1: joint weight-bit + progressive-KV allocation (PM-KVQ extended to weights) on long-CoT, Qwen3-8B

**Nearest published results**
- **PM-KVQ (arXiv:2505.18610, ICLR 2026).** It combines a progressive bit-width schedule, block-wise memory allocation by sensitivity, and positional-interpolation calibration. Weights stay fixed, and it reports "up to 8% better reasoning accuracy than SOTA at the same memory budget." The candidate's own source line admits this gain is not attributed to the allocation step. So the allocation step it wants to extend has not been shown to carry the gain.
- **"Not All Bits Are Equal" (arXiv:2510.10964, ICLR 2026).** It already answers the deployment question of how to split a reasoning model's memory between weight precision and KV / generation length. The split depends on scale, with a threshold near an effective size of 8-bit 4B. A Qwen3-8B at 4–5 GiB sits right at that threshold. What's left for K1 is only the per-layer coupling below the overall split.
- **MixKVQ (arXiv:2512.19206).** A query-aware mixed-precision KV method for long reasoning. It is a stronger KV-only rival than KIVI static, and K1 leaves it out.

**Nearest internal evidence**
- The static axes are close to separable: analysis/v5 puts the first-order Sobol share at about 0.99.
- Length transfer: E-0037 gives a transfer ratio of 0.998 (kill, G-0158).
- E-0036 (hold): the K-bits × pruning gain is 0.54 whether or not the mask is applied.

Every internal measurement of an axis coupling so far came out at about zero. Those records predict the rival (separability), and the candidate offers no mechanism that would break that prediction.

**Case against**
1. **The coupling mechanism is only asserted (`wording-only`).** "Layers whose weights are cut need their KV kept longer at high precision" is an example, not a derivation. With a fixed peak-memory cap, weights and the progressive schedule interact first through one number: how the cap is split between weights and KV. A separable arm that grid-searches that split captures it. The remaining per-layer interaction is the term the internal Sobol result puts at about 1%. A +3-point prediction on that residual has no basis.
2. **The progressive schedule doesn't change the binding state.** PM-KVQ lowers precision as the cache fills. At peak, the cache ends at a static allocation that fits the cap; the schedule only spends slack earlier in the generation. Equal peak memory is therefore settled by the end state, which static joint W+KV allocation (the knapsack) already optimizes. The "time axis" adds precision only on tokens written before the cap is reached.
3. **It breaks a charter rule.** The separable arm is "knapsack W + PM-KVQ KV", which is a hybrid / part swap built from the knapsack's allocation (CHARTER §3, out of scope). In addition, "joint search by the same search engine as knapsack" makes the method a knapsack with a different memory model: a `knob` on the comparator. The user's PM-KVQ request explicitly superseded D-014 for this axis. The knapsack-use rule is separate and was not waived.
4. **The test can't decide (settled by derivation, so no PARK).**
   - MATH500: 500 items, and paired discordance under thinking-mode sampling is plausibly ≥15%. That gives SE(diff) ≈ √(0.15/500) ≈ 0.017, so the 95% half-width is about ±0.034.
   - The kill rule (interval inside ±0.03) can't be reached at this sample size. The win rule needs a true effect of about 5 points.
   - GSM8K thinking traces mostly run about 1–3K tokens, so they never reach a 16–32K peak cap. On those items the schedule is idle and they only add weight-only noise.
   - AIME has 30–60 items, which adds almost no precision.
   - Cost: search plus 2 budgets × 3–4 arms of multi-thousand-token decoding on a custom progressive-quant path won't fit in about 35 GPU-h.
5. **Value of the answer.**
   - If it wins: "combining PM-KVQ with a per-layer weight allocator adds a few points." A main-venue reviewer would call that combining two published methods, i.e. incremental.
   - If it loses: the recommended action (allocate separately) is already the default, so the outcome would not change what anyone does (`cannot-fail` / `measurement-only`).

**The only form that could pass:** a mechanism with a prediction that differs from separability. For example: quantizing the key-producing weights W_k changes key-outlier statistics, so a block's KV sensitivity ranking (PM-KVQ's allocation signal) reorders under weight quantization. The prediction is a measurable rank reversal of block KV sensitivity between FP16 weights and quantized W_k. That can be checked on calibration data before any long-CoT verdict. If the rank correlation is about 1, separability is settled cheaply. Only if the ranking reorders would a joint allocator be justified, and it would then be tested against MixKVQ / PM-KVQ with an optimally split separable arm, not a knapsack hybrid.

The PI can override this, since the request came from the user.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "wording-only", parent: "", nearest: "PM-KVQ arXiv:2505.18610; Not All Bits Are Equal arXiv:2510.10964; MixKVQ arXiv:2512.19206; analysis/v5 (Sobol 0.99), E-0037 / G-0158 (transfer 0.998), E-0036", reason: "The coupling is an example, not a derived mechanism. Under a peak cap, W and progressive KV interact mainly through one W/KV split, which a separable arm captures and arXiv:2510.10964 already studies for reasoning models. The per-layer residual is what internal Sobol 0.99 / E-0037 0.998 put at ~0. The progressive schedule only spends pre-cap slack; the end state is static. The separable arm 'knapsack W + PM-KVQ' is a knapsack hybrid (CHARTER §3) and the joint arm is the knapsack with a new memory model (knob). Derivation: MATH500 paired half-width ~±0.034, so the kill zone is unreachable and the win needs ~5 pts. GSM8K never reaches the peak cap. Loss implies the default (separate allocation). Revision path: test whether W_k quantization reorders the block KV-sensitivity ranking first.", contribution: "Combining a per-layer weight allocator with PM-KVQ's progressive KV schedule adds a few points on long-CoT at equal peak memory (incremental composition of two published methods)."}
```

Sources:
- [PM-KVQ (arXiv:2505.18610)](https://arxiv.org/abs/2505.18610v1) · [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009118)
- [Not All Bits Are Equal (arXiv:2510.10964)](https://arxiv.org/abs/2510.10964v1)
- [MixKVQ (arXiv:2512.19206)](https://arxiv.org/pdf/2512.19206)
- [Quantization Hurts Reasoning? (arXiv:2504.04823)](https://arxiv.org/html/2504.04823v2)
