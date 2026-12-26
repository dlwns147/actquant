```
VERDICT: GO. Nobody has measured how much copy/recall accuracy a whole-text-calibrated allocation (GGA, squared adjoint, state only) loses at equal packed bytes when state and KV share one budget. Size unknown, so the first measurement is recall accuracy for GGA vs. recall-token pricing at matched bytes.

Steps: (1) choose tokens the FP model is sure of and that copy from the prompt or its own earlier text; (2) run backward through the recurrence from the segment end; (3) price each head×width / KV block by the signed g·δ; (4) split a fixed memory with an integer program.

Closest works (full text opened unless marked):
- GGA, arxiv.org/abs/2610.39931 (2026-10), §4.2.2 and §5.1. It "weight[s] squared candidate quantization residuals coordinatewise with squared gradients". The adjoint runs back through the reference state, the loss is "the sum of the 2047 next-token cross-entropies" on 32 WikiText-2 segments, and "Both stages are solved by global dynamic programming". KV caches are excluded (App. B.5) and no recall task is evaluated. Shares steps 2 and 4. Differs at step 1 (all tokens), step 3 (squared, not signed) and in being state-only.
- LongPPL, arxiv.org/abs/2410.23771 (2024-10). "Perplexity computed only on the answer tokens… strongly correlates with LongEval accuracy, whereas perplexity on non-answer tokens shows little to no correlation." Same token choice as step 1, but used as a metric and for fine-tuning, never for pricing compression.
- HeadKV, arxiv.org/abs/2410.19258 (ICLR 2025), §3.1 Eq. 2. It scores heads by whether attention lands on the answer tokens while copying. Shares step 1's intent, but it is attention-based, KV eviction only, and allocates proportionally rather than by integer program.
- RTAQ, arxiv 2611.37751 (seen only in a search excerpt). It drops the first-order term because its "signed mean was about zero even though the summed absolute magnitude was 2.4× the second-order term". This is direct evidence against step 3.
- NVIDIA Saturation-aware AutoQuantize (2026-09 blog page). Signed path-averaged g·δ attribution with an LP over one-hot choices. Weights only, all-token KL.

Theory warning for step 3: on tokens with p≈1, ∂log p/∂logits = onehot − p ≈ 0. The signed first-order price is therefore near zero by construction, and second-order terms or integrated paths dominate. NeurIPS2026-156960 (on file) also finds first-order theory under-predicts flips by 3.5–454×.

Ids from the files:
2610.39931 GGA | part | steps 1, 3, KV
2611.37751 RTAQ | part | step 3 (signed term rejected), weights only
2607.00908 TASA | part | step 1 (task-aware ILP, weights)
2511.06516 TAQ | part | step 1, weights
2506.08018 KVmix | part | gradient KV only, step 1
2610.18642 MultiAlloc | part | gradient-weighted KV knapsack, step 1
2605.06675 RateQuant (web) | part | squared-gradient KV heads, no state
2611.35589 Fisher alloc | part | step 3, weights
2505.18610 PM-KVQ | part | KV only
2611.38968 joint KV+state | part | uniform widths, step 4
2612.29580 | part | heads chosen by decay, not gradient
2612.12939 | part | Fisher state pruning for retrieval (abstract only)
2404.15574 retrieval heads | part | step 1, no precision
NeurIPS2026-156960 | part | evidence against step 3
Ha1JYBbjAn | part | per-head KV precision, teacher-forced loss
2609.02029 HeadWiseKV | different | eviction windows
2610.15139 | different | scale feedback
2606.09899 attribution patching | part | first-order error on finite interventions

Is the need real: yes. Hybrid serving (Qwen3.5 GDN+KV) needs exact recall from the prompt. Today people use GGA/STEP for state and KIVI/PM-KVQ for KV, calibrated separately on WikiText. TASA (τ≈0 between perplexity and reasoning rankings) and LongPPL show that whole-text calibration can mis-rank components. Nobody has measured this for recall.

Baseline a plan must beat: GGA+PW (squared adjoint, DP, 69.83 macro on 4B) extended to KV blocks. Also run the same token-restricted loss with squared/second-order pricing, which separates the token-choice effect from the signed-price effect.

Would not open: GGA PDF (HTML worked), RTAQ, QBitDelta (preprint, seen only in a search excerpt).
```

Sources: [GGA](https://arxiv.org/html/2610.39931) · [LongPPL](https://arxiv.org/html/2410.23771v5) · [HeadKV](https://arxiv.org/html/2410.19258v4) · [RateQuant](https://www.alphaxiv.org/abs/2605.06675.md) · [RTAQ](https://arxiv.org/pdf/2611.37751) · [Saturation-aware AutoQuantize](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-3361/announcements/20260928-saturation-aware-autoquantize.html) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
