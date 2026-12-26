# Codex: GO
```text
VERDICT: GO
Whether signed, recall-conditioned prices improve held-out recall at equal total recurrent-state and KV bytes over existing gradient-based allocation remains open. Size unknown. Measure that difference first.

WHAT IS PROPOSED
1. Calibrate on prompt recall and reuse of previously generated content.
2. Select recalled tokens predicted confidently by the full-precision model.
3. Backpropagate their log-probabilities through subsequent computation to each state write and KV block.
4. Price candidate widths by the signed gradient–quantization-residual inner product.
5. Solve a joint, discrete memory-constrained allocation offline.

CLOSEST PUBLISHED WORK

Huang et al., GGA, October 2026
https://arxiv.org/html/2610.39931v1
§4.2.2, Eq. 8: “GGA defines the nonnegative cost”
The equation squares coordinatewise products of writeback adjoints and quantization residuals. Appendix B.3 uses all 2,047 next-token cross-entropies per sequence. Global dynamic programming already solves head-width allocation. Steps 2 and 4 differ.

Lee et al., Beyond the Calibration Window, December 2026
https://arxiv.org/html/2612.12939v1
§5, Table 5: “GGA constructs its cost by weighting squared quantization residuals with squared adjoints and summing over positions.”
At fixed four-bit storage, extending calibration from 2K to 32K raises retrieval accuracy from 35.22 to 37.64 while zero-shot accuracy stays 60.06. Corrected short-window GGA reaches 36.63. This directly establishes the need, but leaves recall-conditioned selection untested.

Zhou et al., MultiAlloc, October 2026
https://arxiv.org/html/2610.18642v1
§4.2: “In practice, we estimate the layer-wise degradation using the magnitude of the first-order contribution over calibration samples”
Eq. 7 already gives the signed Taylor expression. Eq. 8 discards signs. Appendix A.3 uses task-specific calibration. KV only.

Shin, Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/html/2611.38968v1
§2: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Eq. 14 already formulates the joint budget. Figure 5 shows near-ceiling single-needle retrieval at KV4/state4. Harder recall tests are essential.

Hwang et al., Behavior-Preserving KV Cache Compression, October 2026
https://arxiv.org/pdf/2610.06479
§3: “use next-token KL as the compression-time behavioral target”
Estimates output perturbations for eviction. Different target and intervention.

FILE IDS
The five works above were opened in full text. Remaining IDs below were assessed from local listings only.

arXiv:2610.39931 | part | Squared writeback prices and discrete allocation.
arXiv:2612.12939 | part | Retrieval-sensitive calibration horizon and corrected GGA.
arXiv:2610.18642 | part | Absolute first-order KV prices.
arXiv:2611.38968 | part | Joint budget with uniform widths.
arXiv:2610.06479 | part | Output KL eviction.
arXiv:2608.27513 | part | Decay-weighted state error.
arXiv:2609.38169 | part | Propagated state distortion and head widths.
arXiv:2609.30950 | part | Readout Gramian distortion.
arXiv:2611.07552 | part | Covariance-based head ranks.
arXiv:2610.36617 | part | Spectral state-rank allocation.
arXiv:2608.30386 | part | Decay-based checkpoint compression.
arXiv:2612.02307 | different | Shared value basis and residual.
arXiv:2611.01864 | part | Correlated recurrent rounding errors.
arXiv:2609.02029 | part | Per-head KV residency.
arXiv:2610.25431 | part | Task-scored cache allocation search.
arXiv:2509.08315 | part | Evolutionary cache allocation.
arXiv:2502.04420 | part | Layerwise KV precision search.
arXiv:2506.08018 | part | Weight-gradient KV sensitivity.
arXiv:2505.18610 | part | Progressive KV block precision.
arXiv:2505.18610v2 | part | Positional calibration and block allocation.
arXiv:2605.08317 | part | Rate-distortion eviction and precision.
arXiv:2605.06675 | part | Separable rate-distortion allocation.
arXiv:2606.24033 | part | RoPE-aware distortion prices.
arXiv:2609.24298 | part | KL-based bit/rank allocation.
arXiv:2612.22714 | part | Query-weighted key distortion.
arXiv:2608.28911 | part | Semantic token precision.
arXiv:2608.23599 | part | Attention-weighted page demotion.
arXiv:2612.21564 | part | Cross-loop KV allocation by KL.
arXiv:2611.10096 | part | Coordinated multi-agent cache precision.
arXiv:2610.11245 | part | Query-adaptive KV precision.
arXiv:2608.04074 | part | Query covariance determines key distortion.
arXiv:2512.19206 | part | Query-aware mixed KV precision.
arXiv:2610.19605 | part | Pair-norm key precision.
arXiv:2510.01290 | part | Thought-dependent cache precision.
arXiv:2610.22130 | part | Residual perturbation eviction.
arXiv:2606.26875 | part | Future utility approximated by entropy.
arXiv:2601.17668 | part | Reconstruction-guided eviction.
arXiv:2609.27470 | part | Recurrent-state changes guide KV eviction.
OpenReview:b47jrUdTcU | part | State-aware KV retention.
OpenReview:Ha1JYBbjAn | part | Per-head KV sensitivity and interactions.
rStation:kv_cache_pareto_frontier/1 | part | Question-guided page upgrades.
arXiv:2404.15574 | part | Identifies copying heads by source attention.
arXiv:2609.32942 | part | Causal hybrid retrieval pathways.
arXiv:2612.13325 | part | Exact-recall contribution to context benefit.
arXiv:2608.21019 | part | Target-aware calibration selection.
arXiv:2504.07389 | part | Task-conditioned weight gradients.
arXiv:2607.00908 | part | Task-specific quantization calibration.
arXiv:2611.35589 | part | Fisher-weighted knapsack allocation.
arXiv:2609.25916 | part | Hessian-based discrete allocation.
arXiv:2605.18475 | part | Global weight-bit assignment.
arXiv:2609.24322 | part | Retrieval-margin-directed extra precision.
OpenReview:34VlQmtqkM | part | Composed signed margin effects.
arXiv:2606.19558 | part | Divergence fails to identify damage direction.
byteshape-2026-07 | part | Directional fidelity diagnosis.
arXiv:2606.09899 | part | Signed attribution and curvature correction.
arXiv:2610.27393 | part | Corrects signed attribution errors.
arXiv:2611.26322 | part | Signed goal-oriented residual estimator.
arXiv:2607.00686 | part | Adjoint-weighted space-time refinement.
arXiv:2612.08344 | different | Adjoint computation for chaotic systems.
arXiv:2607.11317 | different | Runtime failure monitoring.

KVgrad surfaced in web listings only. OpenReview blocked both PDF routes with browser verification. Hwang’s HTML failed, but its PDF opened.

DECISIVE COMPARISON
Hybrid-model serving researchers already have joint grid search, GGA with pure-write windows, and task-calibrated MultiAlloc. Combine those baselines under identical actual bytes, including residuals, scales and windows. Compare signed versus absolute versus squared prices with identical calibration texts, then isolate confidence and recall masking. Measure unseen prompt recall, generated-content reuse and free-running task accuracy. High confidence can suppress log-probability gradients, making this ablation particularly important.
```

# Claude: GO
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

