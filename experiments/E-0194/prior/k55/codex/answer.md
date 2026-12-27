```text
VERDICT: GO — Whether choosing individual recurrent-state writes by predicted future token loss improves generation over calibrated allocation and directional rounding at equal memory remains unmeasured. Size unknown.

The proposed decision
1. During decoding, observe the updated recurrent state and alternative quantized representations.
2. Estimate each candidate’s downstream prediction damage, including propagation through subsequent recurrent updates.
3. Commit the lowest-damage candidate under the memory budget, replacing the separate guard and penalty.

Closest published work

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.2, Eq. 8 and Appendix B. “Gradients and candidate costs are used only for offline calibration”. This already combines actual candidate residuals with squared future-loss gradients. Deployment freezes head widths and pivots. The proposed novelty starts at step 3.

[STEPQuant](https://arxiv.org/pdf/2609.38169), September 2026, Appendix A, Eq. 15 and Appendix C.2. “Candidate distortions are frozen for discrete allocation.” It derives the finite-horizon readout Gramian and refits scales online using calibrated row importance. Its objective stops at recurrent readout distortion.

[Low-Bit Recurrent States](https://arxiv.org/pdf/2609.30950), September 2026, §3, Eq. 4. “We round, clip to [bmin, bmax], and adjust widths to meet the layer budget”. Online decay and range estimates already allocate bits by expected future readout damage. Candidate-specific token loss remains absent. Table 1 reduces four-bit per-token Kimi excess NLL from 0.047 to 0.034 nats versus range alone.

[Preserving Updates](https://arxiv.org/pdf/2610.15709), October 2026, §3.2, Eq. 9. “one grid step in the direction of d”. BDR makes the individual online rounding decision using reversal and magnitude thresholds. Future predictions do not determine the choice.

[Behavior-Preserving KV Cache Compression](https://arxiv.org/pdf/2610.06479), October 2026, §3–4. “use next-token KL as the compression-time behavioral target”. It scores candidate KV evictions from available queries and validates against subsequent KL. This is the closest decision analogy.

Need and decisive comparison

Hybrid-model serving already faces a substantial quality cost. GGA Tables 1 and 3 report Qwen3.5-4B seven-task averages of 75.54% FP32, 69.83% GGA@4+PW-S8 and 63.67% STEP@4+PW-S8 at 5.784 and 5.790 effective compressed bits respectively. The remaining 5.71 points are headroom, not measured benefit from online selection.

First measure candidate-ranking accuracy and oracle regret using identical-prefix future KL replay. Then compare free generation against GGA+PW, STEPQuant, BDR+LRB and stochastic rounding at matched packed memory and measured latency. A readout-only proxy would substantially overlap existing work.

ID audit — arXiv unless otherwise indicated
F = full text inspected. L = supplied listing only. All five selected PDFs opened.

2610.39931 | part | F | Future-loss candidate scoring offline.
2609.38169 | part | F | Calibrated transported-query weighting and online fitting.
2609.30950 | part | F | Online expected readout distortion allocation.
2610.15709 | part | F | Online directional rounding.
2610.06479 | part | F | Prediction-aware KV eviction.
2611.01864 | part | F | Stochastic rounding and decay-ranked precision.
2608.27513 | part | L | Persistence-weighted channel protection.
2609.39185 | part | L | Dither controls accumulated rounding error.
2610.15139 | part | L | Scale feedback and allocation.
NeurIPS2026-LCFM-173810 | part | L | Scale feedback and allocation.
NeurIPS2026:173810 | part | L | Same scale-feedback study.
2611.38968 | part | L | Persistent error feedback.
2609.04490 | part | L | Temporal writeback error feedback.
github:tomalmog/carrykernel | part | L | Residual-carrying state writes.
2612.29580 | part | L | Slow-head precision protection.
2611.12127 | part | L | Stochastic rounding restores generation.
2609.38166 | part | L | Delayed recurrent requantization.
2610.29545 | part | L | Periodic buffered rounding.
2612.01267 | part | L | Dual-axis state scaling.
2610.39418 | part | L | Function-preserving state rotations.
2611.07552 | part | L | Calibrated projection-rank allocation.
2612.28739 | part | L | Online low-rank state compression.
2610.36617 | part | L | Balanced state-subspace allocation.
2612.12939 | part | L | Memory-lifetime pruning.
2608.30386 | part | L | Decay-aware checkpoint compression.
2612.02307 | part | L | Adaptive residual representation.
2611.36893 | different | L | Checkpoint delta compression.
2611.14246 | different | L | Online SVD representation.
2609.33051 | different | L | Full-state writes and sketched reads.
2602.04852 | different | L | State reduction with recovery training.
2609.04098 | different | L | Weight and activation quantization.
doi:10.18653/v1/2025.findings-acl.551 | different | L | Mamba post-training quantization.
ACL:2025.findings-acl.551 | different | L | Same Q-Mamba study.
pmlr:v267/chiang25a | different | L | Calibrated Mamba quantization.
PMLR:267/chiang25a | different | L | Same Quamba2 study.
PMLR:chiang25a | different | L | Same Quamba2 study.
2501.13484 | different | L | Variance-aligned rotation.
2610.11245 | part | L | Query-conditioned read precision.
2610.14754 | part | L | Recurrent signals predict KV utility.
2610.14754v2 | part | L | Same GateSight intervention.
2612.01782 | part | L | Distilled future-use prediction.
2510.00636 | part | L | Expected future query attention.
ACL:2025.emnlp-main.1732 | part | L | Lookahead pseudo-query eviction.
2610.07643 | part | L | Continuation sampling for eviction.
2610.22130 | part | L | Residual-output perturbation scoring.
2601.07891 | part | L | Learned KV pruning surrogate.
2605.08317 | part | L | Rate-distortion KV allocation.
2605.06675 | part | L | Separable KV distortion allocation.
2612.22714 | part | L | Query-weighted KV distortion.
2608.04074 | part | L | Query-weighted key transformation.
2609.26425 | part | L | Query-weighted centroid choice.
2608.02691 | part | L | Output-aware rotation.
2610.18642 | part | L | Gradient-weighted KV allocation.
2506.08018 | part | L | Static gradient allocation.
2512.19206 | part | L | Query-aware mixed KV precision.
2611.28171 | part | L | Query-conditioned refinement.
2609.36526 | part | L | Counterfactual continuation utility.
2607.00686 | part | L | Adjoint-weighted numerical residuals.
2611.26322 | part | L | Signed downstream error estimation.
2603.06060 | different | L | Stochastic accumulation guarantees.
2605.07755 | different | L | Recurrent error-control theory.
```