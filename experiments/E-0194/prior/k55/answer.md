# Codex: GO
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

# Claude: GO
I've read the three files and opened the full text of five papers. Here is the verdict.

```
VERDICT: GO — nobody has measured how much a per-write choice scored by estimated future-prediction damage gains over the fixed heuristic rounding guard of BDR (Li et al.) or over the project's own guard + penalty at equal bytes. Size unknown, so that comparison is the first measurement.

Closest works (full text opened unless marked)
- arXiv:2610.15709 BDR+LRB (Oct 2026, HTML v1; the PDF would not open). Eq. 9 moves an element one grid step toward the write's sign "only when |d|>ϵB Δt" and when nearest rounding reverses the update. Queries do not affect rounding: "The output at each step is read from the updated state before it is quantized." Shared: the same per-write candidate (nearest vs one step toward the write). Differs: the decision uses the write's sign and size, not estimated damage. The authors call the guard a heuristic tuned per model (ε_B 0.25–0.30). GDN 1.3B PPL 26.85 vs FP32 24.19 at 5.25 bits.
- arXiv:2610.39931 GGA+PW (Oct 2026, HTML). Eq. 8 weights candidate residuals by a squared writeback adjoint (Eq. 6), but "Gradients and candidate costs are used only for offline calibration" (§4.2.3). Shared: the damage estimate. Differs: it sets a bit width per head offline; it does not choose each write online. 4B: 69.83 vs STEP+PW 63.67.
- arXiv:2609.30950 (Sep 2026, HTML). Gramian weights c_i = Γ̂_i R̃_i², updated online at every write-back, but used only to allocate bits. Caveat: under correlated rounding the model "overestimates gains by 1.7–2.6 times". At C=64 it is best in only 4 of 15 model–budget pairs.
- arXiv:2609.38169 STEPQuant (Sep 2026, HTML; App. B not read). Lifetime-weighted widths are set offline, then each entry goes "to the nearest representable level".
- arXiv:2611.38968 (Nov 2026, HTML; web only, not on file). Plain nearest rounding plus optional error feedback, which costs a full-precision residual buffer. 8-bit state on GSM8K: 0.345 without error feedback, about lossless with it.

Ids
- 2610.15709 part: same candidate, guard rule differs (decision step)
- 2610.39931 part: same damage estimate, offline width only (when step)
- 2609.30950 part: online read weights, used for allocation only
- 2609.38169 part: offline, nearest rounding
- 2609.39185 different: fixed Weyl threshold, no damage input
- 2611.01864 different: diagnoses correlated errors, no choice rule
- 2610.15139 different: scale feedback
- 2610.29545 different: changes rounding schedule
- 2608.27513 different: decay-based widths
- 2612.29580 / 2611.12127 different: bf16 precision and SR
- 2609.26425 part: query-weighted, but channel-level KV centroids (abstract only)
- 2610.18139 part: error-feedback weights (snippet only)
- github carrykernel different: error-feedback residual (listing only)

Is the need real?
Yes. Qwen3.5 GDN hybrids lose most of their long-generation accuracy at 4-bit uniform state. Today people use offline widths (GGA, STEPQuant), heuristic per-write rules (BDR), or extra residual bytes (error feedback). None of them scores a write by its effect on later predictions while generating.
Nearest general practice: per-coefficient level choice by distortion + λ·rate in video coding (RDOQ), and AdaRound for weights. I know these from memory and did not open them here. Their core idea is the same, but they work offline or on single-shot reads, not on a recurrent write that is read again later.

Risk
At write time the future queries are not known, so the estimate has to be a calibrated or decay proxy. 2609.30950 shows that such proxies overestimate gains 1.7–2.6× when rounding errors are correlated.

Strongest comparator
BDR+LRB's sign guard, and the project's guard + penalty, both on top of GGA+PW at matched resident bytes. Add error feedback at equal total bytes.
```

