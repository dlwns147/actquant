# Codex: GO
```
VERDICT: GO — Whether pricing actual closed-loop write errors improves held-out recall and reasoning over GGA+PW at identical packed runtime memory remains unmeasured; size unknown.

STEPS
1. Calibrate on general text eliciting name recall.
2. Obtain downstream loss gradients at recurrent writebacks.
3. Replay each candidate precision through the deployed codec, including compensation, refitting and queue evolution.
4. Aggregate coordinatewise squared gradient–error products.
5. Optimize discrete head widths globally under the memory constraint and freeze the plan.

CLOSEST WORKS

Huang et al., GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
Eq. 8 and Appendix B.2 already implement steps 2, 4 and 5. Appendix B.3 uses WikiText-2, so general-text calibration is already published. Even queue-aware calibration exists at six bits, but “the historical states of non-pivot heads are stored in FP32”. Candidate historical errors therefore lack low-bit feedback. Table 2 confirms four-bit PW reuses standalone allocations.

STEPQuant, September 2026
https://arxiv.org/pdf/2609.38169
Appendix A.3 says “The lifetime weight Lu is applied to the candidate-format distortion after that distortion is averaged over state samples.” Shares temporal sensitivity and mixed precision. Step 4 uses lifetime weighting.

DAMP, August 2026
https://arxiv.org/pdf/2608.27513
Appendix A.2 says “we simulate INT8 quantization at the fitting anchors”. It prices measured error using subsequent decay and selects FP16 channels. Steps 3–5 differ.

Beyond the Calibration Window, December 2026
https://arxiv.org/pdf/2612.12939
Table 3 reports that longer calibration improves Fisher’s “FDA accuracy from 71.03 to 76.48”. Retrieval-sensitive calibration matters, but the intervention is channel pruning and window correction.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
Appendix A.3 specifies “a task-specific calibration set”. Section 3 prices KV perturbations using absolute first-order contributions. No recurrent codec replay.

ID AUDIT
The five papers above were opened in full text. Other IDs below are project-listing evidence only. No selected PDF failed to open.

arXiv:2610.39931 | part | Steps 2,4,5 already published; FP32 historical reference at step 3.
arXiv:2609.38169 | part | Lifetime-weighted candidate distortion.
arXiv:2608.27513 | part | Decay-weighted channel selection.
arXiv:2612.12939 | part | Retrieval-sensitive Fisher channel pruning.
arXiv:2610.18642 | part | Gradient-weighted KV precision allocation.
arXiv:2611.38968 | part | Feedback codec with uniform widths.
arXiv:2611.12127 | different | Stochastic rounding at fixed precision.
arXiv:2611.01864 | part | Cross-time rounding-error reinforcement.
arXiv:2610.15709 | part | Compensated writes and bypass.
arXiv:2610.15139 | part | Closed-loop scale feedback.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback mechanism.
arXiv:2609.30950 | part | Readout-Gramian allocation.
arXiv:2610.29545 | part | Periodic recurrent re-encoding.
arXiv:2609.38166 | part | Buffered recent writes.
arXiv:2609.39185 | different | Dither changes rounding.
arXiv:2609.04490 | part | Recurrent writeback damage.
arXiv:2610.39418 | different | Rotation changes quantization coordinates.
arXiv:2611.07552 | part | Per-head rank allocation.
arXiv:2610.36617 | part | Spectral state-rank allocation.
arXiv:2602.04852 | part | Gradient-based state pruning comparator.
arXiv:2608.30386 | part | Decay-based state compression.
arXiv:2612.02307 | part | Adaptive state residual representation.
arXiv:2611.36893 | part | State-change encoding.
arXiv:2612.21564 | part | Allocation within residual KV codecs.
arXiv:2611.35589 | part | Fisher-weighted measured-error knapsack.
arXiv:2609.25916 | part | Curvature-weighted integer allocation.
arXiv:2605.18475 | part | Global mixed-precision weight allocation.
arXiv:2609.33923 | part | Probe-based allocation sensitivity.
arXiv:2506.08018 | part | Gradient-based KV layer allocation.
arXiv:2502.04420 | part | KV precision sensitivity search.
OpenReview:Ha1JYBbjAn | part | Per-head precision and scale timing.
arXiv:2609.02029 | part | Per-head cache residency.
arXiv:2609.24298 | part | Joint KV bit-rank allocation.
arXiv:2605.08317 | part | KV rate-distortion allocation.
arXiv:2605.06675 | part | KV rate-distortion precision selection.
arXiv:2612.22714 | part | Query-calibrated key distortion.
arXiv:2605.03562 | part | Model-visible KV distortion and correction.
arXiv:2610.16020 | part | Inherited-error compensation.
arXiv:2610.18139 | part | Quantization error feedback.
arXiv:2611.11079 | part | Task-informed calibration.
arXiv:2608.21019 | part | Target-aware calibration selection.
arXiv:2611.32969 | different | Measures learned recall capacity.
arXiv:2404.15574 | part | Retrieval-based head identification.

NEED AND REQUIRED COMPARISON

GGA Table 1 gives Qwen3.5-4B seven-task averages of 69.83% with GGA@4+PW-S8, 63.67% with STEP@4+PW-S8 and 75.54% with FP32. The remaining 5.71 points establish headroom, not recoverable gain. Table 3 charges 5.784 bits/value for GGA@4+PW.

StateQuant already implements GGA+PW and reports largest-layer slot accounting in vLLM.
https://github.com/HallerPatrick/StateQuant

Compare against frozen GGA+PW and its queue-aware calibration adapted to the target budget. Cross snapshot versus closed-loop pricing with ordinary WikiText versus recall-eliciting text, holding gradients, codec, candidate widths and actual allocated bytes fixed. First measure paired held-out accuracy and whether predicted head exchanges improve outcomes. The novelty depends on that result.
```

# Claude: GO
```
VERDICT: GO
Remaining open point: nobody has measured how much of GGA+PW's loss comes from pricing heads with open-loop snapshot residuals instead of the deployed codec's own closed-loop error. The total gap at the 4-bit budget (@44) on Qwen3.5-4B is 4.4 pts (GGA@44+PW-S8 69.83 vs FP16-state 74.27 macro-avg, 7 tasks; 9B: 78.63 vs 79.58; arXiv:2610.39931 Table 1). How much of that gap is the residual source is unknown, so the first measurement is the closed-loop vs snapshot residual swap at fixed DP and budget.

Closest works (full text opened unless marked):
- arXiv:2610.39931 GGA+PW (2026-10). Shares the gradient price × candidate residual per head and a global budget solved by DP (§4.2.3: "Both stages are solved by global dynamic programming"). It differs at the error step. §4.2.2 defines ΔS = Q_b^STEP(S^FP) − S^FP; §4.2.1 takes gradients "On an unquantized calibration trajectory". App. A says "Finite-precision rounding, quantization feedback ... fall outside" its assumptions. It has no ablation of residual source or calibration set. Calibration is already general text (32×2048 WikiText-2, §5.1/App. B.3), not reasoning traces. Only the "recall names" part of the calibration change is new. Its evaluation has no retrieval task (AIME, HMMT, GPQA, HumanEval+, MATH500, IFBench, LCB).
- arXiv:2608.27513 DAMP (2026-08). Per-head top-16 channels by C_u = E[e(1+Σ Π a²)] (§5.1, Eq. 15). It uses no gradient, and its error is "simulate[d] INT8 quantization at the fitting anchors" of FP32 trajectories. Calibration is MATH/APPS/ARC generations (App. A.2). It differs at the price and the error step.
- arXiv:2611.38968 Joint KV/state (2026-11). Shares closed-loop error feedback in the write path. It does no per-head allocation: "uniform group quantization within each memory ... We leave a mixed-precision scheme to future work."
- arXiv:2609.38169 STEPQuant: abstract only ("allocates precision according to error magnitude and memory lifetime"). Full text not opened.
- arXiv:2612.12939 Corrected Fisher: abstract only. Window-length correction of Fisher for state pruning; trajectory type not stated.

Ids from files:
2610.39931 part (error step) | 2608.27513 part (price + error step) | 2609.38169 part (error step, abstract only) | 2611.38968 different (no per-head allocation) | 2612.12939 part (pruning, not codec error) | 2611.35589 part (Fisher×measured error knapsack, weights only) | 2208.11580 OBC part (measured losses + DP, no recurrence) | 2610.15139 / NeurIPS2026-173810 different (learned per-layer allocation) | 2610.29545 PACE different (codec, not allocation) | 2609.38166 LeapQuant different | 2610.15709 BDR+LRB different | github carrykernel different (error feedback, uniform) | 2611.01864 different | 2612.29580 different (fp32 head choice by speed, 16-bit) | 2611.07552 SPARE different (rank) | 2612.28739 FastRebase different (rank) | 2611.32969 different (recall capacity, no quantization)

Is the need real: yes. GGA authors and DAMP serve low-bit GDN state on Qwen3.5/Qwen3.6/Kimi-Linear. Today they price heads with residuals taken on FP trajectories (GGA, DAMP) or use uniform widths (Joint). Nobody prices the codec's actual closed-loop error, and nobody calibrates on recall-forcing text.

Strongest baseline to beat: GGA@44+PW-S8 with two-stage DP and FP16 pivots, at the same budget and the same PW codec. Also report a DAMP-style decay-risk arm. Include a retrieval/name-recall endpoint, since GGA reports none.
```

Sources:
- [GGA+PW, arXiv:2610.39931](https://arxiv.org/html/2610.39931): read up to character 100,000 of 121,439; the end of the page was not read
- [DAMP, arXiv:2608.27513](https://arxiv.org/html/2608.27513)
- [Joint KV/state, arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [STEPQuant, arXiv:2609.38169](https://arxiv.org/abs/2609.38169): abstract only
- [Corrected Fisher, arXiv:2612.12939](https://arxiv.org/abs/2612.12939): abstract only
- Seen only in search listings: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [InfoQ](https://arxiv.org/html/2508.04753v1), [GAMMA](https://arxiv.org/pdf/2605.18475), [LinQuant](https://arxiv.org/pdf/2610.39418), [DASC](https://arxiv.org/pdf/2608.30386)

