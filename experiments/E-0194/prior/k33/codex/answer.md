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