```text
VERDICT: GO — Whether head-specific write amplification calibrated from measured attenuation improves generation over existing fixed-width rounding methods remains open; size unknown.

Breakdown
1. Measure how much of each head’s intended new write survives quantization, separating it from decay and erasure.
2. Select a compensating gain from that measurement.
3. Apply the gain during generation without changing head precision.

Closest works (full texts opened)

Li et al., October 2026
https://arxiv.org/pdf/2610.15709
§3.2: “removing the errors of overshoots helps less, and removing those of undershoots does not help.”
BDR already strengthens reversed updates by one grid step at unchanged precision. Appendix Table 7 reports GDN 8K perplexity 79.76→63.15 versus FP32 24.19. It corrects individual reversals, without estimating head-specific gains. The undershoot result directly challenges the proposal.

Qin and Shao, December 2026
https://arxiv.org/pdf/2612.29580
§4.3: “On Gated DeltaNet, lost decay drives the damage.”
Appendix D, Table 12 measures slow-head write losses. Stochastically rounding remainder writes recovers 4.0 accuracy points on Nemotron Nano and 3.2 on Lightning. They distinguish writes from decay and restore writes probabilistically. They do not calibrate amplification at integer low precision.

Khilar, September 2026
https://arxiv.org/pdf/2609.39185
§6.1: “The reductions range from 11% to 49%, with a median of 31%”
Weyl dither improves KL over stochastic rounding by distributing rounding decisions across time, without increasing write magnitude.

Nazari et al., November 2026
https://arxiv.org/pdf/2611.01864
Appendix Table 20: “Stochastic rounding outperforms round-to-nearest for all three models.”
Qwen-3.5 INT8 AIME improves 54.0→79.5%, versus FP32 82.3%. No attenuation-conditioned gain.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
Appendix Table 7: “GGA@4+PW-S8 5.784 69.83 29.07”
They protect recent writes through FP8 buffering and allocate historical precision. This costs extra memory.

ID audit (* listing/project notes only; all five requested PDFs opened)
2610.15709 | part | Measures effective updates and amplifies reversals elementwise.
2612.29580 | part | Measures write loss and restores writes stochastically.
2609.39185 | part | Preserves small writes through deterministic dither.
2611.01864 | part | Unbiased rounding preserves expected updates.
2610.39931 | part | Separately buffers recent writes.
2611.12127* | part | Same-width stochastic rounding.
2610.15139* | part | Diagnoses scale feedback and coherent update loss.
2611.38968* | part | Carries quantization residuals.
2609.04490* | part | Measures lost writes and restores residuals in GRU/LSTM.
github:tomalmog/carrykernel* | part | Stores residuals alongside state.
2610.29545* | part | Delays rounding through buffering.
2609.38169* | part | Measures propagated state errors.
2609.30950* | part | Weights errors by future readout.
2608.27513* | different | Changes precision according to decay.
2610.39418* | different | Rotates the state representation.
2609.33051* | different | Retains full writes and approximates reads.
2611.07552* | different | Allocates projection ranks.
2612.28739* | different | Compresses state through online low-rank rebasing.
2611.36893* | different | Compresses checkpoint changes.
2605.22791* | part | Learns independent write and erase gates.
2605.22791v2* | part | Same gate separation.
2611.40077* | part | Intervenes on decay during generation.
2611.34985* | different | Corrects key interference.
2611.32063* | different | Learns an additional integral state.
2611.34051* | different | Controls architectural instability.
1901.06588* | part | Quantifies accumulator swamping.
2603.06060* | part | Analyzes unbiased accumulation.
2610.18139* | different | Shapes weight errors.
2610.16020* | part | Calibrates inherited-error compensation outside recurrence.
sglang#51531* | part | Documents generation damage from reduced state precision.
NeurIPS2026:173810* | part | Scale feedback.
NeurIPS2026-LCFM-173810* | part | Scale feedback.

Need and decisive comparison

Hybrid-model serving teams face real accuracy and generation-length losses. Existing stochastic rounding already recovers much of the damage.

First measure signed write retention per head on matched trajectories, then compare calibrated gain against BDR, stochastic rounding, Weyl dither and decay-only correction at identical widths. Include GGA+PW at matched total bytes. Require improved generated-answer accuracy and budget exhaustion. If correcting undershoots adds nothing, stop. Fixed-width amplification alone does not allocate memory.
```