```text
VERDICT: GO — Whether selectively accelerating forgetting during thinking improves completed-answer accuracy over the best existing allocator at equal runtime bytes remains unmeasured, size unknown. Both constituent ideas are published.

Closest works

1. STEPQuant (September 2026)
https://arxiv.org/pdf/2609.38169
§3, Eqs. 7–8, Appendix p.18: “The lifetime weight Lu is applied to the candidate-format distortion after that distortion is averaged over state samples.”
Exactly the proposed allocation objective, including whole Qwen heads and a global bit constraint. No deliberate forgetting.

2. DAMP (August 2026)
https://arxiv.org/pdf/2608.27513
§5.1, Eq.15: “The score favors key channels with large local quantization errors and weak subsequent decay.”
Same accumulated-error principle using observed future decay products. Fixed high-precision channel count per head. Table 8 reports 83.82 versus 82.19 AIME26 for state-energy selection.

3. Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/pdf/2612.29580
Discussion: “When we let the slowest heads forget faster, the models stopped sooner.”
Table 16, Qwen3.5-9B FP32, slowest decile shortened: budget hits −10.7 points, accuracy +7.5 points, tokens ×0.87. This already separates forgetting from rounding and targets heads. Selection uses decay characteristics, without estimating individual completion benefits or switching off at thinking’s end.

4. Forget Faster, Think Shorter (November 2026)
https://arxiv.org/pdf/2611.40077
Figure 1: “Only recurrent A_log is shifted by a shared ln κ”.
§4.3 reports 11.7–18.6% shorter thinking on MATH-500. Global checkpoint edit, including answer generation.

5. Global Gradient-aware Allocation (October 2026)
https://arxiv.org/pdf/2610.39931
Table 1: “GGA@4+PW-S8 74.00 57.58 62.12 81.10 97.30 56.50 60.25 69.83”.
STEP+PW scores 63.67. Appendix Table 3 gives 5.784 versus 5.790 actual bits/value. Future-loss sensitivity already beats the proposed allocation principle by 6.16 points on 4B.

Need and decisive comparison

Hybrid-model operators face genuine memory and completion losses. Existing remedies include stochastic rounding, selective FP32, and GGA+PW. The actionable question is whether measured head-specific forgetting improves their accuracy–completion tradeoff. Low precision can suppress forgetting, so its presumed direction requires measurement.

Compare GGA+PW and STEP+PW crossed with unchanged decay, global doubling, slowest-decile acceleration, and calibrated thinking-only extra decay. Match packed bytes including queues and scales. Measure accuracy, budget hits, and answer quality after </think>. Test whether the proposed allocator actually earns its place.

File screening — five PDFs above opened. Remaining classifications are listing-only. No selected PDF failed to open.

arXiv:2609.38169 | same | Lifetime-weighted head allocation.
arXiv:2608.27513 | part | Persistent error, within-head selection.
arXiv:2612.29580 | part | Selective explicit forgetting and stopping.
arXiv:2611.40077 | part | Global explicit forgetting.
arXiv:2610.39931 | part | Future-loss-weighted head allocation.
arXiv:2609.30950 | part | Gramian-weighted precision allocation.
arXiv:2612.12939 | part | Memory-length-corrected pruning.
arXiv:2608.30386 | part | Decay-aware checkpoint compression.
arXiv:2611.12127 | part | Rounding-induced thinking inflation.
sglang#51531 | part | Serving-level completion loss.
github:Jeevash23/inside-deltanet-hybrids | part | Imposed memory half-life.
arXiv:2611.01864 | part | Temporally correlated rounding errors.
arXiv:2610.15139 | part | Persistent scale feedback.
NeurIPS2026:173810 | part | Layer allocation and feedback.
NeurIPS2026-LCFM-173810 | part | Same feedback study.
arXiv:2611.38968 | part | State precision and error feedback.
arXiv:2610.15709 | part | Preserves disappearing updates.
arXiv:2610.29545 | part | Controls writeback frequency.
arXiv:2609.39185 | part | Controls accumulated rounding noise.
arXiv:2609.04490 | part | Recurrent writeback and error feedback.
arXiv:2611.07552 | part | Budgeted head ranks.
arXiv:2612.28739 | part | Head rank selection.
arXiv:2610.36617 | part | Spectral recurrent rank allocation.
arXiv:2611.37751 | part | Termination-aware expert precision.
arXiv:2612.11997 | part | Compression-induced nontermination.
arXiv:2612.12635 | different | Forced thinking termination.
arXiv:2606.00206 | different | Reasoning-length recovery.
arXiv:2606.02011v2 | different | Loop rescue.
arXiv:2606.25519 | different | Weight-induced token inflation.
arXiv:2610.19934 | different | Pruning-induced stopping failure.
arXiv:2612.12491 | different | Probe-based early exit.
arXiv:2609.03633 | different | Forced boundary behavior.
arXiv:2604.10044 | different | Removes repetitive suffixes.
arXiv:2605.22791v2 | different | Learned erase/write gates.
arXiv:2609.04098 | different | Intrinsic impulse contraction.
arXiv:2610.39418 | different | Recurrence-preserving rotation.
arXiv:2609.33477 | different | Decay-based prefix replay.
arXiv:2608.18578 | different | Weight quantization and interference.
arXiv:2510.08525 | part | Rollout-selected KV heads.
arXiv:2605.08317 | part | KV rate-distortion allocation.
arXiv:2605.06675 | part | KV rate-distortion precision.
arXiv:2505.18610v2 | part | Progressive reasoning KV precision.
arXiv:2505.18610 | part | Same progressive KV approach.
OpenReview:Ha1JYBbjAn | part | Equal-byte head precision.
arXiv:2611.35589 | different | Fisher-weighted weight allocation.
arXiv:2605.18475 | different | Global weight-bit optimization.
```