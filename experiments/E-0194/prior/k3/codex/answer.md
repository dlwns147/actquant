```text
VERDICT: GO — Whether signed stopping sensitivity improves equal-memory head allocation or predicts completion before running a low-bit plan remains open, size unknown. Measure both against GGA+PW first.

The proposed steps
1. Teacher-force independent reasoning traces on the deployment model.
2. Differentiate log cumulative </think> probability with respect to each head’s retention and write strength.
3. Measure how each candidate width changes those two quantities.
4. Combine signed effects to allocate bits and forecast free-generation completion.

Closest works — all five PDFs opened, including appendices

October 2026 — https://arxiv.org/pdf/2610.39931
GGA+PW §4.2.2, “Squared-Gradient-Weighted Candidate Cost.” Already combines writeback gradients and measured quantization residuals for global head allocation. Its cross-entropy objective squares away direction. Table 8 measures termination after generation, without forecasting it.

December 2026 — https://arxiv.org/pdf/2612.29580
Cannot Forget, Cannot Stop, Table 1, “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting these heads removes 88% of excess budget hits. Appendix D measures −1.87 nats at the FP32 stopping position on 9B. Selection uses stalled updates, without differentiating stopping probability.

November 2026 — https://arxiv.org/pdf/2611.40077
Forget Faster, Think Shorter, §4, “At κ = 2 (Table 1), thinking fell in all nine settings”. Establishes the causal direction of a shared decay intervention. Leaves head-specific quantization effects unresolved.

November 2026 — https://arxiv.org/pdf/2611.37751
RTAQ, Appendix H, Table 5, “𝒫 (ours) 70.2 90.1 9.4 37.0K”. Protecting termination-associated experts raises termination from 85.2% to 90.1% at equal weight bits. Uses routing frequency near closure.

August 2026 — https://arxiv.org/pdf/2608.27513
DAMP §4, “The score favors key channels with large local quantization errors and weak subsequent decay.” Estimates accumulated squared error and protects channels within heads.

Need and decisive comparison

Hybrid-model operators already have a strong solution. GGA+PW Tables 7–8 report Qwen3.5-4B at 5.784 bits/value, 4.61% hitting 100K versus FP32’s 4.54%, and 5.30% missing final answers versus 7.54%. Little demonstrated headroom there. Naive INT4 reaches 100% EOS yet misses 11.62% of finals.

Compare GGA+PW-S8, STEP+PW, decay ranking and direct forced-replay scoring at matched resident bytes. Test tighter budgets on unseen plans. Report completion forecast error, allocation regret and correct finals. Summed conditional probabilities on fixed text do not establish free-generation completion probability.

ID audit — full text above, remaining entries listing-only. No selected PDF failed.

2612.29580 | part | forced closure measurement and selective head protection
2610.39931 | part | gradient-weighted writeback allocation and observed termination
2611.40077 | part | shared decay intervention
2611.37751 | part | termination-aware expert allocation
2608.27513 | part | decay-weighted quantization risk
2611.12127 | part | rounding-induced length and stochastic recovery
2610.15709 | part | lost-write measurement and repair
2612.11997 | part | compression-induced nontermination
2606.25519 | part | reasoning inflation measurement
2607.11317 | different | online failure alarm
2608.06564 | part | calibrated decision-flip forecast
2611.38968 | part | state-width effects and feedback
2510.08525 | part | reasoning-specific KV head allocation
2611.01864 | part | coherent rounding-error accumulation
2610.15139 | part | scale-state feedback
NeurIPS2026:173810 | part | same scale-state mechanism
NeurIPS2026-LCFM-173810 | part | same scale-state mechanism
2609.25916 | part | directional distortion in allocation
2611.07552 | part | per-head state rank allocation
2609.03633 | part | closure versus usable answer
2607.05316 | part | remaining-length prediction
2605.22791 | part | separate erase and write controls
2605.22791v2 | part | separate erase and write controls
2610.19934 | part | termination recovery after pruning
2610.29545 | part | periodic state rounding
2609.30950 | part | propagated state-error scoring
2609.39185 | part | recurrent rounding intervention
sglang#51531 | part | deployment cutoff measurements
2612.12939 | part | memory-adjusted Fisher allocation
2608.30386 | part | decay-based compression
2506.08018 | part | gradient-based KV allocation
2606.00206 | part | reasoning-length intervention
2609.38169 | part | writeback error propagation and allocation
2609.04490 | part | lost writes in recurrent inference
github:tomalmog/carrykernel | part | residual write recovery
2612.12491 | different | answer branching during generation
2609.20511 | part | stopping probability mismatch
2605.05561 | different | decoding calibration
2612.12635 | different | forced termination
2611.35589 | part | Fisher times measured distortion
OpenReview:34VlQmtqkM | part | compositional performance forecast
NeurIPS2026-156960 | part | first-order decision forecast
2607.00908 | part | task-sensitive bit allocation
2504.07389 | part | task-gradient localization
2604.10044 | different | loop intervention on KV history
2609.04098 | different | quantized projections, state retained
2610.39418 | different | invariant state rotation
2609.04434 | different | functional memory ablation
2026.findings-emnlp.2061 | different | functional memory ablation
```