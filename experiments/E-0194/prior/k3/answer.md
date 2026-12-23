# Codex: GO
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

# Claude: GO
```
VERDICT: GO — no work ranks recurrent-state heads by the gradient of log p(</think>) or forecasts the low-bit finish rate from it. The low-bit loss is large: 4-bit state reaches .345 GSM8K accuracy with .375 repetition (arXiv:2611.38968, on file). How much a termination-targeted ranking recovers over decay-based or NLL-gradient ranking is size unknown. That is the first measurement.

Steps: (1) on forced reasoning text, observe d log p(</think>) / d per-write retention α and write strength β for each head; (2) decide which heads may take forgetting widths; (3) forecast the finish rate as measured per-head write law × gradient.

Closest works (full text opened unless marked):
- arXiv:2612.29580 (2026-12), "Cannot Forget, Cannot Stop". Shares the mechanism and step 1's observable. Sec 3.2: "We approximate l for each head as the fraction of updates left unchanged by bf16". The slowest 10% of heads in fp32 removes 88% of the excess budget hits. Sec 4.3: "Using decay alone, Proposition 3.1 predicts each head's measured update loss with a rank correlation of at least 0.96". App. D gives Δlog p(</think>) = −1.59 nats for the 4B under bf16. Differs at steps 1–3: no gradient, only fp32/bf16/fp16, budget hits are measured but not forecast per head.
- arXiv:2610.39931 (2026-10), GGA+PW. Sec 4.2.1 / Eq. 8 weight residuals by the writeback adjoint of "Σ −log p(x_{t+1}|x≤t)" on 32 WikiText-2 sequences. Per-head widths of {2,4,6,8}. Sec 6: "The mechanisms behind excessively long outputs … require further study." Differs at step 1 (NLL on WikiText, not </think>) and step 3 (no forecast).
- arXiv:2611.37751 (2026-11), RTAQ. Sec 3.2: "an expert is termination-aware if it is activated on at least a fraction τ of the closing positions". Its gradient is of the average next-token loss. Shares the termination targeting (step 2). Differs: MoE weights, routing counts instead of gradients, no state.
- arXiv:2609.30950 (2026-09). For GDN, "only decay determines widths". The objective is readout MSE. No reasoning or termination. Differs at steps 1 and 3.
- arXiv:2611.40077 (2026-11), abstract page only. Scaling decay globally by κ=2 cuts thinking 11.7–38.7%. Shows a causal decay→length link but no per-head gradient.

Ids:
2612.29580 part (steps 1–2, no gradient or forecast) | 2610.39931 part (step 2, NLL objective) | 2611.37751 part (step 2, MoE) | 2609.30950 part (step 2, decay/MSE) | 2611.40077 part (step 1, global κ) | 2611.12127 different (fixed bf16, no allocation) | 2610.15709 different (codec, write-only) | 2611.38968 different (uniform widths) | 2612.07603 different (rest/run precision) | 2610.15139 different (scale feedback) | 2609.04098 different | 2611.01864 different | 2610.29545 different | 2612.28739 different (rank) | 2611.07552 different (rank) | 2611.35589 different (weights, Fisher) | 2506.08018 different (KV) | 2610.18642 different (KV) | 2612.11997 different (weights) | 2606.25519 different | 2610.19934 different (pruning; abstract only) | 2606.02011 different | 2612.12635 different (forced stop) | 2609.03633 different (listing only) | 2607.05316 different (length probe)

Is the need real? Yes. Anyone serving Qwen3.5-style hybrids with a compressed state hits it. Today they use fp32 or bf16+stochastic rounding (2612.29580), keep the active state in fp32 (2612.07603), or use GGA+PW at 4–6 bits, which still leaves generations long. Nobody forecasts the finish rate before running.

Risk to check first: decay alone ranks update loss at ρ≥0.96. The </think>-gradient ranking may just reproduce the slowest-head ordering, so measure the rank overlap before any generation runs.

Strongest comparators, at equal packed bytes:
(a) GGA+PW (2610.39931), same codec and budget;
(b) 2612.29580's update-loss-share ranking applied to low-bit widths;
(c) the decay-only Gramian widths (2609.30950).
```

Not opened in full: 2611.40077 (abstract only), 2609.03633 and 2610.19934 (listing/abstract). For 2612.29580, 2610.39931 and 2611.37751, the full HTML opened, but the tool read only the first 100,000 characters of the second and third; I read the rest of 2612.29580 with a second call.

Sources: [2612.29580](https://arxiv.org/html/2612.29580), [2610.39931](https://arxiv.org/html/2610.39931), [2611.37751](https://arxiv.org/html/2611.37751), [2609.30950](https://arxiv.org/html/2609.30950), [2611.40077](https://arxiv.org/abs/2611.40077), [2606.00206](https://arxiv.org/html/2606.00206v1), [2609.04098](https://arxiv.org/pdf/2609.04098)

