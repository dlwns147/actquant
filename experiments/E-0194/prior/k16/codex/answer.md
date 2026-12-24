```text
VERDICT: GO — Whether allocating recurrent-state bits by the causal effect of individual rounding residuals on stopping improves generated-answer accuracy over gradient-based allocation at equal memory remains open; size unknown.

PROPOSED METHOD
1. Replay identical reasoning prefixes under quantized recurrence.
2. Remove one head’s actual rounding residual while preserving the other errors.
3. Measure the resulting change in the probability of </think>.
4. Use that intervention-derived cost to allocate head widths under a fixed byte budget.

CLOSEST WORKS — full texts opened

Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/pdf/2612.29580
Table 11: “Change in log p(</think>) at the fp32 stop (nats)”
BF16 reduces this by 1.59/1.87 nats on Qwen3.5-4B/9B. Identical-prefix replay and selective head protection already exist. Selection uses decay timescale, without individual residual-derived stopping costs.

GGA (Oct 2026)
https://arxiv.org/pdf/2610.39931
§4.2.1: “GGA uses gradients of the language-model loss to construct candidate quantization risks and allocates bit widths across the entire model.”
Same allocation problem. Equation 8 weights squared residuals by squared writeback gradients.

RTAQ (Nov 2026)
https://arxiv.org/pdf/2611.37751
Appendix, Table 5 discussion: “Only 𝒫 improves termination over the unprotected model (85.2% → 90.1%) and reduces loops (14.0% → 9.4%).”
Termination-aware mixed precision already works for MoE weights. Experts are identified through closing-position routing.

STEPQuant (Sep 2026)
https://arxiv.org/pdf/2609.38169
Appendix, p.19: “We inject one quantization error at step 256”
Single-error propagation and budgeted allocation exist. The allocation criterion uses error magnitude and lifetime.

DAMP (Aug 2026)
https://arxiv.org/pdf/2608.27513
§5, Eq.15: “The score favors key channels with large local quantization errors and weak subsequent decay.”
Uses residuals and propagation, with equal protected-channel counts per head.

LOCAL IDS — remaining entries assessed from supplied listings only

arXiv:2612.29580 | part | Fixed-prefix stopping measurement; decay-selected heads.
arXiv:2610.39931 | part | Head allocation using loss gradients.
arXiv:2611.37751 | part | Termination-aware expert protection.
arXiv:2609.38169 | part | Single-error propagation and lifetime allocation.
arXiv:2608.27513 | part | Decay-weighted channel allocation.
arXiv:2611.12127 | part | State rounding changes reasoning length.
arXiv:2611.38968 | part | Residual feedback with uniform precision.
arXiv:2610.15709 | part | Corrects lost writes using update direction.
arXiv:2612.23920 | part | Fixed-text state intervention measures answer margins.
arXiv:2611.07552 | part | Per-head recurrent rank allocation.
arXiv:2610.15139 | part | Layerwise quantization intervention measures NLL.
OpenReview:Ha1JYBbjAn | part | Per-head KV precision and interaction effects.
arXiv:2611.01864 | part | Correlated recurrent rounding errors.
arXiv:2610.29545 | different | Changes rounding schedule.
arXiv:2609.38166 | different | Buffers recent writes.
arXiv:2609.30950 | part | Readout-weighted recurrent distortion.
arXiv:2611.40077 | part | Decay intervention changes reasoning length.
arXiv:2609.39185 | different | Dithering evaluated through KL.
arXiv:2609.04490 | part | Isolates recurrent writeback precision.
arXiv:2612.11997 | part | Compression-induced termination failure.
arXiv:2610.19934 | part | Recovers termination after pruning.
arXiv:2606.00206 | part | Token-level intervention reduces overthinking.
arXiv:2606.25519 | part | Quantization-induced token inflation.
arXiv:2606.02011v2 | part | Low-bit reasoning loop recovery.
arXiv:2609.03633 | different | Injects an exit token.
arXiv:2609.20511 | part | Termination distribution and length mismatch.
arXiv:2612.12491 | different | External early-exit probes.
arXiv:2612.28739 | part | Head-specific spectral rank selection.
arXiv:2610.36617 | part | Spectral recurrent rank allocation.
arXiv:2612.12939 | part | Memory-adjusted Fisher pruning.
arXiv:2609.01587 | part | Component restoration measures quantization damage.
arXiv:2610.41480 | part | Cache patching transfers behavior.
arXiv:2606.27510 | part | Single-component patching interactions.
arXiv:2608.03842 | part | Perturbation and restoration rankings diverge.
arXiv:2610.27393 | part | Exact interventions calibrate attribution estimates.
arXiv:2606.09899 | part | Higher-order attribution correction.
arXiv:2510.08525 | part | Reasoning-driven head memory allocation.
arXiv:2609.02029 | part | Budgeted head-specific history allocation.
arXiv:2609.24298 | part | KV distortion-based bit/rank allocation.
arXiv:2610.18642 | part | Gradient-cost KV allocation.
arXiv:2506.08018 | part | Gradient-based KV precision selection.
arXiv:2611.35589 | part | Fisher-weighted measured quantization error.
arXiv:2605.18475 | part | Budgeted reconstruction-based precision selection.

NEED AND DECISIVE COMPARISON

Hybrid reasoning deployments face genuine stopping failures. Cannot Forget, Table 6, reports Qwen3.5-9B budget hits of 41.0% FP32, 62.3% BF16, 43.5% selective FP32 and 40.4% stochastic BF16. At 16 bits, stochastic rounding already largely resolves the problem.

The strongest low-bit comparator is GGA@4+PW-S8. Table 7 reports 69.83% versus STEP’s 63.67% at 5.784 versus 5.790 bits/value on 4B.

First measure whether stopping-based head exchanges beat GGA at identical packed memory, codec and decoding settings. Report held-out accuracy, premature exits and budget hits. Test whether individual intervention scores predict joint exchanges. A larger closing probability alone can reward premature termination.

All five selected PDFs opened. No measured incremental benefit for the proposed allocation was found.
```