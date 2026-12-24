# Codex: GO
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

# Claude: GO
```
VERDICT: GO — no one has measured whether ranking heads by a stop-probability cost changes per-head state widths or accuracy at matched bytes compared with GGA; size unknown, so that is the first measurement.

Closest works:
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12; full HTML opened, part of Appendix D text not in the fetched part). Shares: the fixed-text end-of-thinking probe. Table 11 row: "Change in log p(</think>) at the fp32 stop (nats)": -1.59 for 4B, -1.87 for 9B in bf16. It picks heads by update loss: "Selective fp32 retains 10% of heads in fp32, chosen by the share of fp32 decode updates bf16 would discard" (App. A). Differs at steps 2-3: it does not split the stop shift by head, does not use it as a cost, and tests only 16-bit, no budget ("The paper does not test any sub-16-bit width").
- arXiv:2610.39931 GGA+PW (2026-10; opened). Shares: per-head state widths under a fixed integer-sum budget, solved by DP (§4.2.3, B.1). Differs at the cost: "we use the next-token language-model loss" on WikiText-2 (§4.2.1), offline and not tied to stopping.
- arXiv:2611.37751 RTAQ (2026-11; opened). Shares: protecting the components tied to termination, then a knapsack for the rest. Differs: it selects MoE weight experts by how often they activate at closing positions (Eq. 8, τ=0.8), not by an error-removal effect, and it does not quantize state or KV.
- arXiv:2612.33476 FisherQuant (2026-12; opened, web only). A warning case: on clean prefixes the </think> probe stays at 1.000 while free-generation closure "collapses ... to 42.5%". The authors conclude "static probes cannot substitute for full-length generation" (§6.2). This was weights by layer, not state by head, but the plan must test for the same failure.
- arXiv:2611.38968 (2026-11; opened). Uniform state width; "We leave a mixed-precision scheme to future work."

Is the need real: yes. bf16 state alone costs 85.6→70.8 accuracy plus longer outputs (2611.12127, from the note only), and BF16 running state costs −11.1 pts on MATH-500 (2612.07603, from the note only). Today people use per-head allocation by gradient-weighted LM loss (GGA), by decay or lifetime (DAMP, STEPQuant), or keep the slowest heads in high precision. None of these looks at the stop decision.

Strongest comparator: GGA+PW per-head DP at the same packed peak, plus decay-ranked selection (2612.29580). Judge by free-generation accuracy, cap rate and closure, not by the probe.
```
Ids from the files (same | part | different, deciding step):
- 2612.29580: part. The probe is the same; the head ranking is by update loss, at 16-bit only.
- 2611.12127: part. Same symptom (longer reasoning), measured on the whole model, not per head.
- 2610.39931: part. Same allocation setup; the cost is LM loss.
- 2609.38169 STEPQuant: part. Lifetime-based allocation; no stop signal.
- 2608.27513 DAMP: part. Decay-based allocation.
- 2609.30950: part. Gramian/decay allocation.
- 2610.29545 PACE: part. Fixed 8/4-bit head split.
- 2611.38968: different. Uniform width.
- 2610.15709: different. Rounding rule, no allocation.
- 2610.15139: different. Per layer, NLL.
- 2611.01864: different. Error accumulation, no allocation.
- 2611.37751 RTAQ: part. Termination components are found by routing, in weights.
- 2612.12635: different. Forced stop.
- 2610.19934: different. Pruning plus a steering direction (abstract only).
- 2606.02011: different. Weights, loop rescue.
- 2605.05561: different. External controller.
- 2607.11317: different. Monitor.
- 2611.21946: different. Measures commitment, not width.
- 2612.11997: different. Weight compression.
- 2612.07603: different. Active state kept at FP32.

I found no web paper that removes rounding error one component at a time and measures the change in stop probability (search only).

I read only the three files in this folder and wrote no file. Two web search results are listed above that I did not open.

Sources:
- [arXiv:2612.29580](https://arxiv.org/html/2612.29580)
- [arXiv:2610.39931](https://arxiv.org/html/2610.39931)
- [arXiv:2611.37751](https://arxiv.org/html/2611.37751)
- [arXiv:2612.33476](https://arxiv.org/html/2612.33476)
- [arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [arXiv:2609.30950](https://arxiv.org/pdf/2609.30950) (search listing only)
- [arXiv:2606.00206](https://arxiv.org/html/2606.00206v1) (search listing only)

