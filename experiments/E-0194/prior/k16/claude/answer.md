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
