```
VERDICT: GO. Nobody has measured whether a cache lowering's price, taken against the FP16 original instead of the quantized-weight model, is negative on held-out text, or whether it changes a KV/state allocation (size unknown; that is the first measurement). The closest evidence suggests it is near zero: KVQuant W4 + KV4 adds +0.02 PPL, and 2611.38968 finds the KV×state interaction at about 3 % of the loss, vanishing at 9B (no weight quantization there).

Closest works (full text opened unless marked):
- CLADO, Deng et al., arXiv 2307.05657 (2023-07), ar5iv §1/§4.2: sensitivities are "computed by taking the difference in the loss of the quantized model from that of the full-precision model". Negative off-diagonal terms "reduce the sum of losses". Shares the core: a signed price against FP that rewards cancellation. Differs at the step that decides: it prices weight layers only and clamps negative eigenvalues to zero (§4.2). Nothing on cache, state or time.
- GPTAQ, arXiv 2504.02692 (2025-04): "always match the quantized layer's output to the exact output in the full-precision model". Table 1: LLaMA3-70B W4A4 PPL 9.44 → 6.93. Shares the FP target that absorbs upstream drift. Differs: it compensates inside the weights, with no runtime-memory allocation.
- Price of Precision, arXiv 2610.15629 (2026-10), §A10.2 Eq. A12: total = Σ A(u) + A_kv, "where A_kv is measured with reference weights". The cache price is additive and taken against the uncompressed model, but it is never signed or interacted with weight drift. §A11.1: the additive sum "overestimates joint KL". A12 opened; the remark that joint ranking is unvalidated was not found in the text.
- Joint KV/state quant, arXiv 2611.38968 (2026-11), §7.1: excess loss +0.029 nats at 0.8B and −0.002 [−0.009, 0.005] at 9B. Weights stay in bf16 (§4.1). Allocation is uniform per memory only.
- When Does Compensating Inherited Error Help?, arXiv 2610.16020 (2026-10), abstract only: half-strength compensation wins, but "lowering full-network loss on the selection data did not reliably lower it on new text". This is the direct risk for negative prices.

Ids from files:
2610.15629 part (reference-weight KV price, unsigned) | 2611.38968 part (interaction measured, no weight quant) | 2610.16020 part (cancellation fails to transfer) | 2604.13440 part (KL to full model, weights only) | 2607.28699 WitCert part (cross-layer cancellation; listing only) | 2609.25916 CASA part (end-to-end loss, cross-layer; weights) | 2511.06516 TAQ part (KL, weights) | 2512.01953 KV Pareto part (joint W+KV frontier, errors compound) | VLM-PTQ part (residual-aware compensation, weights) | 2609.24298 different (KV-only KL) | 2607.08734 different | 2611.07552, 2612.28739 different (BF16 weights) | 2610.15139, 2611.01864, 2610.15709 different (state codec) | ACL 2025.findings-acl.551 Q-Mamba different | 2609.34866 different

Is the need real: yes. Anyone serving W4 hybrids under a memory cap must choose how cache widths are priced. Today they price against the deployed quantized model, or additively against reference weights (Price of Precision), and treat interaction as zero. No one opened prices cache lowerings signed against FP16.

Theory check: zero-mean rounding makes the expected cross term zero. A real negative price needs a systematic cache error aligned against the weight drift, for example decay-like loss of old content. Otherwise the negative prices are calibration noise, which 2610.16020 warns about. The first measurement is the held-out sign agreement of per-head negative prices against a split-half noise floor.

Strongest comparator: an additive per-head KL price against the quantized-weight model, with exact state, solved by knapsack/DP (Price of Precision, Eq. A12 style). Add CLADO pairwise terms, PSD-clamped, as the interaction-aware arm.

Seen only in listing: WitCert, 2610.16020 (abstract), QEP. Would not open: GPTAQ PDF (HTML used).
```
