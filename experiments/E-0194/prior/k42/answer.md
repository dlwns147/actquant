# Codex: GO
```text
VERDICT: GO — Whether exploiting weight-error cancellation changes the best joint state/KV allocation and improves held-out quality at equal runtime memory remains unmeasured; size unknown.

Decision sequence
1. At each allocation point, obtain the original FP16 distribution P and current quantized-weight distribution Q on identical prefixes.
2. Simulate a head or block downgrade producing Q′. Price it by KL(P‖Q′) − KL(P‖Q), retaining negative values.
3. Allocate across both memories under the byte constraint, updating prices as decoding proceeds.

Closest full texts

Hwang et al., October 2026
https://arxiv.org/pdf/2610.06479
§4.4: “Second, we refine the selected evictions using mask-level marginal costs.” Appendix C implements repeated refinement. This already captures interacting marginal KL changes during generation. Its reference is the full-cache prediction, without a separate original-weight teacher.

Sieberling et al., October 2024
https://arxiv.org/pdf/2410.14649
§1: “between the outputs of the offspring and the original model, on a set of calibration samples.” EvoPress already optimizes original-model KL across interacting compression choices. Its search operates on model layers offline.

Gokhale et al., December 2025
https://arxiv.org/pdf/2512.01953
§6.1: “pairing 4-bit weight quantization with k4v4 improves HotpotQA accuracy compared to k8v4.” Actual beneficial downgrades exist. This configuration sweep establishes neither teacher-KL cancellation nor its cause.

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§2: “We study post-training, data-free quantization of inference memory with the weights untouched.” Table 1 reports Qwen3.5-4B GSM8K 0.555 versus 0.600 baseline with joint KV4/S6 feedback. Uniform widths and residual storage limit the comparison.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
Eq. 8: “defines the nonnegative cost”. Table 7 reports GGA+PW 69.83 versus STEP+PW 63.67 at 5.784 versus 5.790 state bits/value. Squared sensitivity excludes the proposed cancellation signal.

Need and decisive comparison

Hybrid-model operators already choose memory splits and head precision. The marginal-KL principle itself has substantial precedent. First measure how often changing the teacher reverses equal-byte choices, then measure held-out generation gains and scoring overhead. Isolate old-content loss with controlled replay. Compare against original-teacher whole-plan search, Hwang-style marginal refinement, GGA+PW combined with progressive KV allocation, and an otherwise identical quantized-weight-teacher allocator. Charge teacher execution and feedback buffers.

IDs below are listing-only except the five full texts above. No attempted full text failed to open.

arXiv:2610.06479 | part | marginal mask KL with full-cache reference
arXiv:2410.14649 | part | original-teacher KL search over model compression
arXiv:2512.01953 | part | beneficial KV downgrade under W4
doi:10.18653/v1/2026.eacl-industry.9 | part | same systems sweep
2026.eacl-industry.9 | part | same systems sweep
arXiv:2611.38968 | part | joint memory allocation with unchanged weights
arXiv:2610.39931 | part | nonnegative recurrent-head prices
arXiv:2607.17568 | part | dense-teacher KL cross-module interactions
arXiv:2609.18916 | part | joint pruning cross terms
arXiv:2609.25916 | part | end-to-end cross-layer allocation search
arXiv:2607.23047 | part | upstream-conditioned weight sensitivity
arXiv:2610.16020 | part | inherited quantization-error compensation
arXiv:2604.13440 | part | full-model forward-KL sensitivity
OpenReview:34VlQmtqkM | part | compose directional compression effects
arXiv:2612.21564 | part | coupled KV widths and held-out KL
arXiv:2609.24298 | part | KL-based key bit/rank allocation
OpenReview:Ha1JYBbjAn | part | interacting K/V precision choices
arXiv:2502.04420 | part | whole-model KV precision search
arXiv:2509.08315 | part | evolutionary KV allocation by task fitness
arXiv:2610.25431 | part | multi-objective layer cache search
arXiv:2610.18642 | part | additive gradient-based KV allocation
arXiv:2506.08018 | part | gradient-based layer KV widths
arXiv:2505.18610 | part | progressive KV precision
arXiv:2505.18610v2 | part | progressive block allocation
arXiv:2605.08317 | part | rate-distortion KV allocation
arXiv:2605.06675 | part | separable KV distortion prices
arXiv:2606.24033 | part | separable RoPE-aware bit costs
arXiv:2612.22714 | part | query-calibrated KV distortion
arXiv:2512.19206 | part | query-aware mixed KV widths
arXiv:2610.19605 | part | pair-norm key allocation
arXiv:2608.28911 | part | semantic KV precision thresholds
arXiv:2611.29497 | part | online utility-based cache actions
arXiv:2612.18060 | part | workload-triggered KV downgrades
arXiv:2612.14202 | part | serving mixed-precision KV policies
arXiv:2609.33536 | part | runtime fidelity changes
arXiv:2609.37988 | part | learned context-dependent compression
arXiv:2609.07966 | part | adaptive cache policy selection
arXiv:2501.19392 | part | adaptive KV widths
arXiv:2510.01290 | part | thought-dependent cache compression
arXiv:2611.10096 | part | coordinated KV widths across agents
arXiv:2609.02029 | part | hybrid per-head residency
OpenReview:b47jrUdTcU | part | temporal hybrid KV compression
rStation:kv_cache_pareto_frontier/1 | part | question-guided page precision
arXiv:2610.22130 | part | joint eviction residual interactions
arXiv:2610.07643 | part | continuation-based eviction scoring
arXiv:2611.07552 | part | heterogeneous recurrent-head ranks
arXiv:2612.28739 | part | online recurrent rank selection
arXiv:2610.36617 | part | spectral recurrent rank allocation
arXiv:2609.30950 | part | recurrent readout-distortion allocation
arXiv:2609.38169 | part | propagated state-error sensitivity
arXiv:2608.27513 | part | decay-based state widths
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2612.29580 | part | selective slow-head precision
arXiv:2611.12127 | part | recurrent rounding and reasoning drift
arXiv:2611.01864 | part | temporal rounding-error cross terms
arXiv:2610.15139 | part | state-dependent quantization feedback
NeurIPS2026-LCFM-173810 | part | learned state allocation failure
arXiv:2611.40077 | part | beneficial accelerated forgetting
github:Jeevash23/inside-deltanet-hybrids | part | controlled forgetting intervention
arXiv:2403.01241 | part | compensate weight errors with intact KV
arXiv:2609.04748 | part | weight/cache divergence interaction
arXiv:2607.16184 | part | runtime weight/KV memory trade
OpenReview:aqq2yGKhmU | part | direction-sensitive hybrid PTQ
ACL:2025.findings-acl.551 | different | fixed state widths and block reconstruction
doi:10.18653/v1/2025.findings-acl.551 | different | same fixed-width Q-Mamba
arXiv:2612.07603 | different | resting-state compression only
arXiv:2610.36950 | different | frozen prompt-cache codec
arXiv:2610.11245 | different | changes read precision without reducing stored width
arXiv:2610.14754v2 | different | recurrent signals guide KV eviction
arXiv:2606.07560 | different | suppressive heads identified using task labels
byteshape-2026-07 | different | KL ranking diagnostic without allocation
```

# Claude: GO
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

