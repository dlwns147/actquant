```text
VERDICT: GO — Whether lowering live recurrent-state precision first beats demoting historical KV first under the same growing memory constraint remains unmeasured, size unknown.

The proposed steps
1. Start with sufficient recurrent precision to preserve learned forgetting rates.
2. Monitor combined resident bytes as KV grows.
3. At pressure, choose between recurrent-state demotion and historical KV demotion.
4. Continue decoding with the converted memory and higher-precision fresh KV writes.

Closest published work

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, p. 6. “The frontier at long context therefore shows how the memory axis moves, not how the loss changes with T.” Already solves the static allocation problem. Extrapolates footprints using 512-token loss. Leaves step 3 during generation open.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026, §3.4. “Once decoding is fast again, the controller raises the precision of newly written pages one rung at a time.” Implements pressure-triggered demotion and subsequent higher-precision writes. Selects running requests for KV demotion without a recurrent-state alternative.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), May 2025, revised July 2026, §3.1. “During generation, we initially store the KV Cache in 16-bit format to alleviate the large cumulative quantization error.” Progressively shrinks existing KV at capacity through 16/8/4/2 bits. Covers the KV branch.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, Table 1. “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads in FP32 removes 88% of excess budget hits on Qwen3.5-9B. Establishes step 1 with fixed protection.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026, p. 10. “It ranks key channels using quantization error and decay-based error retention estimated during calibration, then realizes the allocation as a static mixed-precision layout.” Supplies allocation theory within recurrent memory.

File IDs — full texts above, all other IDs listing only. No selected PDF failed to open.

arXiv:2611.38968 | part | Joint static frontier.
arXiv:2612.18060 | part | Pressure and fresh-write recovery.
arXiv:2505.18610v2 | part | Capacity-triggered KV shrinking.
arXiv:2505.18610 | part | Same PM-KVQ work.
arXiv:2612.29580 | part | Protect slow forgetting.
arXiv:2608.27513 | part | Decay-aware fixed allocation.
arXiv:2611.12127 | part | State rounding from generation start.
arXiv:2612.07603 | part | Running versus resting state precision.
arXiv:2608.30386 | part | Decay-aware checkpoint compression.
arXiv:2609.38169 | part | Temporal state-error propagation.
arXiv:2609.30950 | part | State-error sensitivity.
arXiv:2610.39931 | part | Gradient allocation and buffered writes.
arXiv:2609.38166 | part | Periodic state conversion.
arXiv:2610.29545 | part | Buffered state rounding.
arXiv:2610.15709 | part | Preserve small state updates.
arXiv:2609.39185 | part | State rounding correction.
arXiv:2611.01864 | part | Recurrent rounding accumulation.
arXiv:2610.15139 | part | Scale-state feedback.
NeurIPS2026-LCFM-173810 | part | Same feedback mechanism.
NeurIPS2026:173810 | part | Same feedback mechanism.
arXiv:2611.40077 | different | Intentionally changes forgetting.
arXiv:2611.07552 | different | Fixed state rank allocation.
arXiv:2612.28739 | different | Online basis updates at fixed ranks.
arXiv:2608.23599 | part | Irreversible KV page demotion.
arXiv:2603.08727 | part | Online demotion with protected recent KV.
arXiv:2611.29497 | part | Pressure-triggered KV action selection.
arXiv:2612.14202 | part | Mixed-precision KV serving infrastructure.
arXiv:2609.33536 | part | Mixed-fidelity KV execution.
arXiv:2402.02750 | part | High-precision recent KV.
arXiv:2610.18642 | part | Budgeted KV precision.
arXiv:2605.08317 | part | KV rate-distortion allocation.
arXiv:2609.07966 | different | Admission-time selection.
arXiv:2612.17776 | different | Joint prefix reuse scheduling.
arXiv:2610.14754v2 | different | Recurrent signals select KV eviction.
arXiv:2610.14754 | different | Same eviction method.
arXiv:2611.30720 | part | Historical conversion changes retained values.
rStation:kv_cache_pareto_frontier/9 | part | Recurrent-state cost crossover.

Need and decisive comparison

Hybrid reasoning servers face a real trade-off. Joint Quantization, p. 9, reports Qwen3.5-4B GSM8K accuracy of 60.0% baseline, 59.5% with KV4, and 34.5% with S8 without feedback. These fixed-format results favor protecting state on reasoning but cannot establish the cost of switching late.

Compare against Downshift-style KV demotion with permanently protected slow heads, PM-KVQ, and the best fixed joint configuration including error feedback. Charge residuals, metadata and conversion peaks. Measure paired reasoning accuracy, retrieval, budget hits and latency at identical physical caps. The research contribution must be a predictable advantage from choosing conversion order.
```