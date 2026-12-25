```
VERDICT: GO — How much delayed KV demotion improves uninterrupted Qwen3.5-4B generation over identical final widths from token zero remains unmeasured (size unknown). The leading explanation for the restart advantage is already published.

Steps
1. Reserve a fixed runtime budget for recurrent state and growing KV.
2. Begin at KV4 and demote existing KV only upon filling memory.
3. Compare against the same final widths throughout uninterrupted generation.
4. Attribute excess completion after restarting identical prefixes to reconstructed state, KV, or other execution differences.

Closest full texts

PM-KVQ, July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
Direct precedent for steps 1–2, including 4→2. Appendix C.8 explains early precision benefits. Table 4 compares shrinking arithmetic. Neither isolates the requested hybrid restart interaction.

Cannot Forget, Cannot Stop, December 2026
https://arxiv.org/pdf/2612.29580
§4.5: “Because prefill rounds the state far less often than autoregressive decoding, each rebuild erases most accumulated rounding error.”
Table 3 directly intervenes on rebuild frequency. Qwen3.5-9B bf16 excess budget hits fall from 37.9 points uninterrupted to 8.5 at 16K rebuilds and 1.9 at 4K. Table 11 finds −1.59 nats at the 4B thinking closure under bf16. Strong causal precedent for step 4. The KV schedule interaction remains open.

Stage-Replay Divergence, July 2026
https://arxiv.org/pdf/2607.28495
Table 4: “Suffix different 166/200 0/200”
BF16 versus FP32, identical prefixes, incremental versus fresh prefill. Establishes a competing KV explanation for step 4 on a nonhybrid model.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/pdf/2611.38968
Table 1: “Joint KV4 + S6, EF 32 +0.044 0.555 1.00”
Same 4B model and joint allocation, fixed widths. Memory accounting at 512 tokens leaves the live growing-budget decision unresolved.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
Appendix B: “we keep only the requests that completed in both runs.”
Live pressure-triggered precision demotion. Its paired accuracy comparison cannot settle differential completion.

File IDs (listing only except the five full texts above and their version aliases)

arXiv:2505.18610 | part | 2, progressive shrinking
arXiv:2505.18610v2 | part | 2, same revised method
arXiv:2612.29580 | part | 4, causal rebuild experiment
arXiv:2611.12127 | part | 4, recurrent rounding and length
arXiv:2607.28495 | part | 4, identical-prefix KV reconstruction
arXiv:2611.38968 | part | 1, joint static quantization
arXiv:2612.18060 | part | 2, pressure-triggered demotion
arXiv:2603.08727 | part | 2, capped demotion and eviction
arXiv:2611.29497 | part | 2, constant-budget online actions
arXiv:2609.07966 | different | 2, admission-time choice
arXiv:2612.14202 | part | 2, mixed-precision runtime
arXiv:2609.33536 | part | 2, mixed-fidelity execution
arXiv:2610.05685 | part | 3, equal-byte static tradeoffs
arXiv:2510.01290 | part | 3, adaptive precision and length inflation
arXiv:2608.04771 | part | 3, compression-dependent output length
arXiv:2606.03458 | part | 3, cumulative KV errors
arXiv:2605.23200 | different | 2, retained-position allocation
arXiv:2402.02750 | part | 2, delayed residual quantization
arXiv:2610.24499 | different | 2, delayed prefill eviction
arXiv:2610.19605 | part | 2, mixed-precision long decoding
arXiv:2609.04748 | part | 4, cache-dependent trajectories
arXiv:2611.30720 | part | 4, historical restoration changes logits
arXiv:2608.30310 | part | 4, recurrent reconstruction with retained KV
arXiv:2609.33477 | part | 4, suffix replay
arXiv:2609.04434 | part | 4, selective hybrid memory retention
2026.findings-emnlp.2061 | part | 4, same selective retention
arXiv:2612.07603 | part | 4, running versus resting precision
arXiv:2612.14411 | part | 4, branched recurrent checkpoints
arXiv:2609.36526 | part | 4, counterfactual continuation
arXiv:2611.40077 | part | 4, decay controls reasoning duration
sglang#51531 | part | 4, recurrent dtype and cutoffs
arXiv:2610.15139 | part | 4, recurrent quantization feedback
NeurIPS2026-LCFM-173810 | part | 4, same feedback mechanism
arXiv:2609.38169 | part | 4, recurrent error propagation
arXiv:2609.04490 | part | 4, recurrent write-back
arXiv:2609.39185 | part | 4, recurrent rounding mitigation
arXiv:2608.27513 | part | 1, decay-aware state allocation
arXiv:2610.39931 | part | 1, low-bit GDN allocation
arXiv:2609.30950 | part | 1, recurrent storage distortion
arXiv:2612.11997 | part | 4, compression-induced nontermination
arXiv:2611.37751 | different | 4, expert-weight termination repair
arXiv:2606.25519 | different | 4, weight-induced length inflation
arXiv:2606.00206 | different | 4, hesitation-marker intervention
arXiv:2605.05561 | different | 4, external stopping controller
liquid-antidoom-2026-07 | different | 4, unquantized repetition
rStation:kv_cache_pareto_frontier/1 | part | 1, same-model KV2/KV4 allocation
rStation:kv_cache_pareto_frontier/9 | part | 1, recurrent memory crossover

Need and decisive comparison

Serving operators already encounter this confound through vLLM preemption. Table 6 of Cannot Forget reports Qwen3.5-4B budget hits of 70.9% with bf16 versus 52.3% with same-width stochastic rounding.

Compare uninterrupted PM-KVQ-style demotion against uninterrupted fixed widths at matched measured peak bytes, with stochastic rounding as a strong state baseline. Cross both schedules with identical-prefix rebuilds, then swap recurrent state and KV separately. Report paired completion and correctness over every prompt. The difference between schedule gains with and without rebuilds is the first missing measurement.

All five selected PDFs opened.
```