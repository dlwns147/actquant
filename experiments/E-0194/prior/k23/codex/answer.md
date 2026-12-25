```text
VERDICT: GO — Whether changing the KV/state precision split during generation improves answer accuracy over the best fixed split at identical peak resident bytes remains unmeasured; size unknown.

DECISION CHAIN
1. Observe current sequence length, occupied bytes and existing precision assignments.
2. Estimate candidate codecs’ effects on subsequent reads and answer quality, including accumulated writeback errors.
3. Choose where and when to change precision across both memories under one hard cap.
4. Repeat on the resulting trajectory, accounting for irreversible information loss.

CLOSEST FULL TEXTS

Joint KV-Cache and Recurrent-State Quantization, 2026-11
https://arxiv.org/pdf/2611.38968
§8: “At long context the KV cache is the footprint and the state is a rounding error on the memory axis”. Already establishes length-dependent allocation priorities and approximate loss additivity. Evaluates simulated fixed configurations. Figure 5’s frontier excludes feedback storage. Table 1 reports GSM8K .555 versus .600 BF16, statistically inconclusive.

GGA + Pure-Write, 2026-10
https://arxiv.org/pdf/2610.39931
Appendix, p.18: “both the window length and the bit width of every head are frozen.” Equation 8 prices candidate errors using future-loss gradients. Page 22 reports 69.83 versus STEP+PW 63.67 at 5.784 versus 5.790 bits/value on 4B. State-only allocation.

STEPQuant, 2026-09
https://arxiv.org/pdf/2609.38169
Appendix A.3: “The expectation is taken over calibration tokens.” Propagates write errors into future readout distortion, then calibrates state precision offline.

Gossamer, 2026-11
https://arxiv.org/pdf/2611.29497
Page 9: “A comparator unit then selects the single action that yields the highest utility”. Online eviction, merging and quantization incorporate codec fidelity and displacement cost. KV only.

Downshift, 2026-12
https://arxiv.org/pdf/2612.18060
§3.4: “The controller first looks for a single eligible request that can cover the shortfall alone.” Physically reclaims KV blocks during decoding. Appendix B evaluates served accuracy. Selection follows resource pressure across requests.

NEED AND FIRST TEST

Hybrid reasoning servers face a real tradeoff. Existing evidence establishes precision sensitivity and practical reclamation, while near-additive joint losses weaken the case for sophisticated interaction modeling. Measure paired generated-answer accuracy and completion failures across crossover lengths against the best feasible fixed split, then a length-only switching schedule. Combine GGA+PW with competitive mixed-precision KV and compare the published KV4/S6 feedback recipe. Charge residuals, scales, windows and conversion peaks. Isolate the incremental benefit of history-aware decisions.

FILE IDS
Unstarred entries assessed from supplied listings only. * Full text opened. No failed full-text opens.

arXiv:2611.38968 | part* | joint frontier, fixed configurations
arXiv:2610.39931 | part* | future-loss state allocation frozen
arXiv:2609.38169 | part* | calibrated propagated state error
arXiv:2611.29497 | part* | online utility, KV only
arXiv:2612.18060 | part* | pressure-triggered KV demotion
arXiv:2608.27513 | part | decay-based state allocation
arXiv:2609.30950 | part | state readout distortion
arXiv:2610.15139 | part | scale-state feedback
NeurIPS2026-LCFM-173810 | part | scale-state feedback
NeurIPS2026:173810 | part | scale-state feedback
arXiv:2611.01864 | part | temporal rounding interactions
arXiv:2610.15709 | part | write preservation and bypass
arXiv:2610.29545 | part | periodic state encoding
arXiv:2609.39185 | part | recurrent rounding error control
arXiv:2609.04490 | part | recurrent writeback feedback
arXiv:2611.12127 | part | state precision changes generation length
arXiv:2612.29580 | part | rounding affects termination
arXiv:2611.07552 | part | state rank allocation
arXiv:2612.28739 | part | online basis, fixed ranks
arXiv:2612.02307 | part | adaptive state residual
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2612.12939 | part | memory horizon controls pruning
arXiv:2612.07603 | different | resting-state compression
arXiv:2608.30386 | different | checkpoint compression
arXiv:2611.36893 | different | checkpoint differences
arXiv:2612.17776 | different | joint prefix reuse
arXiv:2611.26153 | different | migration scheduling
arXiv:2610.14754v2 | part | recurrence predicts KV retention
arXiv:2610.14754 | part | same predictive eviction
OpenReview:b47jrUdTcU | part | recurrent signals guide KV retention
arXiv:2609.27470 | part | state-guided video KV eviction
arXiv:2609.02029 | part | hybrid head residency
arXiv:2612.23920 | part | recurrent computation reaches KV
arXiv:2612.21564 | part | dependent codec errors
arXiv:2603.08727 | part | online capped KV demotion
arXiv:2510.01290 | part | reasoning-dependent KV precision
arXiv:2505.18610v2 | part | progressive KV quantization
arXiv:2505.18610 | part | progressive KV quantization
arXiv:2609.07966 | part | prompt-level quality and capacity prediction
arXiv:2609.37988 | part | learned KV compression choices
arXiv:2612.14202 | part | runtime KV policy execution
arXiv:2610.18642 | part | gradient-weighted KV budget
arXiv:2605.08317 | part | KV rate-distortion allocation
arXiv:2605.06675 | part | separable KV allocation
arXiv:2610.11245 | part | query-dependent read precision
arXiv:2612.22714 | part | query-calibrated KV widths
arXiv:2612.16389 | part | streaming KV format selection
arXiv:2610.19605 | part | key precision allocation
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2609.24298 | part | KV bit-rank allocation
arXiv:2502.04420 | part | offline KV sensitivity
arXiv:2506.08018 | part | gradient-based KV allocation
arXiv:2512.19206 | part | query-aware KV precision
arXiv:2610.05685 | part | KV precision-count exchange
arXiv:2610.25431 | part | task-aware layer budgets
arXiv:2509.08315 | part | evolutionary KV budgets
OpenReview:Ha1JYBbjAn | part | KV precision and scale interactions
OpenReview:aqq2yGKhmU | part | successor sensitivity
2026.findings-acl.201 | part | KV quantization and eviction
ACL:2026.findings-acl.201 | part | KV quantization and eviction
acl:2026.findings-acl.201 | part | KV quantization and eviction
OpenReview:b6qQmQ2F13 | part | memory-optimal precision tradeoffs
arXiv:2510.10964 | part | memory-optimal precision tradeoffs
rStation:kv_cache_pareto_frontier/9 | part | hybrid crossover and read cost
rStation:kv_cache_pareto_frontier/4 | part | sparse KV reads
rStation:kv_cache_pareto_frontier/1 | part | selected KV page precision
rStation:kv_cache_pareto_frontier/8 | different | baseline frontier
```