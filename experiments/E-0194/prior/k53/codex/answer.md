```text
VERDICT: GO
Whether forecasting width-dependent retention changes which state or KV head should surrender the next byte, and reduces subsequent loss against the best composed allocator, remains unmeasured. Size unknown.

Decision sequence
1. Observe current cache length, head-specific quantization residuals, transition statistics and expected remaining generation.
2. Propagate state errors through decay and directional overwrite, including measured changes in retention under repeated corrected writes. Reuse stored KV errors across future reads.
3. Convert both to cumulative second-order predictive loss in nats.
4. Rank width reductions jointly by incremental loss per byte actually released now.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/html/2611.38968v1), Nov 2026, §2.
“We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already solves the context-dependent budget split. Figure 4 reuses 512-token loss at longer footprint horizons.

[GGA + Pure-Write](https://arxiv.org/html/2610.39931v1), Oct 2026, Appendix B.5.
“Deployment involves no backpropagation, and both the window length and the bit width of every head are frozen.”
Already propagates future loss gradients through recurrent transitions and prices candidate residuals. State only.

[STEPQuant](https://arxiv.org/html/2609.38169v1), Sep 2026, Appendix B.1.
“We sum squared output error over heads, trajectories, and subsequent steps.”
Removing native error correction increases INT6 error 26.82×. Single-injection readout damage omits repeated codec-dependent retention changes.

[Cannot Forget, Cannot Stop](https://arxiv.org/html/2612.29580v1), Dec 2026, Appendix D, Table 13.
“Qwen3.5 9B | 88.9 | 43.4 | 80”
Slow-head bf16 realized decay reaches 88.9% with writes versus 43.4% without. Measure signed retention changes. Rounding can prolong memory.

[Behavior-Preserving KV Cache Compression](https://arxiv.org/pdf/2610.06479), Oct 2026, p. 3.
“Thus, the next-token KL is the first term of the continuation-level behavioral discrepancy.”
Derives the future objective, then scores observable positions for eviction.

Candidate IDs
F = full text checked, L = project listing only.

arXiv:2611.38968 | part | F joint uniform grid
arXiv:2610.39931 | part | F offline state adjoint
arXiv:2609.38169 | part | F state error lifetime
arXiv:2612.29580 | part | F realized decay
arXiv:2610.06479 | part | F continuation KL
arXiv:2609.30950 | part | F online state Gramian allocation
arXiv:2608.27513 | part | F decay-weighted state channels
arXiv:2608.23599 | part | F irreversible KV demotion
arXiv:2610.18642 | part | F gradient-weighted KV allocation
NeurIPS2026-LCFM-173810 | part | L state feedback and horizon
NeurIPS2026:173810 | part | L same feedback study
arXiv:2610.15139 | part | L scale feedback
arXiv:2611.35589 | part | L Fisher allocation for weights
OpenReview:Ha1JYBbjAn | part | L KV head sensitivity
rStation:kv_cache_pareto_frontier/9 | part | L hybrid byte crossover
rStation:kv_cache_pareto_frontier/1 | part | L KV page upgrades
arXiv:2610.15709 | part | L corrected writes
arXiv:2612.28739 | part | L state rank allocation
OpenReview:b47jrUdTcU | different | L recurrent signals select KV entries
arXiv:2610.14754 | different | L recurrent-guided eviction
arXiv:2610.14754v2 | different | L recurrent-guided eviction
arXiv:2610.25431 | part | L searched eviction budgets
arXiv:2611.01864 | part | L correlated write errors
arXiv:2611.07552 | part | L heterogeneous state ranks
arXiv:2609.02029 | part | L hybrid KV head windows
arXiv:2611.12127 | part | L state precision and generation length
arXiv:2609.24298 | part | L KV bit-rank allocation
arXiv:2605.08317 | part | L KV rate-distortion allocation
arXiv:2610.11245 | different | L read precision leaves storage unchanged
arXiv:2510.00636 | part | L future-query estimation
arXiv:2607.05316 | part | L remaining-length estimator
arXiv:2609.39185 | part | L recurrent rounding correction
arXiv:2609.25916 | part | L curvature-based allocation
arXiv:2609.38166 | part | L periodic state writes
arXiv:2603.10335 | part | L remaining-length prediction
arXiv:2612.18060 | part | L online KV reclamation
arXiv:2510.01290 | part | L thought-dependent KV precision
arXiv:2608.30386 | part | L checkpoint decay horizon
arXiv:2611.29497 | part | L constant-budget KV utility
arXiv:2610.22130 | part | L eviction perturbation
arXiv:2610.05685 | part | L KV precision-count tradeoff
arXiv:2505.18610v2 | part | L progressive KV precision
arXiv:2505.18610 | part | L progressive KV precision
arXiv:2502.04420 | part | L calibrated KV widths
arXiv:2610.36617 | part | L balanced state rank allocation
arXiv:2510.08525 | part | L learned head residency
zenodo:23137174 | part | L repeated KV error exposure
arXiv:2501.19392 | part | L adaptive KV precision
arXiv:2605.18475 | part | L global weight allocation
arXiv:2607.16892 | part | L uncertain output horizon
arXiv:2604.15409 | part | L persistent cache error, snippet only
arXiv:2608.28911 | part | L semantic KV widths
arXiv:2611.10096 | part | L coordinated KV budgets
arXiv:2612.07603 | different | L resting versus active states
arXiv:2610.07643 | part | L sampled future KV use
arXiv:2610.29545 | part | L periodic state encoding
arXiv:2612.22714 | part | L query-weighted KV distortion
arXiv:2608.04074 | part | L query-weighted key transform
arXiv:2612.17776 | different | L hybrid checkpoint reuse
arXiv:2506.08018 | part | L gradient-based KV widths
arXiv:2609.04490 | part | L repeated writeback loss
arXiv:2608.14191 | part | L KV transform coding
arXiv:2611.26153 | different | L joint migration scheduling
arXiv:2604.13440 | part | L predictive KL sensitivity
arXiv:2612.12939 | part | L horizon-corrected Fisher pruning
arXiv:2605.06675 | part | L KV distortion allocation
arXiv:2607.17568 | part | L cross-module Fisher coupling
arXiv:2612.14202 | part | L runtime KV precision policies
arXiv:2512.19206 | part | L query-aware KV widths
arXiv:2606.24033 | part | L positional KV bit allocation
arXiv:2610.41508 | different | L prefix-cache placement

Need and strongest comparison

Hybrid inference operators face a real crossover. Joint §6.3 reaches 40% of bf16 modeled cache bytes on Qwen3.5-4B where either isolated compression stops at 70%. At 32K, prioritize KV. Section 6.7 finds six-bit state error feedback nearly eliminates horizon growth (+0.037 to +0.038 nats), substantially narrowing the opportunity.

Compare against an empirically optimized joint split combining GGA+PW-S8 with calibrated mixed-precision KV, plus uniform error feedback. Charge residuals, scales and queues. First measure held-out cumulative NLL regret against actual paired head demotions at matched packed peak bytes across horizons. Ablate the retention correction separately.

Access: Behavior-Preserving HTML failed, PDF opened. Remaining L entries were not independently verified.
```