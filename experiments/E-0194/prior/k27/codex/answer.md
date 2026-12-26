```text
VERDICT: GO — Whether signed interactions improve held-out generation quality over additive allocation at identical per-token peak bytes remains unmeasured (size unknown).

The proposed decisions
1. Estimate signed next-token loss changes for each state-head and KV-layer precision transition.
2. Square their sum before averaging, retaining cancellation and reinforcement. Validate interaction strength on separate texts.
3. Exclude head-width choices exhibiting self-amplifying recurrent error.
4. Search transition times and widths jointly, enforcing the byte cap throughout decoding.

Closest published work

CoCurve, July 2026, https://arxiv.org/pdf/2607.17568
§3, Eq. 4 and Appendix C. “We therefore choose among them using the measured teacher KL of each set.” Already combines signed Fisher-weighted responses, diagonal shrinkage, shared-budget search and held-out selection. Uses finite pruning responses and teacher KL. Table 7 reports +2.0 average accuracy points over diagonal selection at 20% pruning. The interaction methodology itself is substantially anticipated.

Joint KV-Cache and Recurrent-State Quantization, November 2026, https://arxiv.org/pdf/2611.38968
§7.1, Fig. 6. “The interaction is therefore real but small, about 3% of the joint loss at small scale”. KV4/S4 excess over additivity is +0.029 nats on 0.8B and −0.002 on 9B. Uniform widths leave heterogeneous exchanges unresolved. This is the strongest evidence against a large benefit.

GGA+PW, October 2026, https://arxiv.org/pdf/2610.39931
§4.2.2–3, Eqs. 8–11. “The sum of these head costs then forms the global allocation objective.” Uses recurrent writeback gradients and global dynamic programming. Omits cross-head and KV interactions.

When Dynamic Scaling Fails, October 2026, https://arxiv.org/pdf/2610.15139
§5, Fig. 2b. “Yoking eliminates the numerical explosion”. Mean state norm falls from approximately 35,000 to 21, yet excess NLL remains 3.57 nats. Establishes feedback causally without validating a head-width exclusion rule.

PM-KVQ, May 2025, https://arxiv.org/pdf/2505.18610
§§3.1–3.2. “Specifically, we use powers of two for quantization bit-widths, gradually decreasing them in the order of 16, 8, 4, and 2 bits.” Already lowers KV precision as memory fills, using blockwise integer allocation.

Need and decisive comparison

Hybrid serving operators face a genuine tradeoff. Joint quantization Table 1 reports Qwen3.5-4B GSM8K accuracy 0.555 versus 0.600 at 32% modeled memory, excluding feedback storage. This gap cannot be attributed to additive pricing.

Compare GGA+PW combined with PM-KVQ and MultiAlloc against identical schedule search with zero, validated and full interaction weights. Include direct calibration-loss search and count buffers, scales and conversion peaks. First measure held-out schedule-ranking regret and free-running accuracy at matched bytes.

ID audit — full texts above plus MultiAlloc opened. Remaining IDs below are listing-only unless indicated. OpenReview Ha1JYBbjAn blocked by browser verification.

arXiv:2611.38968 | part | Joint memory split and measured interaction, uniform widths.
arXiv:2611.01864 | part | Temporal error cross terms and scale feedback.
arXiv:2612.28739 | part | Head-specific state ranks from retained energy.
arXiv:2611.35589 | part | Block-diagonal Fisher allocation.
arXiv:2610.25431 | part | Whole-configuration KV search under retention budgets.
arXiv:2502.04420 | part | Layerwise KV precision search.
arXiv:2609.37988 | part | Learned context-dependent cache choices.
NeurIPS2026-LCFM-173810 | part | Feedback mechanism, duplicate study.
arXiv:2610.15139 | part | Causal scale feedback intervention.
arXiv:2609.25916 | part | Curvature allocation with cross-layer loss refinement.
rStation:kv_cache_pareto_frontier/1 | part | Mixed-width KV pages on hybrid models.
arXiv:2509.08315 | part | Evolutionary KV allocation.
rStation:kv_cache_pareto_frontier/9 | different | Measures crossover costs without allocation.
arXiv:2610.16020 | different | Compensates inherited errors directly.
arXiv:2607.23047 | part | Adaptive mixed-width allocation.
arXiv:2610.19605 | part | Mixed key precision.
arXiv:2611.28318 | part | Equal-byte weight selection.
arXiv:2609.07966 | part | Prompt-conditioned compression under peak constraints.
NeurIPS2026-156960 | part | First-order decision perturbations.
arXiv:2603.08727 | part | Limited-memory KV management.
OpenReview:34VlQmtqkM | part | Composes perturbations to predict configuration accuracy.
arXiv:2510.08525 | part | Learned headwise KV compression.
arXiv:2611.12127 | part | Recurrent rounding affects generation length.
arXiv:2609.02029 | part | Hybrid per-head KV residency.
arXiv:2607.00908 | part | Additive task-sensitive allocation.
arXiv:2611.07552 | part | Headwise recurrent projection.
arXiv:2612.29580 | part | Selectively protects slow recurrent heads.
arXiv:2605.18475 | part | Global precision budgeting.
arXiv:2609.24298 | part | KV bit-rank optimization.
arXiv:2505.18610v2 | part | Progressive KV precision reduction.
arXiv:2512.01953 | part | Joint weight-cache systems frontier.
2026.findings-acl.201 | part | Hybrid KV eviction and quantization.
arXiv:2610.15709 | different | Preserves writes through rounding changes.
NeurIPS2026:173810 | part | Feedback mechanism, duplicate study.
arXiv:2501.19392 | part | Adaptive KV quantization.
arXiv:2604.13440 | part | Distributional quantization distortion.
arXiv:2612.21564 | part | Residual-code precision allocation.
arXiv:2611.07217 | part | Tilewise precision allocation.
arXiv:2609.01587 | part | Global versus local precision restoration.
arXiv:2611.29497 | part | Constant-budget KV utility selection.
arXiv:2608.30564 | part | Model-level selection captures block coupling.
OpenReview:b47jrUdTcU | part | Temporal KV compression in hybrids.
arXiv:2608.07855 | part | Lifecycle-dependent KV compression.
arXiv:2605.08317 | part | Rate-distortion KV eviction and precision.
arXiv:2609.33923 | part | Sensitivity-based mixed precision.
OpenReview:Ha1JYBbjAn | part | Per-head KV interactions and scale timing, inaccessible.
arXiv:2610.29545 | part | Periodic state encoding.
arXiv:2610.11245 | different | Changes read precision while retaining storage.
arXiv:2611.10096 | part | Coordinated KV precision across agents.
arXiv:2608.23599 | part | Graded KV rate-distortion allocation.
OpenReview:aqq2yGKhmU | part | Direction-sensitive hybrid perturbation.
arXiv:2608.28911 | part | Semantic KV precision selection.
arXiv:2506.08018 | part | Gradient-based KV layer allocation.
arXiv:2510.01290 | part | Thought-dependent cache compression.
arXiv:2609.38169 | part | Propagated state error and head allocation.
arXiv:2410.14649 | part | End-to-end evolutionary compression search.
arXiv:2609.38166 | part | Periodic recurrent requantization.
arXiv:2610.22130 | part | Residual perturbation alignment for eviction.
ACL:2026.findings-acl.201 | part | Duplicate hybrid KV compression study.
arXiv:2610.18642 | part | Full text §§3–4 and Appendix B, static layer/token KV allocation.
OpenReview:yjr2jX41qO | part | Mixed precision across KV channels.
arXiv:2609.30950 | part | Gramian-weighted recurrent readout error.
2026.eacl-industry.9 | part | Peak-memory systems frontier.
arXiv:2505.18610 | part | Progressive KV schedule, duplicate study.
arXiv:2610.39931 | part | Additive state-head gradient allocation.
arXiv:2610.36617 | part | State rank allocation.
arXiv:2610.06479 | part | Future-logit KL pricing for eviction.
arXiv:2608.27513 | part | Decay-based recurrent mixed precision.
arXiv:2612.22714 | part | Query-weighted KV precision.
Choi:WarpQuant | part | Output-Fisher sensitivity.
release:WarpQuant | part | Duplicate Fisher sensitivity method.
arXiv:1811.08886 | part | Hardware-constrained mixed-precision search.
arXiv:2612.18060 | part | Runtime KV precision reclamation.
arXiv:2611.26322 | part | Signed first-order goal-error estimation.
arXiv:2611.34051 | different | Recurrent instability without quantization allocation.
arXiv:2609.39185 | different | Alters rounding noise directly.
arXiv:2607.17568 | part | Signed Gram pricing and held-out interaction selection.
arXiv:2612.14202 | part | Runtime mixed-precision KV execution.
arXiv:2606.24033 | part | Position-aware KV bit allocation.
arXiv:2612.17776 | part | Joint hybrid cache residency scheduling.
doi:10.18653/v1/2026.eacl-industry.9 | part | Duplicate systems frontier.
ACL:2026.eacl-industry.9 | part | Duplicate systems frontier.
arXiv:2608.04074 | part | Query-guided KV bit spending.
arXiv:2512.19206 | part | Query-aware mixed KV precision.
arXiv:2609.04490 | part | Recurrent writeback error accumulation.
arXiv:2605.06675 | part | Separable rate-distortion KV allocation.
```