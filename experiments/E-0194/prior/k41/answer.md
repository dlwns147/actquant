# Codex: GO
```text
VERDICT: GO — Whether scheduling precision reductions jointly across live recurrent state and growing KV improves generated-answer accuracy over the best fixed state allocation plus adaptive KV at identical peak bytes remains open, size unknown.

Decision chain
1. Measure squared loss gradients, actual codec residual trajectories after each candidate switch, head retention and output-length survival.
2. Estimate remaining cumulative loss for each head-group or KV-block switch, preserving retention across widths.
3. Choose switch times jointly by dualizing every token’s capacity constraint. Recover and verify a feasible discrete schedule.
4. Execute during generation and measure answer quality under the physical cap.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), 2026-11, §2, p.3: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Solves the shared split. §8 recommends changing priorities with context length, without optimizing switch times.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, §4.2.3: “deployment directly uses the frozen pivot set and bit-width table, without backpropagation.” Eq.8 already weights measured residuals by squared adjoints. Calibration snapshots replace post-switch trajectories.

[Geodesia-KV](https://arxiv.org/pdf/2608.23599), 2026-08, Eq.3: “By relaxing this constraint using a Lagrange multiplier λ, the optimization is then decoupled into per-block decisions.” Already combines irreversible block demotion and dual allocation. One KV budget and attention-weighted distortion replace the joint future schedule.

[Downshift](https://arxiv.org/pdf/2612.18060), 2026-12, §5.2: “Downshift demotes layers in the order of an offline damage profile.” Runtime pressure triggers reclamation. At equal reclaimed bytes, profiled ordering adds 37–79% less KL than random ordering. No recurrent-state decision.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), 2026-12, Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads removes 88% of excess budget hits on Qwen3.5-9B. Precision itself changes survival, challenging a fixed survival curve.

Need and decisive experiment

Hybrid serving operators already face this tradeoff. Joint §6.6 reports 99.5% versus 48.5% generation-cap hits for six-bit state versus bf16. That establishes the stakes, not the scheduling benefit.

Compare against a tuned envelope of GGA+PW or protected slow heads with Geodesia-KV, Downshift and PM-KVQ, plus Joint’s error-feedback configurations. Charge residuals, queues, scales and conversion workspace. Measure paired long-generation accuracy and cap hits, verify every token’s peak, and ablate survival weighting and switch timing separately.

ID audit
Full texts opened
arXiv:2611.38968 | part | shared split, uniform widths
arXiv:2610.39931 | part | squared-gradient codec cost, frozen allocation
arXiv:2608.23599 | part | monotonic KV demotion, single-budget dual
arXiv:2612.18060 | part | pressure-triggered KV demotion
arXiv:2612.29580 | part | retention and termination, fixed protection
arXiv:2505.18610 | part | progressive KV shrinking at capacity
arXiv:2505.18610v2 | part | revised block allocation and progressive shrinking
arXiv:2610.18642 | part | static joint layer/token KV policy
arXiv:2608.27513 | part | decay-aware state precision
arXiv:2609.38169 | part | propagated state distortion and lifetime

Listing or supplied notes only
arXiv:2611.35589 | part | Fisher times measured weight distortion
arXiv:2610.25431 | part | fixed decoder-layer cache budgets
arXiv:2612.28739 | part | online state rank compression
rStation:kv_cache_pareto_frontier/1 | part | selective high-bit KV pages
arXiv:2610.15709 | part | update-preserving state codec
arXiv:2611.28318 | different | equal-byte weight selection
arXiv:2611.07217 | different | tile precision for weights
arXiv:2609.07966 | part | prompt-conditioned cache configuration
arXiv:2509.08315 | part | evolutionary KV allocation
arXiv:2611.07552 | part | heterogeneous recurrent ranks
arXiv:2609.32663 | part | distance-dependent head residency
arXiv:2610.19605 | part | key precision by pair norm
arXiv:2612.16389 | part | streaming KV formats
arXiv:2611.01864 | part | correlated state rounding errors
rStation:kv_cache_pareto_frontier/9 | different | recurrent cost crossover
arXiv:2609.02029 | part | budgeted hybrid KV residency
arXiv:2612.07603 | part | active versus resting state precision
arXiv:2609.24298 | part | static KV bit-rank allocation
arXiv:2512.01953 | part | model/cache budget frontier
arXiv:2612.21564 | part | residual KV bit allocation
NeurIPS2026-LCFM-173810 | part | scale-dependent state error growth
NeurIPS2026:173810 | part | same scale feedback mechanism
OpenReview:Ha1JYBbjAn | part | head precision and scale timing
arXiv:2610.11245 | different | fetched precision, retained bits unchanged
OpenReview:34VlQmtqkM | part | composable compression damage estimate
arXiv:2609.37988 | part | learned contextual KV policy
arXiv:2610.24499 | different | delayed prefill eviction
arXiv:2609.33923 | different | static weight sensitivity
arXiv:2608.30310 | different | prefix replay
OpenReview:b47jrUdTcU | part | recurrent signals guide KV retention
arXiv:2611.12127 | part | state precision changes output length
arXiv:2610.15139 | part | recursive codec error amplification
arXiv:2603.08727 | part | online KV actions under cap
arXiv:2610.29545 | part | periodic state re-encoding
arXiv:2510.08525 | part | learned head cache allocation
arXiv:2611.37751 | part | termination-aware weight precision
arXiv:2608.07855 | part | event-conditioned page compression
arXiv:2502.04420 | part | static sensitivity-based KV bits
2026.findings-acl.201 | part | joint KV quantization and eviction
acl:2026.findings-acl.201 | part | same KV intervention
ACL:2026.findings-acl.201 | part | same KV intervention
Choi:WarpQuant | part | output Fisher for weights
release:WarpQuant | part | same Fisher implementation
arXiv:2610.14754v2 | part | recurrence predicts KV eviction
2026.eacl-industry.9 | part | joint model/cache frontier
ACL:2026.eacl-industry.9 | part | same systems frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | same systems frontier
arXiv:2605.18475 | part | global static bit allocation
arXiv:2607.05316 | part | remaining-length prediction
arXiv:2605.23200 | part | adaptive decode retention
arXiv:2612.16206 | different | prefix residency scheduling
arXiv:2608.30386 | part | decay-aware checkpoint compression
arXiv:2609.33536 | part | runtime KV fidelity changes
arXiv:2610.36617 | part | spectral recurrent rank allocation
arXiv:2612.22714 | part | query-weighted KV distortion
arXiv:2501.19392 | different | predictive KV codec
arXiv:2607.16892 | part | length uncertainty for reservations
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2510.01290 | part | thought-conditioned KV precision
arXiv:2610.03007 | part | future eviction damage
OpenReview:yjr2jX41qO | part | channel-level cache precision
arXiv:2611.29497 | part | constant-cap online KV actions
arXiv:2608.28911 | part | semantic KV bit selection
arXiv:2605.08317 | part | joint eviction and KV rate allocation
arXiv:2608.05326 | part | recoverable KV eviction
arXiv:2601.07891 | part | learned adaptive KV pruning
arXiv:2506.08018 | part | gradient-based KV layer allocation
OpenReview:aqq2yGKhmU | part | hybrid transition-aware quantization
arXiv:2606.03928 | part | stochastic KV eviction
arXiv:2610.05685 | part | decode precision-count exchange
arXiv:2610.39418 | part | low-precision recurrence invariances
arXiv:2609.38166 | part | periodic buffered state quantization
arXiv:2609.30950 | part | Gramian-weighted state distortion
arXiv:2510.00636 | part | predicted future attention
arXiv:2609.33477 | different | suffix replay for prefix reuse
arXiv:2607.16184 | different | dynamic expert weight precision
arXiv:2610.22130 | part | estimated KV eviction perturbation
arXiv:2605.03562 | part | model-visible cache distortion
arXiv:2609.04098 | part | recurrent quantization robustness
arXiv:2606.03458 | part | accumulating KV error
arXiv:2611.14418 | different | per-step weight escalation
arXiv:2610.07643 | part | Monte Carlo eviction scoring
arXiv:2612.12939 | part | memory-corrected finite-window Fisher
arXiv:2402.02750 | part | recent high-precision KV window
arXiv:2609.39185 | part | recurrent rounding codec
arXiv:2608.14191 | part | KV transform coding
arXiv:2612.17776 | different | hybrid prefix reuse optimization
arXiv:2612.02307 | part | adaptive recurrent residual
arXiv:2612.14202 | part | mixed-precision KV policy execution
arXiv:2611.40077 | part | recurrence alters generation length
arXiv:2609.04490 | part | recurrent writeback damage
arXiv:2610.06479 | part | behavioral KV distortion
arXiv:2608.04074 | part | query-aware KV coding
arXiv:2609.01587 | different | global weight restoration
arXiv:2606.08635 | different | KV transfer precision
arXiv:2611.26153 | different | hybrid state migration
arXiv:2512.19206 | part | query-aware KV precision
arXiv:2611.28171 | part | attention-error adaptive KV
arXiv:2611.36893 | part | recurrent state-change compression
arXiv:2611.14246 | part | online recurrent rank reduction
arXiv:2606.24033 | part | separable rotary-key bit allocation
arXiv:2610.41508 | different | hierarchical prefix storage
arXiv:2605.06675 | part | static rate-distortion KV allocation
arXiv:2609.36526 | part | counterfactual future compression effects

No selected full-text opening failed.
```

# Claude: GO
```
VERDICT: GO — Nobody has measured whether choosing a separate switch time for each recurrent-state head group and KV block, weighted by the chance generation is still running, beats lowering the bits when memory fills (PM-KVQ style) on a hybrid at matched peak memory. Size unknown; that comparison is the first measurement.

Closest works (full text opened)
- PM-KVQ, arXiv 2505.18610 (2025-05, ICLR'26), https://arxiv.org/html/2505.18610v1. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2 bits." §3.2 Eq.5: sensitivity = L1 of gradient ⊙ quantization error, then an integer program under a total budget (CVXPY). Shares: lowering bits over time, gradient-times-codec-error score, memory cap. Differs: the switch time is forced by the fill, not chosen. Units are transformer blocks, not heads. No recurrent state, no stopping probability, no error growth after the switch. AIME24 7B 2-bit: 40.2 vs KIVI 32.1.
- Geodesia-KV, arXiv 2608.23599 (2026-08), HTML. §3.2: "Once a block exits the recent window… its assigned precision becomes immutable". Eq.3: minimize Σ m_b·e_b(L_b) s.t. Σβ_b ≤ B, decoupled by a Lagrange multiplier per KV head. Differs: weight = attention mass, not gradient. Switch time = fixed window. The budget is an aggregate only, not checked at every token. No remaining-length term. Gain over KIVI-4 is 0.04% PPL.
- RDKV, arXiv 2605.08317 (2026-05), HTML first 100k chars. §3.1: "Lagrangian relaxation decouples this into independent per-coordinate table lookups". Allocation is "applied once after the prefilling stage"; streaming re-budgeting is listed as future work. Differs: static, attention-weighted, KV only.
- Joint KV/state quantization, arXiv 2611.38968 (2026-11). §2: "uniform group quantization within each memory". The joint problem (Eq.14) is solved by a grid search. Differs: one static width per memory, no heads, no time. KV4+S8 reaches 40% of bf16 memory at ΔNLL +0.003.

Ids from the files
2505.18610 part (who picks the switch time; units) · 2608.23599(web) part (attention-mass score; fixed window) · 2605.08317(web) part (static) · 2611.38968 part (uniform, static) · 2611.35589 part (static weights) · 2610.25431 part (static eviction) · 2509.08315 part (static) · 2612.28739 part (static head rank by retained energy) · 2611.07552 part (static ranks) · 2612.29580 part (protects slow heads by decay; static, 16-bit) · 2609.32663 part (distance schedule, eviction) · 2612.18060 part (lowers bits on memory pressure; abstract only) · 2603.08727 part (demotes by importance) · 2609.24298 part (static) · 2609.02029 part (static per-head windows) · 2611.37751 part (Fisher knapsack, weights) · 2612.12939 part (memory-length Fisher, pruning) · NeurIPS2026-LCFM-173810 part (learned allocation collapses) · 2610.19605 part · 2609.07966 part (one choice at admission) · rStation/1 part · 2610.15709 different · 2610.15139 different · 2607.16184 different.

Is the need real
Yes. Hybrid serving at a memory cap keeps state at bf16/fp32 with uniform FP8 KV, or static widths (2611.38968). Dense long-CoT has PM-KVQ. 2612.29580 (on-file note only) shows heads differ: keeping the slowest 10% of heads in fp32 removed 88% of excess budget hits. So a per-head retention law matters, but it has only been tested at 16 bits and statically.

Strongest comparator
PM-KVQ's fill-triggered 16→8→4→2 schedule with gradient⊙error integer-program allocation, extended per head and to the state. Also a static per-head allocation that protects slow-decay heads, at matched measured peak memory.

Seen only in listings / not opened
- Not opened: the PDF links for Geodesia and RDKV (I used their HTML pages); Downshift beyond its abstract; the NeurIPS'26 "token–head KV lifetime prediction" entry (listing only, evaluation described as planned).
- Not opened, on-file notes only: 2612.29580, 2612.28739, 2611.07552.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v1) · [Geodesia-KV](https://arxiv.org/html/2608.23599v1) · [RDKV](https://arxiv.org/html/2605.08317v1) · [Joint KV/state](https://arxiv.org/html/2611.38968) · [Downshift](https://arxiv.org/abs/2612.18060) · [Lifetime prediction listing](https://neurips.cc/virtual/2026/179466)

