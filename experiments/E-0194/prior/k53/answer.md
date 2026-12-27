# Codex: GO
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

# Claude: GO
```
VERDICT: GO. Nobody has measured how much the one per-head queue over both memories, scored against the tokens still expected, gains over the best practice of today. That practice is GGA-cost state widths, per-head gradient-weighted KV widths, and a one-dimensional grid over how the bytes split between the two memories. Size unknown, so measuring it is the first step. The one related number: correcting only the horizon of a state-head Fisher raised RULER-16K from 63.3 to 67.6 (arXiv:2612.12939 Table 3).

Closest works (all full text read as HTML unless marked)
- arXiv:2610.39931 (GGA+PW, 2026-10). §4.2.1 Eq. 6 carries the state gradient backward with G_{t-1}=A_t^T J_t. Eq. 8 sets C_{u,b}=(1/2N)Σ‖G⊙ΔS^(b)‖². This is the "error carried by decay and overwrite over remaining writes" step, in second-order diagonal form. It differs on three steps. The horizon is "the calibration segment", with nothing at runtime. App. B.5 excludes "full-attention KV caches" from the budget. Costs are normalised by the median cost, not per byte.
- arXiv:2611.38968 (Joint KV/state quantization, 2026-11). §4.5: "measuring L on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier". §2: "uniform group quantization within each memory". The errors add almost exactly: 4-bit KV costs ≤0.03 nats, 4-bit state 0.3–1.8 nats. So the split works per memory. It differs in having no per-head scores and no common score.
- arXiv:2605.06675 (RateQuant, 2026-05). §3.2: the weight is E‖∂L/∂K_{l,h,t}‖². Eq. 2 is reverse water-filling. This is the "KV error stays as stored and is read again" step. It covers KV only: dense models, a fixed offline table, and §5 leaves dynamic allocation open.
- arXiv:2612.12939 (Corrected Fisher, 2026-12). Eq. 8 corrects each head's Fisher for memory length against the calibration window (τ_h=1/(1−ᾱ_h)). The KV cache is outside its budget: "we prune only the GDN layers".
- arXiv:2608.27513 (DAMP, 2026-08). Eq. 15: e·(1+Σ_{j≤256}Π a²). That is a decay-retention weight with no gradient, on state channels only.
- arXiv:2609.38169 (STEPQuant). Eq. 7 lifetime times distortion, per head under a budget. "We focus on quantizing persistent recurrent states". The PDF would not open; the HTML did.

Ids from the files
- NeurIPS2026-LCFM-173810 / 2610.15139: part. Allocation per layer; at 32K it is worth no more than dropping the state.
- 2611.38968: part. Joint split, uniform within each memory.
- 2611.35589: part. Fisher knapsack, weights only.
- 2612.12939: part. Horizon-corrected Fisher, state only.
- 2610.39931 (web, not on file): part. Adjoint cost, no KV.
- Ha1JYBbjAn: part. Per-head KV only.
- 2605.08317 RDKV, 2609.24298 KV-COBRA: part. KV-only rate-distortion.
- 2609.25916 CASA, 2607.17568 CoCurve: part. Curvature knapsack for weights or pruning.
- 2610.15709, 2612.28739, 2611.07552, 2610.36617, 2602.04852: different. State codecs or ranks, no shared budget.
- 2608.30386 DASC: part. Decay horizon is a heuristic (seen only in a listing).
- 2609.04098, 2611.01864: different. Error mechanism only.
- 2603.08727 ARKV, 2609.02029 HeadWiseKV, 2612.21564 LoopDelta: different. KV only, or state left native.
- 1901.06588: different. Accumulation without decay.

Is the need real? Yes. Hybrid serving with a hard memory cap meets it. Today people keep the state at bf16/fp32 or use GGA/STEP on the state alone, run KV at K4/FP8, and pick the split by grid (2611.38968). No paper I opened allocates per head across both memories.

Baseline a plan must beat at matched packed peak: GGA(+PW) state widths, plus RateQuant-style per-head KV widths, plus the best point of a 1-D (b_kv,b_s) grid. Add one offline variant with the horizon corrected per 2612.12939. Because the errors add, a separable grid may already reach the single-multiplier optimum. The new queue has to win on the runtime-horizon step or the head-level step, not on the absence of an exchange rate.

Seen only in a search listing: GateSight, PrefixChain, the attribution of GGA to Huang et al.
```

