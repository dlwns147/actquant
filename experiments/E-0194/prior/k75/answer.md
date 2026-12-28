# Codex: GO
```
VERDICT: GO
Whether committing state heads early and buying back precision at </think> improves naturally completed correct answers under equal peak memory remains open. Size unknown.

The decision sequence
1. Estimate headwise damage per byte by replay. Solve the terminal joint state/KV allocation.
2. Apply terminal two-bit state assignments immediately. Delay KV demotions until capacity binds.
3. Observe </think>, estimate remaining answer length, and solve again. Exchange KV bytes for higher precision on subsequent recurrent writes.

Closest full texts

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§4.5, Eq. 14: “We answer it by measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”.
Already formulates the joint budget and length dependence. Uses uniform width pairs without intra-generation reassignment.

GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
§5, p.9: “each combination uses the frozen precision configuration at its corresponding nominal budget.”
Already optimizes headwise state widths globally. Table 1 gives 69.83 versus STEP+PW’s 63.67 on 4B. No KV exchange.

PM-KVQ, May 2025
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”.
§3.4 precomputes terminal block widths. This anticipates nearly all the KV timing rule. No recurrent allocation.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
Appendix A, p.11: “The resulting allocation policy is then fixed and applied throughout inference for that workload.”
Table 1 beats PM-KVQ 46.35 to 44.95 at 423 MB. Jointly budgets precision and token preservation within KV.

Cannot Forget, Cannot Stop, December 2026
https://arxiv.org/pdf/2612.29580
Appendix C, Table 10: “Responses truncated after closing thinking change by less than 1 point on every model.”
The strongest contrary evidence. On Qwen3.5-4B, BF16 adds 19.2 percentage points of truncation while thinking. Table 1 shows protecting slow heads from the outset removes 88% of excess hits on 9B.

Need and first measurement

Hybrid reasoning deployments face a real allocation problem. Existing work protects sensitive recurrent heads early and progressively compresses KV. A late promotion cannot recover discarded state information or rescue trajectories that never close thinking.

Compare against a tuned static joint split combining GGA+PW with progressive PM-KVQ and separately MultiAlloc. Also ablate the proposed controller’s boundary change alone. Branch identical prefixes at natural </think>, measure paired completion accuracy and actual packed peak, and report the unconditional gain including nonclosers. The published BF16 evidence makes this the first experiment.

IDs — full texts above, remaining entries listing-only unless indicated

arXiv:2611.38968 | part | joint budget, static grid
arXiv:2610.39931 | part | frozen global head allocation and recent writes
arXiv:2505.18610 | part | terminal KV plan and pressure-triggered reduction
arXiv:2505.18610v2 | part | same PM-KVQ method
arXiv:2610.18642 | part | offline KV precision and preservation allocation
arXiv:2612.29580 | part | selective state protection and termination decomposition
arXiv:2608.27513 | part | decay-ranked recurrent precision
arXiv:2609.38169 | part | propagated recurrent write damage
arXiv:2609.30950 | part | recurrent readout damage weighting
arXiv:2611.07552 | part | calibrated state rank allocation
arXiv:2612.28739 | part | fixed head ranks with online basis updates
arXiv:2612.12939 | part | horizon-sensitive state pruning
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2608.30386 | part | decay horizon for checkpoint compression
arXiv:2612.07603 | part | precision changes at activation, not thinking closure
arXiv:2611.12127 | part | state precision alters stopping
arXiv:2611.40077 | different | adjusts forgetting instead of widths
arXiv:2611.37751 | part | protects termination-sensitive experts before closure
arXiv:2609.03633 | different | injected closure reliability
arXiv:2607.05316 | part | predicts remaining output length
arXiv:2607.16892 | part | distribution-based memory reservation
arXiv:2607.16184 | part | runtime weight/KV exchange
arXiv:2510.01290 | part | thought-conditioned KV precision and eviction, HTML introduction verified, PDF inaccessible
arXiv:2608.07855 | part | commit-triggered KV reassessment
arXiv:2603.08727 | part | pressure-driven KV demotion and eviction
arXiv:2611.29497 | part | utility-based actions at capacity
arXiv:2612.18060 | part | pressure-driven physical bit reclamation
arXiv:2612.14202 | part | serving infrastructure for mixed KV policies
arXiv:2609.33536 | part | pressure-dependent KV fidelity
arXiv:2608.23599 | part | one-way distortion-priced page demotion
arXiv:2605.08317 | part | joint KV eviction/bit allocation, methods inspected
arXiv:2605.06675 | part | rate-distortion KV allocation
arXiv:2609.24298 | part | calibrated KV bit/rank optimization
arXiv:2502.04420 | part | sensitivity-based layerwise KV widths
arXiv:2506.08018 | part | gradient-based KV layer allocation
arXiv:2512.19206 | part | query-aware channel precision
arXiv:2610.19605 | part | calibrated mixed key widths
arXiv:2612.22714 | part | query-calibrated KV allocation
arXiv:2611.10096 | part | coordinated KV precision across agents
arXiv:2609.02029 | part | calibrated KV head budgets with native recurrence
OpenReview:Ha1JYBbjAn | part | head precision sensitivity depends on scaling
arXiv:2609.37988 | part | learned context-conditioned cache choices
arXiv:2609.07966 | part | admission-time configuration selection
arXiv:2610.25431 | part | offline cache slot optimization
arXiv:2610.05685 | part | decode-time precision/count tradeoff
arXiv:2610.11245 | different | varies fetched precision while retaining bits
arXiv:2610.14754 | different | recurrent signals guide KV eviction
arXiv:2610.14754v2 | different | recurrent state remains uncompressed
arXiv:2609.27470 | different | state guides video KV eviction
arXiv:2611.14418 | part | uncertainty-triggered weight promotion
arXiv:2605.20315 | part | precision change at prefill/decode boundary
arXiv:2605.18475 | part | reusable global weight allocation preferences
arXiv:2611.35589 | part | Fisher-weighted knapsack for weights
arXiv:2609.01587 | different | static weight restoration
arXiv:2512.01953 | part | model/KV compression frontier
2026.eacl-industry.9 | part | same model/KV frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | same model/KV frontier
ACL:2026.eacl-industry.9 | part | same model/KV frontier
OpenReview:b6qQmQ2F13 | part | memory allocation across weights and reasoning compute
rStation:kv_cache_pareto_frontier/1 | part | upgrades selected KV pages from retained host copy
rStation:kv_cache_pareto_frontier/4 | different | adaptive reads with fixed residency
rStation:kv_cache_pareto_frontier/8 | different | BF16 recurrent baseline
rStation:kv_cache_pareto_frontier/9 | different | recurrent crossover cost measurement
arXiv:2402.02750 | different | fixed KV codec and residual window
arXiv:2607.28495 | different | prefix replay isolates inherited cache damage
arXiv:2612.15740 | part | temporary early precision changes later generation
```

# Claude: GO
```
VERDICT: GO — nobody has measured what a fixed plan loses against re-solving the joint state/KV prices at the model's own </think>. Size unknown, so the first measurement is accuracy at one cap: static joint plan vs. the same plan re-solved at </think>, per length class.

Closest works (full text opened unless marked):
- PM-KVQ, arXiv 2505.18610 (v2 2026-07), §3: KV starts at 16 bit and is lowered "once the memory resource is fully occupied", 16→8→4→2, with block widths from an integer program over Taylor sensitivity. Shares: lower KV only when memory is full, budgeted allocation. Differs: no recurrent state; one policy for thinking and answer (no phase step).
- arXiv 2611.38968 (2026-11): "Given a total memory budget B ... for the two caches"; it grids uniform width pairs and finds T*=768 on Qwen3.5-4B. GSM8K with error feedback: state 8 bit .600, 4 bit .345. Shares: one joint cap over state and KV. Differs: whole-memory widths, no per-head plan, fixed widths over time.
- ThinKV, arXiv 2510.01290 (2025-10, ICLR 2026), §3.2.2: "We assign R, E, and T thought tokens to 8-, 4-, and 2-bit precision". Shares: precision tied to reasoning structure. Differs: KV only; width fixed when a token is written; no answer-phase step.
- Crystal-KV, arXiv 2601.16986 (2026-01): keeps think-stage entries the answer will use; its allocation "is periodically triggered", not at </think>. Eviction only, KV only.
- GGA+PW, arXiv 2610.39931: per-head state widths by DP (seen only in a search listing this session).

Ids from the files:
2611.38968 part (joint cap; no per-head plan, no re-solve) | 2505.18610v2 part (KV lowered when memory is full; no state, no phase) | 2612.29580 different (cause: bf16 state lowers log p(</think>); no allocation) | 2611.12127 different (16-bit state from token 0) | 2611.37751 RTAQ part (pins MoE experts active just before </think>; weights, not memory) | 2603.08727 ARKV part (cap with BF16/FP8/evict per token; no state, no phase) | 2609.07966 MetaKV part (one configuration chosen at admission; no re-selection mid-generation) | 2612.18060 Downshift part (dynamic KV precision driven by load) | 2607.16184 PagedWeight different (weights vs KV) | 2603.10335, 2607.05316 different (predict length; no memory plan) | 2609.03633 different (exit-token attention) | 2609.02029, 2611.29497, 2510.10964 different (KV-only budgets) | 2610.15709, 2610.15139, 2609.25916 different (state codec, scalar knapsack proxies) | sglang#51531, 2604.12374, 2606.15007 different (16-bit state rounding).

Is the need real: yes. 2611.38968 shows 4- vs 8-bit state is worth .26 GSM8K accuracy, and sglang#51531 shows state precision moves cut-offs (285 vs 370 per 1,000). Today, practice fixes the state at FP16/FP32 or one width and compresses KV progressively (PM-KVQ). Nobody re-plans at </think>.

Strongest baseline to beat: PM-KVQ for KV plus GGA+PW's per-head state DP, solved once at the same cap. That is arm N+G combined, which question.md lacks as a single arm. Without it, a gain cannot be credited to the </think> re-solve.

Settings:
- PM-KVQ widths: paper 16>8>4>2, ours 4>3>2 (inherited from the user); its positional calibration is dropped, size of that effect not isolated in the paper.
- 2611.38968 error feedback: 4-bit state .045→.345 with it; leaving it out could flip arm S. Inherited.
- ThinKV: R4E4T2 per thought type; it ranks above PM-KVQ at k=1024 (AIME) but is not an arm.
- Sampling: 2611.38968 also uses temperature 1, one seed (inherited).
- Others (AWQ W4, KIVI g128 + Hadamard, 128-token exact window, natural-end metric): no published work found that sets them otherwise.

Seen only in a listing: GGA+PW 2610.39931, HyQuant, LeapQuant, DynTS. 2611.38968's PDF would not parse; I read its HTML version.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610) · [2611.38968](https://arxiv.org/html/2611.38968) · [ThinKV](https://arxiv.org/html/2510.01290v1) · [Crystal-KV](https://arxiv.org/html/2601.16986v1) · [GGA+PW](https://arxiv.org/pdf/2610.39931) · [DynTS](https://arxiv.org/pdf/2601.18383) · [HyQuant](https://arxiv.org/pdf/2608.27875) · [LeapQuant](https://arxiv.org/pdf/2609.38166)

