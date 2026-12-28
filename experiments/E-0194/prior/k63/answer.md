# Codex: GO
```text
VERDICT: GO — Whether immediately taking beneficial state cuts beats waiting for memory pressure, then allocating across both memories by signed answer gain per byte, remains unmeasured. Size unknown.

Decision sequence
1. Branch from identical prefixes on answerable synthetic problems. Randomize head-width reductions and estimate marginal changes in correct, naturally completed answers before cutoff.
2. Apply beneficial cuts immediately.
3. At saturation, rank remaining state and KV cuts together by marginal value per byte released.
4. Test whether altered forgetting explains the signed effects.

Closest full texts

[Shapley mixed-precision quantization](https://arxiv.org/pdf/2508.03002), 2025-08, §4.2: “the final precision policy is derived by selecting the bit-width with the largest contribution on each edge.” Monte Carlo coalition accuracy already values bit choices. Static supernet selection ends before step 2.

[Shapley Head Pruning](https://arxiv.org/pdf/2210.05709), 2022-10, §3.3: “We then remove all attention heads for which this upper bound is negative”. Signed beneficial removal already exists, with uncertainty control. Classification heads are permanently removed.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, Appendix B.2: “Inference uses the frozen bit widths and pivots for each configuration.” Table 1 gives 69.83 versus STEP+PW 63.67 on 4B. Squared-gradient costs cannot directly reward beneficial cuts.

[Joint quantization](https://arxiv.org/pdf/2611.38968), 2026-11, §6.6: “the joint (KV4,S6) cell from 0.100 to 0.555”. Error feedback changes GSM8K substantially. Uniform grid allocation leaves step 3 open.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), 2026-07 revision, §3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. KV-only scheduling. Appendix Table 7 reports AIME24 40.21 versus KIVI4 39.38 at batch 32.

[Cannot Forget](https://arxiv.org/pdf/2612.29580), 2026-12, Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads removes 88% of excess budget hits. Narrowing can prevent forgetting, undermining step 4's assumed direction.

Need and comparison

Hybrid reasoning deployments genuinely lose answers to cutoff. Compare against GGA+PW combined with progressive KV allocation, a reoptimized joint grid, and the identical signed policy forced to wait. Measure paired held-out accuracy at equal observed peak bytes, including temporary buffers. Separate termination gains from answer changes.

Settings
Sampling inherited — Joint §5 uses 1/.95/20, one seed. Engine unverified.
Clip .5 and λ .05 inherited — no supporting ablation found.
PM-KVQ uses 16/8/4/2 and exact first token. Table 5 positional scaling ×4 adds 1.66 points at 2K calibration.
GGA uses 32 FP16 pivots. All-2-bit removes allocation freedom.
Joint feedback costs another 16 bits/state value (§6.2).
Other settings — matched effects unknown.

IDs below are listing-only unless quoted above. No attempted closest PDF failed.

rStation:kv_cache_pareto_frontier/1 | part | static KV page upgrades
rStation:kv_cache_pareto_frontier/9 | different | decode cost crossover
arXiv:2612.23920 | part | state-to-KV causal interventions
arXiv:2606.07560 | part | beneficial head ablation
arXiv:2612.28739 | part | state head rank selection
arXiv:2612.21548 | different | trained memory roles
arXiv:2608.07855 | part | paired page deletion
arXiv:2609.37988 | part | trained contextual precision selection
arXiv:2606.25519 | part | quantization-induced length
arXiv:2611.21946 | part | signed continuation outcomes
arXiv:2611.07552 | part | state rank allocation
OpenReview:b47jrUdTcU | different | KV retention
arXiv:2612.29580 | part | selective precision and stopping
arXiv:2611.38968 | part | joint uniform grid
arXiv:2606.02011v2 | part | loop rescue
arXiv:2609.24298 | part | KV bit-rank optimization
arXiv:2509.08315 | part | task-scored eviction search
OpenReview:Ha1JYBbjAn | part | per-head KV interactions
OpenReview:34VlQmtqkM | part | compositional accuracy prediction
arXiv:2611.28318 | part | equal-byte allocation search
NeurIPS2026:flips-not-random | part | signed answer flips
arXiv:2510.08525 | part | rollout-trained head retention
arXiv:2603.08727 | part | online KV budgeting
2026.findings-emnlp.2061 | part | recurrent control interventions
arXiv:2609.07966 | part | constrained correctness at admission
arXiv:2609.02029 | part | hybrid KV head residency
arXiv:2611.01864 | part | recurrent rounding accumulation
arXiv:2605.23200 | part | reasoning KV retention
arXiv:2610.15709 | part | preserving recurrent writes
arXiv:2610.15139 | part | scale-state feedback
arXiv:2611.12127 | part | state precision and cutoff
arXiv:2505.18610v2 | part | saturation-triggered KV cuts
arXiv:2610.25431 | part | task-scored cache search
arXiv:2101.08083 | different | unsigned event variance attribution
arXiv:2610.03007 | part | reasoning eviction decisions
arXiv:2605.05561 | part | bit-dependent stopping calibration
arXiv:2502.04420 | part | static KV sensitivity allocation
OpenReview:b6qQmQ2F13 | part | memory-optimal reasoning tradeoffs
arXiv:2609.01587 | part | marginal precision recovery
arXiv:2612.18060 | part | pressure-driven KV demotion
arXiv:2611.29497 | part | competing runtime KV actions
arXiv:2606.27510 | part | interacting intervention effects
arXiv:2605.18475 | part | global static bit allocation
arXiv:2609.33477 | different | prefix reconstruction by forgetting
HF:Jakevin/kev-d3-paper-v9.1 | part | equal-byte sensitivity allocation
arXiv:2606.03928 | part | stochastic KV eviction
arXiv:2611.14418 | part | uncertainty-triggered precision
arXiv:2606.00206 | part | correct answer before termination
arXiv:2608.30386 | part | decay-aware state compression
arXiv:2612.12635 | different | forced termination
arXiv:2612.12939 | part | memory-aware state pruning
arXiv:2610.07643 | part | sampled continuation scoring
arXiv:2612.20573 | part | recurrent-memory intervention
arXiv:2609.30950 | part | propagated state distortion
arXiv:2605.08317 | part | joint KV eviction and precision
arXiv:2611.37751 | part | termination-aware precision allocation
NeurIPS2026-151104 | part | beneficial quantization flips
arXiv:2611.40077 | part | deliberate faster forgetting
arXiv:2610.39931 | part | offline state head allocation
arXiv:2506.05345 | part | reasoning under cache budgets
arXiv:2612.02307 | part | compressed recurrent representation
arXiv:2610.29545 | part | periodic state rounding
arXiv:2609.27470 | part | recurrent-guided KV eviction
arXiv:2610.05685 | part | byte-matched KV tradeoffs
arXiv:2608.18578 | different | weight-induced interference
arXiv:2609.38169 | part | propagated readout error allocation
arXiv:2608.27513 | part | decay-based state precision
arXiv:2612.17776 | different | hybrid prefix scheduling
arXiv:2609.39185 | part | state rounding intervention
arXiv:2609.04490 | part | recurrent writeback damage
arXiv:1811.08886 | part | resource-constrained precision policy
arXiv:2609.36526 | part | paired free counterfactual continuations
arXiv:2611.26322 | part | signed goal-oriented errors
arXiv:2610.18642 | part | budget-specific KV precision
arXiv:2612.14202 | part | serving mixed KV policies
arXiv:2605.06675 | part | KV rate-distortion allocation
doi:10.1137/15M1048070 | different | variance decomposition
arXiv:2505.18610 | part | progressive KV precision
arXiv:2611.26153 | different | recurrent migration scheduling
arXiv:2011.01625 | part | interventional coalition attribution
arXiv:2612.12491 | part | answer-based early stopping
arXiv:2610.27393 | part | exact intervention calibration
arXiv:2606.09899 | part | nonlinear attribution corrections
```

# Claude: GO
```
VERDICT: GO — no published work values a cut of one state head's width by its signed effect on answer accuracy, or takes cuts with a positive value at once inside a joint state/KV byte queue. Size unknown, so the first measurement is how often a positive-value cut shows up in paired continuations, and how large it is, once kappa 2 is applied in both arms.

Closest works (full text opened unless marked):
- 2611.40077 Forget Faster (2026-11), §3: "For every recurrent head in every recurrent layer we set A_h ← A_h + ln κ". Table 1: 2B MATH-Dev 66.5→76.0 at κ=2, mostly from more traces finishing within the budget. Shared: faster forgetting can help the answer. Differs at step 2: one global decay edit at FP32, no precision change, no per-head value. Your κ2 step already takes this gain, so a positive-value cut must add to it.
- 2612.29580 Cannot Forget (2026-12), §4.3: "Keeping the slowest 10% in fp32 removes most of the degradation" (9B budget-hit excess +21.4→+2.6, 88% [77,99]). Shared: per-head precision affects whether the answer ends. Opposite sign: rounding to nearest makes heads forget less. Only fp32/bf16/fp16; the heads are ranked by a statistic, not by outcome.
- 2610.39931 GGA+PW (2026-10), §4.2.3: "Gradients and candidate costs are used only for offline calibration". 4B 69.83 vs STEP+PW 63.67. Differs at steps 2–3: an unsigned, loss-gradient cost; static DP; KV left out.
- 2611.38968 Joint KV/State (2026-11), §2: "We therefore use uniform group quantization within each memory". Differs at step 3: offline grid, no per-head widths, nothing online.
- COAR 2404.11534 (random-subset ablation regression): seen only in a listing. It is the estimator your step 2 reinvents.

Ids:
2611.40077 part (step 2 sign; decay, not width) | 2612.29580 part (per-head precision, opposite sign) | 2610.39931 part (step 3 static, unsigned) | 2611.38968 part (joint, but uniform and offline) | 2611.07552 SPARE different (static ranks) | 2612.28739 different (rank) | 2603.08727 ARKV part (online demotion under a cap, by attention score) | 2609.07966 MetaKV part (outcome predictor, admission only) | 2509.08315 EvolKV part (task-score search, offline, eviction) | 2610.25431 MOSAIC part (same) | 2510.08525 RLKV part (rollout-learned heads, static) | 2611.37751 RTAQ part (stop-aware knapsack, weights) | 2505.18610 PM-KVQ part (progressive KV widths, no state) | 2101.08083/15M1048070 Shapley different (estimator theory) | 2612.07603 different (rest vs run state) | 2610.15139 different (scale feedback) | 2611.12127 part (bf16 state makes reasoning longer)

Need is real: serving engines (vLLM, SGLang, Nemotron) pick one state dtype for the whole run. Today they use FP32, or bf16/fp16 with stochastic rounding, and keep KV separate. Nobody allocates per head under a cap.

Baseline to beat: GGA+PW static DP with κ=2 and the same KV queue, i.e. your arm G plus κ2. Also compare a random-cut control.

Settings:
- Added forgetting: κ=2 from 2611.40077 (+9.5 pp, 2B). Inherited, and it matters most here.
- Rounding mode, not listed: 2612.29580 shows rounding to nearest vs stochastic rounding changes accuracy by up to 20 pts at 16 bit. Unset in your record.
- Error feedback: 2611.38968 raises 4-bit GSM8K .045→.345. Left out of S.
- PW queue: GGA+PW vs GGA@44 is 69.83 vs 50.92 (2610.39931). Inherited.
- PM-KVQ widths: 16>8>4>2 in the paper vs 4>3>2 here. Inherited from the user.
- Exact window: PM-KVQ also keeps the first token exact.
- Sampling: not checked against the model card (still OPEN).
- Others (W4 AWQ, items, cap ledger, KIVI code, metric): none set otherwise in what I opened.
Seen only in a listing: COAR, ARKV, MetaKV, RLKV. 2611.38968's PDF would not open (HTML used).
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077), [2612.29580](https://arxiv.org/html/2612.29580), [2610.39931](https://arxiv.org/html/2610.39931), [2611.38968](https://arxiv.org/html/2611.38968), [2404.11534](https://arxiv.org/html/2404.11534v1), [2609.02029](https://arxiv.org/pdf/2609.02029)

