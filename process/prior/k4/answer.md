# Codex: GO
```text
VERDICT: GO — Size unknown. Whether forecasting remaining low-precision exposure improves equal-memory plan ranking and demotion decisions beyond existing attention-weighted allocation and profiled demotion remains unmeasured.

Steps
1. Measure each block’s incremental rounding distortion at candidate widths.
2. Estimate subsequent read sensitivity using information available at decision time.
3. Integrate damage over the interval spent at each width.
4. Rank static and pressure-triggered schedules without task accuracy.
5. Choose the next block and demotion time under a hard byte cap.

Closest full texts

Geodesia-KV, 2026-08
https://arxiv.org/html/2608.23599v1
§3.3, Eq. 3 minimizes Σm_b e_b(L_b). §3.2: “Once a block exits the recent window (regulated via a retire_after parameter), its assigned precision becomes immutable.” Already combines causal attention and distortion. Retirement timing is prescribed. §5.1 reports PG-19 perplexity 15.490 versus KIVI-4’s 15.475 at approximately five bits.

RDKV, 2026-05
https://arxiv.org/html/2605.08317v1
§3, Eq. 6 minimizes Σw_u ε_u(b_u). §5: “A natural extension is streaming re-budgeting: re-running the allocation during decoding”. Cumulative attention already incorporates exposure mathematically. Allocation freezes after prefill.

PM-KVQ, 2026-07 revision
https://arxiv.org/html/2505.18610v2
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Progressive timing exists. Transformer-block sensitivity uses calibration gradients. Table 4 varies rounding strategies rather than forecast horizons.

MultiAlloc, 2026-10
https://arxiv.org/html/2610.18642v1
Appendix B: “These surrogates are not intended to predict the absolute downstream accuracy of a compressed model.” Eq. 15 ranks static candidates. Table 1 reports 46.35 versus PM-KVQ 44.95 at 423 MB. Cross-schedule predictive validity remains open.

Downshift, 2026-12
https://arxiv.org/html/2612.18060v1
§5.2: “At 9, 18 and 27 demoted layers, the profiled order adds 37–79% less divergence on top of the INT4 cache than random orders.” Pressure triggers demotion using offline layer profiles.

On-file matches (listing only unless discussed above)

arXiv:2508.04257 | part | protects highly read sinks
arXiv:2611.35589 | part | sensitivity times rounding error for weights
arXiv:2609.33536 | part | runtime fidelity selection
arXiv:2505.18610v2 | part | progressive shrinking and calibrated allocation
arXiv:2505.18610 | part | same underlying PM-KVQ work
arXiv:2607.23047 | part | sensitivity averaged across weight plans
OpenReview:yjr2jX41qO | part | retrieval-sensitive channel protection
arXiv:2604.04921 | part | future-query-aware eviction
arXiv:2612.18060 | part | pressure and profiled demotion order
arXiv:2610.25431 | part | offline layer budgets
arXiv:2610.11245 | part | adaptive read width, retained refinements
arXiv:2604.11501v2 | part | attention-weighted value reconstruction
arXiv:2609.07966 | part | supervised admission-time plan selection
arXiv:2611.29497 | part | reconstruction utility and displacement at capacity
arXiv:2608.05326 | part | reversible precision changes
arXiv:2603.08727 | part | online demotion and eviction
arXiv:2609.37988 | part | learned contextual compression choices
arXiv:2607.16892 | part | uncertain remaining length for reservation
arXiv:2611.40486 | part | predicts cumulative future attention
arXiv:2610.19605 | part | static channel salience
arXiv:2610.22130 | part | eviction-induced output perturbation
arXiv:2502.04420 | part | static layer sensitivity search
rStation:kv_cache_pareto_frontier/1 | part | one-time query-guided page upgrades
arXiv:2612.16389 | part | prefix-conditioned dimension selection
arXiv:2609.32663 | part | distance-dependent retention
arXiv:2612.01782 | part | future-use distillation for selection
zenodo:23137174 | part | persistent versus resampled rounding
arXiv:2605.08114 | part | attention-mediated quantization error
OpenReview:Ha1JYBbjAn | part | head allocation and scale timing
arXiv:2612.21564 | part | dependent residual distortion allocation
2026.findings-acl.201 | part | joint eviction and precision search
acl:2026.findings-acl.201 | part | duplicate HqeKV listing
ACL:2026.findings-acl.201 | part | duplicate HqeKV listing
arXiv:2608.07855 | part | lifecycle-dependent page deletion
arXiv:2611.10096 | part | future blocks only, committed widths fixed (§3)
arXiv:2612.22714 | part | query-weighted score error
arXiv:2609.24298 | part | surrogate optimization can worsen perplexity
arXiv:2608.28911 | part | semantic precision assignment
arXiv:2608.30386 | part | decay-aware recurrent compression
arXiv:2605.08317 | part | cumulative reads times distortion, frozen allocation
arXiv:2506.08018 | part | gradient-based layer precision
arXiv:2608.04074 | part | query-weighted key coding
arXiv:2402.02750 | part | fixed residual-window timing
arXiv:2605.20868 | part | error-triggered precision fallback
arXiv:2610.06479 | part | predicted future-logit damage from eviction
arXiv:2608.23599 | part | causal mass times distortion, fixed retirement
arXiv:2510.00636 | part | future-query distribution estimation
arXiv:2608.02691 | part | output-aware quantization transform
arXiv:2512.19206 | part | query-aware mixed precision
arXiv:2505.10938 | part | outlier token protection
arXiv:2610.05685 | part | byte-matched decode precision trade-off
arXiv:2605.03562 | different | residual correction, withdrawn
arXiv:2608.14191 | part | modeled quantization distortion
arXiv:2608.27513 | part | recurrent error persistence
arXiv:2610.18642 | part | static surrogate policy ranking
arXiv:2606.24033 | part | static rotary-aware distortion allocation
arXiv:2605.06675 | part | separable rate-distortion allocation
arXiv:2611.28171 | part | query-dependent read refinement
arXiv:2610.39931 | part | recurrent writeback sensitivity
arXiv:2612.14202 | part | runtime execution of precision policies
arXiv:2606.08635 | part | attention sensitivity for transfer

Need and decisive comparison

Serving operators already reclaim live KV under pressure. Downshift demonstrates that equal-byte demotion order matters. Compare against its profiled order, Geodesia-KV, PM-KVQ and MultiAlloc under identical peak bytes and rounding.

First measure held-out schedule rank correlation and accuracy regret against the best feasible schedule. Separate oracle future reads from causal forecasts. Use mean read sensitivity times duration, since multiplying cumulative attention by duration would count exposure twice. The decisive result is whether forecasting changes choices and reduces regret.
```

# Claude: GO
```
VERDICT: GO — No one has tested whether (rounding error) × (read strength) × (time at that width), computed without accuracy, puts static and lowered-when-full KV plans in the same order as measured damage. Size unknown. The first measurement is the rank correlation between this score and measured damage over plans with equal bytes.

Closest works (method or full text opened):
- PM-KVQ, arXiv:2505.18610v2 (2025-05, rev. 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". §3.2 Eq.5: s = ||G_K ⊙ (K − Q_b(K))||_1 + the same term for V. The gradient already carries all later reads, so this is error × read in one number. Shared: lowering when full, and a per-block error × sensitivity score. Differs at the time step: one width per block is chosen by an integer program, and no static-vs-progressive comparison is made at equal memory (App. C.3 says it is not strictly equal memory). Table 4: how the shrink is done alone moves AIME24 pass@1 from 12.08 to 38.33. So the schedule matters a lot, but nothing predicts it.
- Geodesia-KV, arXiv:2608.23599 (2026-08), §3.3 Eq.3: min Σ m_b·e_b(L_b), with attention mass taken as an EMA (§3.1). §3.2: after retire_after, "its assigned precision becomes immutable". Shared: mass × error, one-way demotion of 64-token pages. Differs: no duration term, no static-vs-demote comparison, and no check that the score ranks plans. Results are PPL and KL only.
- RDKV, arXiv:2605.08317 (2026-05), Eq.2/5: w_t = Σ_τ a_{τ,t}, ΔD = Σ w_u σ_u 2^(−b_u). Shared: attention × error as a cost. Differs: allocation is "frozen after prefill" (streaming re-budgeting is listed as future work), and the score is never checked against accuracy.
- Downshift, arXiv:2612.18060 (2026-12, abstract only): lowers blocks under memory pressure, but the abstract does not say how blocks are chosen.

Ids from the files:
2505.18610(v2) part: lowering when full + grad×error; no time term or plan ordering
2608.23599 part: mass×error, demotion; no duration or ordering check
2605.08317 part: attention×error; static only
2612.18060 part: when to lower; no damage score (abstract only)
2603.08727 ARKV part: demote BF16→FP8 by importance; no prediction test
2611.29497 Gossamer part: utility-based quantize action at the cap
2608.05326 QEvict part: promote/demote by attention drift
2611.10096, 2512.19206, 2612.22714, 2605.06675, 2502.04420, HqeKV findings-acl.201, 2608.28911 different: static allocation
2610.11245 ReadKV different: read width per query, nothing stored is lowered
2606.08635 SpectrumKV different: transfer tiers, single pass
2609.33536 ElasticKV, 2510.01290 ThinKV part: pressure-driven fidelity; no damage law
2611.35589, OpenReview:34VlQmtqkM, 2608.06564 part: these predict damage, but for weights, a margin or a decision, not KV time
2610.02235 part: mass × gap for eviction only

Is the need real? Yes. PM-KVQ, ARKV, Gossamer, Downshift and Geodesia all ship or propose lowering when full. Each picks blocks by attention or gradient heuristics, and each is judged only by end accuracy or PPL. None checks that its score predicts the damage.

Strongest comparator: PM-KVQ's gradient-weighted block score with an integer-program allocation, plus its Equivalent Right Shift (Table 4). Also compare against Geodesia's mass × error demotion, and add a static RDKV-style allocation at equal bytes.

What I did not see in full: RDKV past character 100k, Downshift (abstract only), and READKV, QAQ, ZipCache and MiKV (seen only in search snippets).
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2), [Geodesia-KV](https://arxiv.org/html/2608.23599v1), [RDKV](https://arxiv.org/html/2605.08317v1), [Downshift](https://arxiv.org/abs/2612.18060), [ReadKV](https://arxiv.org/pdf/2610.11245), [TriAxialKV](https://arxiv.org/pdf/2605.17170), [MixKVQ](https://arxiv.org/pdf/2512.19206), [SpectrumKV](https://arxiv.org/html/2606.08635v1), [LowRAM](https://arxiv.org/pdf/2611.07025), [KV-CoRE](https://arxiv.org/pdf/2602.05929), [MoE-nD](https://arxiv.org/pdf/2604.17695)

