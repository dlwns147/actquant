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