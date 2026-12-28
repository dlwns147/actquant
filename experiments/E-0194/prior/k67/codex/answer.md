```text
VERDICT: GO
Whether immediate zero-entropy cuts followed by joint state/KV demotion improve naturally completed accuracy over the best existing allocation at equal peak bytes remains unmeasured. Size unknown.

Steps
1. Generate unlabelled calibration trajectories.
2. Lower one head’s precision and measure the change in next-token Shannon entropy.
3. Execute all zero-rise cuts immediately.
4. Upon memory exhaustion, rank remaining state and KV cuts together by entropy increase per byte recovered.

Closest works — full texts opened

[Joint KV/state quantization](https://arxiv.org/pdf/2611.38968), 2026-11, §2. “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Joint budget and measured loss frontier, without head selection or online scheduling.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, §4.2. “Both stages are solved by global dynamic programming”. Squared-gradient state-head costs, frozen allocation. Table 1 reports 69.83 versus 63.67 for STEP+PW on 4B.

[PM-KVQ](https://arxiv.org/pdf/2505.18610v2), 2026-07 revision, §3.1. “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Matches pressure timing, with separate transformer-block budgets and gradient sensitivity.

[RateQuant](https://arxiv.org/pdf/2605.06675), 2026-05, §3, Appendix B.3. “we repeatedly allocate one bit to the head with the largest weighted marginal distortion reduction”. Equivalent marginal ordering under equal costs and convex distortion. Offline KV allocation.

[MultiAlloc](https://arxiv.org/pdf/2610.18642), 2026-10, §1. “All allocation decisions are derived offline and applied as a static inference-time policy”. Joint token preservation and layer precision. Table 1 gives 46.35 versus PM-KVQ 44.95 at 423 MB.

Other leads, listing only
[Self-calibration](https://arxiv.org/abs/2410.17170), 2024-10, covers generation. [Don't Waste Bits](https://arxiv.org/abs/2604.04722), 2026-04, uses entropy as a controller feature, without counterfactual head pricing.

File IDs — listing only unless opened above
rStation:kv_cache_pareto_frontier/1 | part | question-guided page upgrades
2608.15797 | different | entropy rejects candidates
2612.28739 | part | state-head energy determines rank
2609.37988 | part | learned contextual compression
2612.21564 | part | residual precision minimizes KL
2611.07552 | part | state projection allocation
2611.28318 | part | equal-byte NLL search
2610.19605 | part | pair-norm key precision
2611.35589 | part | Fisher rate allocation
2603.08727 | part | budgeted token management
2609.02029 | part | hybrid head residency
2609.24298 | part | bit/rank optimization
2510.08525 | part | rollout-trained head selection
2509.08315 | part | evolutionary retention allocation
2611.14418 | part | entropy triggers weight escalation
OpenReview:Ha1JYBbjAn | part | head precision and interaction effects
2609.07966 | part | prompt-level budget selection
2611.38968 | part | joint uniform grid
2608.23599 | part | rate-distortion allocation
2510.10964 | part | memory-optimal reasoning strategy
OpenReview:b6qQmQ2F13 | part | same strategy comparison
2505.18610v2 | part | pressure-triggered KV cuts
2505.18610 | part | earlier PM-KVQ
2610.25431 | part | layer-budget search
2612.07603 | different | resting versus running state
2606.08635 | part | attention entropy controls transfer
2610.39931 | part | state-head gradient DP
2611.07217 | part | tile sensitivity allocation
2606.26875 | different | entropy selects retained tokens
2610.06479 | part | future-logit KL eviction
2510.01290 | part | thought-dependent precision
2609.33923 | part | random-probe sensitivity
2609.26708 | part | on-policy calibration for distillation
2026.findings-acl.201 | part | joint eviction and quantization
ACL:2026.findings-acl.201 | part | same HqeKV
acl:2026.findings-acl.201 | part | same HqeKV
2609.38166 | part | buffered state writes
2605.08317 | part | rate-distortion eviction and precision
2509.12019 | part | JSD search
2605.18475 | part | global discrete bit budget
OpenReview:yjr2jX41qO | part | channel precision
2512.01953 | part | model/cache frontier
2026.eacl-industry.9 | part | same KV Pareto
ACL:2026.eacl-industry.9 | part | same KV Pareto
doi:10.18653/v1/2026.eacl-industry.9 | part | same KV Pareto
Choi:WarpQuant | part | output Fisher weight pricing
release:WarpQuant | part | same weight pricing
2506.08018 | part | gradient layer precision
2608.30564 | part | coupled precision search
2608.28911 | part | semantic KV precision
2607.23047 | part | sampled sensitivity
2607.00908 | part | task-aware allocation
2612.18060 | part | runtime KV reclamation
2610.05685 | part | byte-matched precision/count
2410.14649 | part | discrete budget search
2502.04420 | part | layerwise K/V search
2610.36617 | part | recurrent rank allocation
2611.10096 | part | coordinated KV precision
2610.18642 | part | static coupled KV allocation
2608.27513 | part | decay-based state precision
2612.22714 | part | query-calibrated precision
2612.17776 | part | joint checkpoint/KV caching
1811.08886 | part | hardware-budget precision policy
2606.24033 | part | RoPE-band rate allocation
2512.19206 | part | query salience precision
2612.15740 | part | early precision affects later generations
2605.06675 | part | marginal head-bit heap
2612.14202 | part | mixed-precision execution
2610.41508 | part | coordinated checkpoint eviction
2609.38169 | part | state-head readout sensitivity
2611.40077 | different | changes forgetting and length

Need and decisive comparison
Hybrid inference operators already trade recurrent fidelity against growing KV storage. Compare against a joint length-dependent frontier combining GGA+PW with progressive PM-KVQ and calibrated RateQuant/MultiAlloc, optimizing the split at identical measured bytes. Ablate entropy versus KL and immediate versus deferred zero cuts independently. Equal entropy permits completely different token probabilities.

Settings — effects are published contrasts, not estimates for X
Weights — GGA §5.1 BF16 versus AWQ4 here, effect unknown.
Items — GGA random fixed problems, no completion conditioning, effect unknown.
Sampling inherited br185 — GGA §5.1 matches 1/20/.95, implementation unverified.
Cap — joint paper §6.2 KV4/S6 at 512 tokens costs 13.6 MB before residual accounting, +0.044 nats with feedback.
Exact window — PM §2 protects first token INT16, isolated effect unknown.
KV codec — PM Table 4 equivalent versus direct shrinking gains 26.25 AIME points.
State — GGA §5.1 uses {2,4,6,8}, 32 FP16 pivots and PW8. Inherited c145 clip .5/lambda .05 unverified.
Forgetting — [κ=2](https://arxiv.org/abs/2611.40077), abstract only, reduces MATH-500 thinking 11.7–18.6%.
N — PM 16→8→4→2 with scaling, isolated port loss unknown.
G — published allocation gain 6.16 points above, unavailable with every head at two bits.
S — joint paper p.9 KV4/S6 feedback raises GSM8K .100→.555, additional memory required.
Metric — GGA allows 100K output and repetition stopping, effect unknown.

All five selected full texts opened.
```