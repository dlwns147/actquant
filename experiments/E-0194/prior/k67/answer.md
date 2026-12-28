# Codex: GO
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

# Claude: GO
```
VERDICT: GO — no one has published pricing per-head state/KV cuts by the rise in the model's own next-token entropy, or making zero-rise cuts eagerly in one joint queue; whether this ranks cuts differently from KL/gradient pricing, and whether that changes accuracy at the cap, is size unknown; the first measurement is the rank agreement between entropy rise and the arm-G/N costs on the same heads, then accuracy at the cap.

Closest works (opened):
- PM-KVQ, arXiv 2505.18610 (2025-05, rev. 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (16>8>4>2); §3.2 prices blocks by a first-order gradient-times-error term (Eq. 5) and solves an IP; calibration is RedPajama 512x2048. Shares: cut only when memory is full. Differs: price (gradient, labelled-style loss), whole blocks, KV only, no eager free cuts.
- GGA+PW, arXiv 2610.39931 (2026-10), Sec. 4.2.2 Eq. 8: squared-adjoint-weighted residual; App. B.5: "Inference uses the frozen bit widths"; the budget "excludes ... full-attention KV caches". Shares: per-head state widths, a DP per budget. Differs: price, static, no KV. (Last ~21K chars not read.)
- arXiv 2611.38968 (2026-11), Sec. 4.5: "a grid of (b_kv, b_s) pairs and reading off the Pareto frontier", teacher-forced ΔNLL; Sec. 2: uniform within each memory; no entropy anywhere. Shares: one budget over state + KV. Differs: uniform, static, NLL.
- ARKV, arXiv 2603.08727 (2026-03), §IV-F: tailoring "triggered when the KV cache reaches the limit"; layers ranked by attention entropy/variance/kurtosis. Shares: pressure-triggered demotion, an entropy signal. Differs: attention entropy, not output; tokens, not heads; no state.
- arXiv 2604.04722 (2026-04), Sec. 3.5: output entropy H_t is an input feature to a learned per-token controller, not a cost.

Ids:
2505.18610 part (when-to-cut step) | 2610.39931 part (per-head DP; price differs) | 2611.38968 part (joint budget; uniform) | 2603.08727 part (trigger) | 2604.04722 different (entropy as a feature) | 2611.14418 different (entropy gates weight bits per step; seen only on file, HTML 404) | 2605.02404 different (EAR fidelity metric, not allocation) | 2606.00206 different (high KL ≈ high entropy, correlational: supports the proxy) | 2606.51 "Displacement Is Not Direction" different (KLD silent zone, rho≈0: motive) | 2609.24298 different (KL/MSE allocation of KV only) | 2611.35589 different (Fisher knapsack, weights) | 2609.02029 different (residency, not width) | 2612.18060 part (runtime KV precision reclaim; no state) | 2609.07966 different (per-prompt config) | 2606.26875 different (token entropy for eviction) | Ha1JYBbjAn different (per-head KV, loss) | 2611.37751 different (termination experts, MoE)

Need: real. Hybrid serving at a hard per-sequence cap. Today they use static uniform or per-head gradient tables (GGA), or progressive KV shrink (PM-KVQ). Caveat: entropy is not a divergence. A cut can shift the distribution, or lower entropy (towards loops), with zero "rise", so the eager free-cut rule is the risky step.

Strongest comparator: GGA+PW DP extended to the joint state+KV ledger, plus PM-KVQ shrink-on-full (arms G and N).

Settings:
- PM-KVQ widths: paper starts at 16 bit and keeps a sink token exact; its positional calibration is left out ("up to 8%" full-method gain) — inherited from user.
- GGA: 32 WikiText-2 seqs, state only; arm G puts it beside 2-bit KV — inherited from user.
- 2611.38968: error feedback is part of its result (4-bit state .045→.345 GSM8K); grid losses measured without PW, at long T "bits removed from KV first".
- State precision matters: bf16 vs fp32 −7.9 pts (sglang#51531), BF16 running −11.1 (2612.07603).
- Added forgetting: kappa 2 cuts length 11.7–18.6 %, 2B 66.5→76.0 (2611.40077).
- Ledger vs peak: MetaKV §3 reports budget violations from predicted use.
- Others (AWQ W4, items, sampling, KIVI+Hadamard, metric): no published work sets them otherwise.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610) · [GGA+PW](https://arxiv.org/html/2610.39931) · [2611.38968](https://arxiv.org/html/2611.38968) · [ARKV](https://arxiv.org/html/2603.08727) · [Don't Waste Bits](https://arxiv.org/html/2604.04722) · [RateQuant](https://arxiv.org/pdf/2605.06675) · [TAQ-KL](https://arxiv.org/pdf/2511.06516) · [InfoQ](https://arxiv.org/pdf/2508.04753) · [2604.19884](https://arxiv.org/abs/2604.19884) · [2606.02011](https://arxiv.org/html/2606.02011)

