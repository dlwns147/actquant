```text
VERDICT: GO — Whether ranking KV and recurrent-state cuts together by signed error accumulated until memory fills improves correct, naturally completed answers at equal peak bytes remains open. Size unknown. Measure that difference first.

The proposed decision
1. Consider the next width reduction for each KV or recurrent-state head.
2. Estimate its effect on subsequent reads until the memory cap is reached.
3. Sum signed effects across reads, preserving cancellation and reinforcement.
4. Divide incremental damage by bytes released. Apply the cheapest cut and repeat.

Closest published work

[Energy of future errors — STEPQuant](https://arxiv.org/html/2609.38169v2), September 2026, revised November. Appendix A.2, Eq. 15, sums squared future read errors. Table A1 says “Values report the signed cross-row share of the full quadratic form.” That share reaches at most 3.1% in magnitude at 1,024 reads. This measures interactions between rows within squared errors, leaving step 3 unanswered.

[GGA+PW](https://arxiv.org/html/2610.39931v1), October 2026. §4.2.2, Eq. 8, uses diagonal sensitivity weighting. §4.2.3 says “Gradients and candidate costs are used only for offline calibration”. Appendix B.2 solves the state allocation by dynamic programming. Table 1 gives 69.83 versus 63.67 for STEP+PW on Qwen3.5-4B at nominal four bits.

[Kotlar’s KV allocator](https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget), October 2026, technical blog, “Allocating precision under a calibration budget”. “The allocator chooses the feasible transition with the lowest estimated increase per byte saved, updates the policy, and repeats.” Step 4 already exists. Its damage is mean teacher-forced KL for KV alone.

[Joint KV and state quantization](https://arxiv.org/html/2611.38968v1), November 2026. §4.5 measures loss “on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier”. Figure 4 prices different lengths using 512-token loss. Each memory receives one width.

[Quantizing recurrent language models](https://arxiv.org/html/2611.01864v1), November 2026. §4.3 says “Under repeated requantization, errors can reinforce or cancel one another.” Figure 3d measures reinforcement. Appendix G tests stochastic rounding. Neither ranks cuts.

The need is real. The joint study (§6, Appendix C, Fig. 10) reports 99.5% versus 48.5% budget exhaustion for six-bit state versus bf16 on Qwen3.5-4B GSM8K. This establishes exposure, not the recoverable gain.

Compare against GGA+PW with a searched KV split, the joint grid, and the identical joint greedy allocator using squared effects. Restore PM-KVQ’s sensitivity and integer program before claiming superiority. Hold codecs, W4, PW, seeds and measured peak bytes fixed. Report paired completion accuracy and cap hits separately.

IDs — full text opened
2610.39931 part — squared state sensitivity, frozen allocation.
2611.38968 part — joint budget, uniform width pairs.
2609.38169 part — squared future reads.
2611.01864 part — temporal reinforcement, rounding intervention.
2609.30950 part — Gramian distortion assumes vanishing cross terms.
2605.06675 part — greedy marginal KV distortion reduction.
2505.18610 part — progressive KV cuts to predetermined layer widths.
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget part — exact greedy ratio, KV KL alone.

IDs — local listings and notes only, independently unverified
2612.12939 part — horizon-corrected Fisher pruning.
2612.29580 part — protects slow state heads.
2612.18060 part — memory-pressure demotion by reclaim.
2610.05685 part — byte-matched precision versus retention.
2611.37751 different — termination-sensitive expert weights.
2611.40077 different — changes forgetting.
2609.02029 part — hybrid KV head residency.
2510.01290 part — thought-dependent cache compression.
2611.12127 part — recurrent rounding affects completion.
2603.08727 part — cap-triggered KV demotion.
2604.12374 different — stochastic state rounding.
2610.15139 different — scale feedback diagnosis.
2612.07603 different — running versus resting state precision.
2609.39185 part — controls accumulated rounding error.
2611.29497 part — utility under fixed KV budget.
2610.29545 different — changes write frequency.
2608.27513 part — fixed 256-step squared persistence.
rStation:kv_cache_pareto_frontier/1 part — selective KV upgrades.
2609.24298 part — KV rank and bit allocation.
2611.28318 different — equal-byte weight search.
2609.38166 different — buffered state writes.
2402.02750 different — codec and residual window.
2307.05657 part — joint weight-cut interactions.
2611.07552 part — state projection readout residual.
2412.03131 part — online token downgrades.
2610.15709 different — directional write correction.
2605.08317 part — KV distortion per storage cost.
2611.10096 part — online KV sensitivity across agents.
2610.25431 part — layer retention budget search.
2608.23599 part — monotone KV page demotion.
2609.33536 part — shortage-driven block demotion.
2607.12550 part — marginal error reduction per byte for rank and bits.
2605.18856 part — marginal KV precision values.
2610.18642 part — additive gradient-weighted absolute KV error.
2608.28911 part — semantic KV precision.
2608.30386 part — decay-based state compression.
2605.23200 part — future attention retention.
2611.35589 part — Fisher compression allocation.
2510.00636 part — expected future attention.
OpenReview:Ha1JYBbjAn part — interacting KV head precision.
2502.04420 part — layerwise KV sensitivity search.
2606.24033 part — separable key-bit distortion.
2610.19605 part — pair-norm key precision.
2606.03928 part — value-aware KV eviction.
2612.22714 part — query-weighted key error.
2610.36617 part — state rank allocation.
2612.21564 part — coupled residual precision.
2506.08018 part — static KV layer gradients.
2605.18475 part — learned weight precision preferences.
2611.26322 part — signed goal-error estimation in differential equations.
2610.03007 part — payload-aware deletion cost.
2612.14202 different — executes KV policies.
2512.19206 part — query-aware mixed KV precision.
2612.17776 part — hybrid recomputation value per byte.
2610.14754v2 part — state predicts future KV use.
2609.07966 part — admission-time compression choice.
2610.06479 part — future-logit KL eviction.
2510.08525 part — learned head retention.
2609.37988 part — learned precision and depth.
2607.16892 part — uncertain output-length reservation.
2610.11245 different — changes read precision without freeing storage.
2608.14191 part — transform coding under independent noise.
2611.28171 different — query-time read refinement.
2610.22130 part — residual-output eviction damage.
2608.04074 part — query-weighted key distortion.
2605.02404 part — marginal KL calibration and integer allocation.
2612.11997 different — diagnoses nontermination.
2510.10964 part — memory-optimal reasoning trade-offs.
OpenReview:b6qQmQ2F13 part — memory-optimal reasoning trade-offs.
2026.findings-acl.201 part — joint KV eviction and quantization.

All five closest full texts opened. No failed access among them.
```