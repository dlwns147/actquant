# Codex: GO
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

# Claude: GO
```
VERDICT: GO — nobody publishes a runtime queue that cuts a KV or state head by its signed read error summed over the tokens left until the memory is full, per byte freed; what that gains over the squared, fixed-horizon scores (GGA Eq. 8, DAMP Eq. 15, STEPQuant L_u) at the same cap is size unknown, so the first measurement is X vs G at the same cap, plus a signed-vs-squared swap inside X's own queue.

Steps: (1) measure each head's read error at each width along the live trace; (2) add it up signed over the tokens left until the cap; (3) divide by bytes freed; (4) when memory binds, cut the cheapest head next, KV and state in one queue.

Closest works (opened in full unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2.2: Eq. 8 = (1/2N)Σ‖G^wb⊙ΔS‖²_F; "uses diagonal sensitivity weighting"; §4.2.3 "frozen … bit-width table". Shares per-head state width from a backward adjoint. Differs at 2 (squared, calibration segment) and 4 (offline, no KV). Table 1, 4B: GGA@44+PW 69.83 vs FP32 75.54.
- DAMP, 2608.27513 (2026-08), §5.1 Eq. 15: C_u = E[e(1+Σ_{j≤H}Πa²)], e squared, H=256 fixed; "remain fixed throughout inference". Shares the decay-weighted finite horizon. Differs at 2 (squared, fixed H) and 4 (static, state only).
- STEPQuant, 2609.38169 (2026-09), Eq. 7: L_u = Σ_{j<H} exp(2jℓ_u); "determined during offline calibration and fixed". Differs at 2 and 4.
- Low-Bit Recurrent States, 2609.30950 (2026-09), §2: assumes noise "uncorrelated across rows and write-backs"; finds lag-one correlations up to 0.23, and the independent-noise model overestimates the allocation gain by 1.7–2.6×; names correlated rounding as "requir[ing] further study". This is the gap, measured in simulation only.
- He & Yu, 2612.27765 (2026-12, HTML; PDF would not parse): a multiple-choice knapsack over KV heads with a finite-horizon future distortion (sup norm); allocations are "identical … across all tested positive horizons" (§II). KV only, transformer only. This is counter-evidence that the horizon term changes decisions.

Need is real: anyone serving a W4 hybrid under a hard cap. Today they use static GGA+PW, uniform widths by 2611.38968's rule, or PM-KVQ's progressive KV cuts.
Strongest baseline: GGA+PW DP at the bytes left (arm G), with the 2611.38968 grid rule (S) and PM-KVQ (N) as secondaries.

Settings:
- KV groups of 128: KIVI Table 5 reports 32→128 costs 3.48 GSM8K points (from the file note, not opened).
- PM-KVQ port: the paper uses 16>8>4>2 with an integer program and keeps the first token exact; the port has neither, so N is weaker than published. The program alone is worth 0.84 % (file note).
- 2611.38968 without error feedback: feedback raised state-6 accuracy .105→.560 (file note). S is therefore weaker than published; charge the residual buffer instead of dropping it.
- Added forgetting: doubled decay shortens reasoning 11.7–18.6 % (2611.40077, file note). It changes how many items end before the cap and must be the same in all arms.
- Items chosen because the original ends them: this favours ending texts and interacts with the horizon term. A fresh locked set is owed.
- Inherited and open: sampling (card values, engine unread), clip .5 / λ .05, cap charged by ledger rather than peak.
- The rest (W4 AWQ, 128-token exact window, FP8 PW queue of 8 in every arm, natural-end metric) are not contradicted by anything opened.
```
Ids:
2610.39931 part (2,4) | 2608.27513 part (2,4) | 2609.38169 part (2,4) | 2609.30950 part (2: squared/independent, online state only) | 2612.27765 part (horizon+knapsack, KV only, static) | 2611.01864 part (shows coherent RTN cross-terms, no allocator) | 2612.12939 different (1, pruning) | 2611.38968 different (4, uniform) | 2612.29580 different (no bytes) | 2612.18060 part (4, bytes only) | 2505.18610 part (4, KV only, IP) | 2610.05685 different | 2611.37751 different | 2611.40077 different | 2605.06675 part (3, squared grad, KV) | 2609.02029 different | 2510.01290 different (2, length only) | 2611.12127 different | 2603.08727 part (4, KV tokens) | 2604.12374 different | 2610.15139 different | 2612.11620 different | 2612.07603 different | 2609.39185 different | 2611.29497 part (4, no per-byte) | 2610.29545 different | rStation:kv_cache_pareto_frontier/1 different | 2609.24298 part (3, KV DP) | 2611.28318 different | 2609.38166 different | 2402.02750 different | 2307.05657 different | 2611.07552 different | 2412.03131 part (4, thresholds) | 2609.33759 different | 2612.23920 different | 2610.24499 different | 2608.15797 different | 2610.15709 different (no width) | 2605.08317 part (3, KV) | 2611.06084 different | 2610.18642 part (2: signed Eq. 7, discards sign in Eq. 8, KV) | 2607.12550 part (3, offline) | 2607.17568 part (signed responses, pruning) | 2612.17776 part (3, recompute credit) | 2609.04098 different

Search listings only: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [KVTuner](https://arxiv.org/pdf/2502.04420v1), [KV-AdaQuant](https://arxiv.org/html/2502.15075v1), [RoPE-Aware Bit Allocation](https://huggingface.co/papers/2606.24033.md), [MixKVQ](https://arxiv.org/pdf/2512.19206), [TriAxialKV](https://arxiv.org/pdf/2605.17170), [2610.15139](https://arxiv.org/html/2610.15139v2), [2610.15709](https://arxiv.org/pdf/2610.15709), [ACM MPQ survey](https://dl.acm.org/doi/10.1145/3848510), [2609.34866](https://arxiv.org/pdf/2609.34866), [2503.15568](https://arxiv.org/pdf/2503.15568).

Opened: [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/html/2608.27513), [2609.38169](https://arxiv.org/html/2609.38169), [2609.30950](https://arxiv.org/html/2609.30950), [2612.27765](https://arxiv.org/html/2612.27765). Only the first 100K characters of GGA, STEPQuant and He & Yu were read.

