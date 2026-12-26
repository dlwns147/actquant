# Codex: GO
```text
VERDICT: GO
Whether a serving engine should sacrifice a slow recurrent head instead of a KV block late in generation remains unresolved. The equal-byte accuracy gain is size unknown. Measure that crossover first.

The proposed decision
1. Calibrate head retention, writeback noise, conversion error and KV damage without answer labels.
2. At memory pressure, estimate remaining generation length.
3. Integrate future state damage, including conversion error, and KV damage over that horizon.
4. Downgrade whichever head or block costs least per byte released. Test whether static head priorities reverse.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, §4.5, p.6. “We answer it by measuring L on a grid of (bkv,bs) pairs”. Already solves the shared-budget problem at fixed context lengths. Its simulated KV4/S6 with feedback achieves .555 GSM8K versus .600 baseline on Qwen3.5-4B at 32% nominal cache size. No online exchange.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026, §4, p.6, Appendix A. “The selected indices are determined independently for each layer and head and remain fixed throughout inference.” Already integrates decay-weighted damage over 256 subsequent updates. Allocation stays fixed.

[STEPQuant](https://arxiv.org/pdf/2609.38169), September 2026, Appendix Table E11. “Qwen3.8-27B STEPQuant@6 1.000 0.501 0.152 0.0420”. Directly measures isolated conversion-error decay through steps 129–1024. Does not optimize the remaining rollout.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, Table 1. “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads removes 88% of excess budget hits on Qwen3.5-9B. Appendix Table 11 measures late divergence under sustained interventions. Late demotion remains untested.

[Gossamer](https://arxiv.org/pdf/2611.29497), November 2026, §III-D, Eq.2. “set A = {Evict, Merge, Quantize} that maximizes a utility function U(a, tc).” Already acts at capacity. It preselects a KV token and excludes recurrent heads.

Need and decisive comparison

Hybrid serving has a real memory–quality tradeoff. Compare static joint Pareto allocation with [GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, Table 1, “GGA@4+PW-S8 ... 69.83” versus STEP+PW 63.67, plus online KV demotion. Charge packed buffers and residuals.

The reversal is conditional. With equal write noise and V=σ²/(1−a²), slower heads still accumulate greater variance at every horizon beyond one. Conversion error could further defeat reversal. Replay matched prefixes, sweep switch times, then measure generated accuracy and stopping with oracle and predicted horizons.

ID audit — arXiv unless specified. L means listing/notes only. All six linked PDFs opened.

1901.06588 | part | L accumulation variance without retention
2612.28739 | part | L fixed head ranks, online basis
2609.07966 | part | L admission-time configuration
2609.02029 | part | L static KV head windows
2611.07552 | part | L static recurrent ranks
2610.15139 | part | L scale-state feedback
2509.08315 | part | L offline KV allocation
2609.24298 | part | L KV bit-rank optimization
2505.18610v2 | part | L progressive KV precision
2505.18610 | part | L progressive KV precision
2603.08727 | part | L online preserve/demote/evict
2609.33536 | different | L execution fidelity
OpenReview:Ha1JYBbjAn | part | L KV head sensitivity
2610.14754v2 | part | L state predicts KV eviction
2610.14754 | part | L state stays intact
2610.15709 | part | L recurrent write preservation
2611.01864 | part | L correlated writeback errors
2501.19392 | different | L predictive KV coding
2610.25431 | part | L offline layer allocation
2611.29497 | part | online KV utility
2611.38968 | part | fixed joint precision frontier
2610.19605 | part | L key precision allocation
2610.11245 | part | L adaptive read precision
OpenReview:b47jrUdTcU | part | L state-guided KV compression
2607.05316 | part | L remaining-length probe
2611.12127 | part | L state-induced length inflation
2607.16892 | part | L uncertain output-length budgeting
2612.18060 | part | L physical KV reclamation
2609.33923 | part | L calibration sensitivity
2610.03007 | part | L payload-aware eviction
2612.29580 | part | static slow-head protection
2603.10335 | part | L output-length prediction
2512.01953 | part | L model/KV budget frontier
2510.01290 | part | L thought-adaptive KV precision
2026.findings-acl.201 | part | L offline eviction/precision search
ACL:2026.findings-acl.201 | part | L duplicate HqeKV
acl:2026.findings-acl.201 | part | L duplicate HqeKV
2610.22130 | part | L KV perturbation scoring
NeurIPS2026-LCFM-173810 | part | L recurrent scale feedback
NeurIPS2026:173810 | part | L duplicate scale feedback
2605.18475 | part | L global static bit allocation
2605.23200 | part | L adaptive KV segmentation
2608.30386 | part | L decay-priced checkpoints
2612.07603 | different | L resting states compressed
2606.08635 | part | L transfer precision allocation
2608.07855 | part | L lifecycle KV transitions
2605.07755 | part | L recurrent error dynamics
2609.01587 | part | L global marginal bits
2502.04420 | part | L static KV layer sensitivity
2610.36617 | part | L spectral state ranks
2612.01782 | part | L future-use KV scoring
2610.29545 | part | L periodic state rounding
2612.22714 | part | L calibrated KV precision
OpenReview:yjr2jX41qO | part | L KV channel allocation
2608.23599 | part | L graded KV rate allocation
2608.28911 | part | L semantic KV precision
2609.38169 | part | lifetime and isolated error
2510.00636 | part | L future-query distribution
2606.03928 | part | L value-aware KV eviction
2612.21564 | part | L cross-loop codec allocation
2612.12939 | part | L finite-window sensitivity correction
2609.39185 | part | L repeated rounding noise
2611.35589 | part | L static Fisher allocation
2608.27513 | part | fixed decay-weighted horizon
2611.10096 | part | L coordinated KV budgets
2610.05685 | part | L KV precision-count tradeoff
2609.30950 | part | L recurrent readout Gramian
2610.39931 | part | offline gradient head allocation
2506.08018 | part | L KV gradient allocation
2609.27470 | part | L state-guided KV eviction
2609.04490 | part | L recurrent writeback degradation
2612.02307 | part | L adaptive recurrent residual
2612.17776 | different | L hybrid prefix caching
2605.08317 | part | L joint KV eviction and bits
2608.05326 | part | L recoverable KV demotion
2605.03562 | part | L model-visible KV distortion
2610.41508 | different | L prefix placement
2611.36893 | different | L state-change compression
2611.26153 | different | L migration scheduling
2612.14202 | part | L mixed-precision KV runtime
2605.06675 | part | L KV rate-distortion allocation
2606.24033 | part | L positional KV bit allocation
2611.14246 | part | L online state rank reduction
2512.19206 | part | L query-aware KV precision
2611.40264 | different | L prefix checkpoints
2610.18642 | part | L budgeted KV precision
```

# Claude: GO
I've finished checking the closest papers.

```
VERDICT: GO
No paper I found picks the next downgrade during generation, under one cap, across both recurrent-state heads and KV blocks, by damage over the tokens still to come per byte freed; how much accuracy that adds over a good static split is unknown (nobody has measured it), so measuring it is the first step.

Closest works
- DAMP, arXiv:2608.27513 (2026-08), HTML §5.1 Eq.15: C_u = E_cal[e_{t,u}(1+Σ_{j=1}^{H} Π a²)], H=256 (§6.1), and "selected indices remain fixed throughout inference." It has the decay-weighted, finite-horizon error, but H is fixed and the plan is static and covers the state only. Differs at: n = tokens left, runtime choice, KV included.
- Low-Bit Recurrent States, arXiv:2609.30950 (2026-09), §2 Eq.2: Γ_i = (1/C)Σ_{ℓ≥1}E[(Φ_ℓᵀq)²], closed form ρ/(C·expm1(2s)). Decay estimates are online (EMA over 64 tokens), but the horizon is infinite and the KV budget is never mentioned. Differs at: finite remaining n, KV.
- STEPQuant, arXiv:2609.38169 (2026-09), §3.2: L_u = Σ_{j<H} exp(2jℓ_u), allocation "determined during offline calibration and fixed." It also says long-lived units get more bits, the opposite of our late-generation prediction. App. B was cut off when I read it.
- Joint KV/State Quantization, arXiv:2611.38968 (2026-11), §4.5/§7.1: one shared budget, but uniform fixed widths. "The two memories can be allocated almost independently" (interaction ≈3% of loss). It has no per-head or online variant. This is the main risk to the gain.
- Downshift, arXiv:2612.18060 (2026-12): demotes requests at runtime when memory runs short, using a layer order "calibrated offline based on the accuracy cost." It never mentions hybrid models or recurrent state. ARKV (2603.08727 §IV-F) and Gossamer (2611.29497 §III-D) also act at the cap, but rank by past attention, not damage per byte or future damage, and cover KV only.

Ids
2608.27513 part (horizon-weighted damage, static) | 2609.30950 part (online decay, infinite horizon) | 2609.38169 part (static) | 2611.38968 part (joint budget, static, uniform) | 2612.18060 part (runtime demotion, KV only) | 2603.08727 part (runtime at cap, KV only) | 2611.29497 part (utility controller, KV only) | 2612.07603 different (precision by running vs resting copy; listing only) | 2609.33536 different (fidelity switch, no damage model; notes only) | 2609.07966 different (choice made once at admission) | 2607.16184 different (weights vs KV) | 2612.28739 different (rank, static) | 2611.07552 different (rank, static) | 2610.15139 different (cause of failure, not allocation) | 2608.30386 different (static decay horizon; notes only) | 2607.05316 part (predicts tokens left, an input the method needs) | 2610.39931 seen in listing only (GGA+PW static plan) | 1901.06588 different

Is the need real?
Partly. Hybrid serving engines (SGLang/vLLM) keep state and KV pools at fixed sizes. Under pressure they preempt requests, or demote KV only, as Downshift does. Static splits like K4/S6+EF in 2611.38968 are what people use today. Nobody reports a run where state and KV compete for freed bytes in the middle of a trace.

Baseline to beat
Your best static per-head plan (GGA+PW) at the same measured peak memory, plus a Downshift-style KV-only demotion arm. Also check whether a plain 2611.38968-style order (KV loses bits first) already captures the gain.

Not opened
I could only read the DAMP and 2609.30950 PDFs through their HTML versions. I did not read the last 20% of Gossamer or the tail of Downshift. 2612.07603, 2609.33536 and 2608.30386 I know only from their notes and listings.
```

Sources: [DAMP](https://arxiv.org/html/2608.27513), [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950v1), [STEPQuant](https://arxiv.org/html/2609.38169), [Joint KV/State](https://arxiv.org/html/2611.38968v1), [Downshift](https://arxiv.org/html/2612.18060), [ARKV](https://arxiv.org/html/2603.08727v1), [Gossamer](https://arxiv.org/html/2611.29497), [STATETIER](https://arxiv.org/pdf/2612.07603)

