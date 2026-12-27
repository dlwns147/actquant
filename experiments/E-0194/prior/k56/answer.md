# Codex: GO
```text
VERDICT: GO — Whether pricing compression-induced changes in generation length reverses head-allocation decisions and saves memory at matched final-answer accuracy remains unmeasured. Size unknown.

THE DECISION

1. Estimate the immediate storage saving from lowering one recurrent-state or KV head.
2. Estimate how that intervention changes the remaining generation length, including failure to terminate.
3. Charge the resulting tokens at the candidate plan’s KV bytes per token.
4. Rank feasible interventions by net completion-memory saving, subject to the cap and final-answer correctness.

CLOSEST WORKS — full texts opened

Joint KV-Cache and Recurrent-State Quantization (2026-11)
https://arxiv.org/html/2611.38968v1
§2, Eq. 14 — “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already solves the joint budget problem at specified context length. §6.6 observes 99.5% versus 48.5% budget hits. Neither per-head selection nor endogenous length enters its allocation equation.

Cannot Forget, Cannot Stop (2026-12)
https://arxiv.org/html/2612.29580v1
Table 1 — “Slowest 10% | 77 | +2.6 | −3.0 | 88 | [77, 99]”
Protecting slow heads removes 88% of excess budget hits on Qwen3.5-9B. Selection uses decay timescale, without pricing the KV consequences or comparing KV interventions.

ThinKV (2025-10)
https://arxiv.org/html/2510.01290v1
§2, Fig. 9(d) — “the inflation in generation length effectively absolves the compression gains.”
Explicitly includes realized length in memory accounting and observes up to 5.1× inflation. Assigns precision by thought type.

ReCo (2026-08)
https://arxiv.org/html/2608.04771v1
Table 3 discussion — “its inflated outputs enlarge the very cache it tries to shrink”
Measures 17.92 versus R-KV’s 20.7 GB peak on AIME25. Coordinates eviction and generation control through process reward, without comparing head-level precision interventions.

Not All Bits Are Equal (2025-10)
https://arxiv.org/html/2510.10964v1
Fig. 1 — “Along each curve, the KV cache grows as the generation length increases via budget forcing.”
Optimizes accuracy against total memory with externally selected token budgets.

ON-FILE IDS
All entries below are listing-only unless identified above. No selected full text failed to open.

2611.38968 | part | joint allocation at supplied length
2612.29580 | part | head protection changes termination
2510.01290 | part | realized memory accounting
2608.04771 | part | jointly controls cache and length
2510.10964 | part | externally budgeted reasoning
OpenReview:b6qQmQ2F13 | part | memory-optimal reasoning configurations
2604.12374 | part | recurrent rounding changes verbosity
2606.15007 | part | stochastic rounding prevents drift
2611.12127 | part | recurrent precision changes length and correctness
2611.40077 | part | decay intervention changes reasoning duration
2606.25519 | part | quantization-induced token cost
2606.00206 | part | reduces quantization-induced overthinking
2606.02011 | part | rescues long failed generations
2606.02011v2 | part | loop rescue changes accuracy and length
2612.11997 | part | compression-induced nontermination
2609.39801 | part | controls quantized reasoning length
2612.12491 | part | early termination after quantization
2606.26472 | part | eviction-induced loops
2610.19934 | part | pruning-induced stopping failure
2607.16892 | part | reserves KV for uncertain output length
2607.05316 | part | predicts remaining tokens
2603.10335 | part | forecasts reasoning length
2608.27513 | part | decay-aware state precision
2609.38169 | part | state allocation by error lifetime
2609.30950 | part | state allocation by propagated distortion
2612.28739 | part | per-head state rank by retained energy
2610.36617 | part | spectral state rank allocation
2612.07603 | part | separates active and resting state precision
2609.02029 | part | budgeted hybrid KV head residency
2510.08525 | part | reasoning-guided head eviction
OpenReview:Ha1JYBbjAn | part | equal-cost per-head KV allocation
2610.18642 | part | gradient-priced KV precision
2605.06675 | part | rate-distortion KV allocation
2606.24033 | part | rotation-aware KV allocation
2505.18610 | part | progressive precision by sensitivity
2505.18610v2 | part | matched-memory reasoning comparison
2502.04420 | part | layerwise precision search
2506.08018 | part | gradient-based KV allocation
2610.19605 | part | pair-norm precision allocation
2611.10096 | part | coordinated KV precision across agents
2612.14202 | part | runtime mixed-precision policies
2512.01953 | part | measured compression frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | model/cache memory frontier
2026.eacl-industry.9 | part | measured peak memory
ACL:2026.eacl-industry.9 | part | total-memory comparison
2506.05345 | part | reinvests cache savings in inference
2604.04921 | different | rotation-guided eviction
2611.07552 | different | fixed state projection
2609.33536 | different | runtime fidelity scheduling
2610.41508 | different | prefix-cache residency

NEED AND FIRST MEASUREMENT

Hybrid reasoning operators already face this tradeoff. From Joint Quantization’s Appendix B dimensions, lowering one Qwen3.5-9B state head from FP32 to BF16 saves 32 KiB, equivalent to just one BF16 KV token or four INT4 KV tokens, ignoring metadata. Small length changes can therefore erase savings.

Compare paired free-running generations against joint fixed-length Pareto allocation with error feedback, slow-head protection, and stochastic rounding. Measure allocation reversals, actual peak bytes, cap violations and correct completions at identical caps. The decisive result is incremental benefit over these combined practices.
```

# Claude: GO
```
VERDICT: GO
What remains: no one ranks heads by the full byte change (bytes freed now minus the KV of extra generated tokens) under an accuracy constraint. Inflation is large and measured: quantization-only ThinKV runs up to 5.1× longer, which "negates most of the compression gains" (arXiv:2510.01290 §6.3, Fig.10d). A 6-bit uniform state hits a 4,096 cap in 99.5% vs 48.5% of runs (2611.38968 §6.6). How much a length-aware head ranking saves over a distortion-ranked one at an equal cap is size unknown; that is the first measurement.

Closest works:
- STEPQuant arxiv.org/abs/2609.38169 (2026-09, v2 HTML opened). Shares per-head state bits under a budget. §3.2 Eq.8 minimizes Σ L_u·d_u(b_u), lifetime-weighted distortion, under an average-bit constraint. Length is only an outcome: "maintains output lengths close to those of the FP32-state model" (§5.4). Differs at the decision step: no bytes, no KV, no length term.
- ThinKV arxiv.org/abs/2510.01290 (2025-10, HTML opened to about 100K chars). §2: footprint ∝ (I + b·L_gen); "aggressive quantization inflates L_gen, eroding memory savings." At runtime it uses a fixed eviction budget k. L_gen never enters its precision choice.
- Joint KV/state quantization arxiv.org/abs/2611.38968 (2026-11, HTML opened). Grid search over the KV/state split at fixed T=512. "the loss is held at its 512-token value" (§4.4). Widths are uniform, and per-head mixed precision is left to future work (§7.2).
- MetaKV arxiv.org/abs/2609.07966 (2026-09, HTML opened). Picks one whole configuration per prompt from predicted peak KV and correctness (§2.3). It never says whether peak includes decoded tokens. Not per head.

Ids from files:
2604.12374 part (length inflation seen; no allocation) | 2611.12127 part (state RTN → ×1.265 length; no ranking) | 2612.29580 part (fp32 on slowest heads removes 88% of budget hits; heads chosen by decay, not bytes) | 2611.38968 part (split at fixed T) | 2510.01290 part (formula has L_gen; decision does not) | 2608.04771 part (length +38.8%; memory-time net left open) | 2609.07966 part (whole-config choice) | 2611.37751 part (termination experts pinned, then knapsack; weights only) | 2510.10964 part (memory accounting at the reasoning-strategy level, not per head) | 2612.07603 part (state precision vs MATH; no allocation) | 2606.25519 different (measures inflation) | 2607.16892, 2603.10335, 2607.05316 different (length prediction, not precision) | 2606.00206, 2612.12635, 2612.12491, 2605.05561 different (decode-time length control) | 2611.07552, 2612.28739, 2609.02029, 2610.25431, 2603.08727, 2610.05685 different (allocation without a length term).

Is the need real: yes, by what I opened. Serving a hybrid under a fixed memory cap pays for inflated traces in KV bytes. Today people protect heads by distortion or lifetime (STEPQuant), by decay (2612.29580), or keep the state at high precision (Nemotron uses SR FP16, snippet only). Inflation is then just reported.

Strongest baseline to beat: STEPQuant's lifetime-aware allocation with FP16 pivots, at equal measured peak bytes with the KV of real generated tokens counted. Add a uniform-width-plus-error-feedback arm (2611.38968).

Risk: per-trace length is chaotic under small perturbations. Per-head Δlength must first be shown to stand above batch-to-batch noise.

Seen only in a listing or snippet: AdaKVQ (NeurIPS 2026 poster abstract: "accuracy drop is accompanied by increased generation length"), 2612.29580 (abstract only), RTAQ (abstract only), Nemotron. The STEPQuant PDF would not parse; I read the HTML instead.
```

