# Codex: GO
```text
VERDICT: GO — Whether matching effective retention across precisions improves generated-answer accuracy over independently optimized state and KV allocations at equal peak memory remains unmeasured, size unknown.

WHAT IS ALREADY DONE

1. Observe how rounding changes recurrent updates and how long their errors survive.
2. Correct each head’s write at each precision to preserve a common mean retention law.
3. Establish that remaining damage decreases with precision.
4. During generation, demote state heads and KV blocks together by marginal damage per byte saved.

CLOSEST WORKS — full texts opened

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, §2: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Already solves the outer budget split by grid search. §6.6 reports joint KV4/S6 GSM8K accuracy rising from 10.0% to 55.5% with error feedback. §3 charges another 16 bits per state element during generation.

[Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/pdf/2611.01864), November 2026, §4.3: “stochastic rounding (SR) is conditionally unbiased”. Proposition 3 and its appendix establish error cancellation under the stated recurrence assumptions. This already preserves conditional mean writes without fitted constants. §4.4 identifies remaining scale feedback.

[DAMP](https://arxiv.org/pdf/2608.27513), September 2026 revision, §5.1: “The score favors key channels with large local quantization errors and weak subsequent decay.” Uses observed decay to assign precision, leaving decay unchanged.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4: “Both stages are solved by global dynamic programming”. Appendix Table 7 gives Qwen3.5-4B 69.83% at 5.784 equivalent bits versus STEP+PW 63.67% at 5.790. Allocation freezes before generation.

[Geodesia-KV](https://arxiv.org/pdf/2608.23599), August 2026, §3.3: “the optimization is then decoupled into per-block decisions.” Already performs causal KV demotion under a rate-distortion budget. No recurrent candidates.

DECISION

The serving need is real. Shin measures substantial reasoning failures and an expensive repair. The incremental benefit of retention matching remains unknown.

Mean preservation alone cannot establish monotonic damage. For unbiased rounding of 1/3 on uniform [0,1] grids, two bits give zero error and three bits give positive variance. Nor does monotonic damage guarantee greedy optimality.

First measure retention and damage reversals across widths on identical trajectories, then generated accuracy at matched packed peak bytes. Compare against stochastic rounding, GGA+PW plus Geodesia-KV with an optimized outer split, and an exact discrete allocation on small instances. Charge residuals, windows, scales and temporary storage.

FILE IDS — remaining entries assessed from supplied listings only. No failed full-text opens.

arXiv:2611.38968 | part | Joint budget, uniform widths within memories.
arXiv:2611.01864 | part | Conditional mean preservation through stochastic rounding.
arXiv:2608.27513 | part | Decay-weighted precision selection.
arXiv:2610.39931 | part | Global state-head allocation, frozen schedule.
arXiv:2608.23599 | part | Online KV-only demotion.
arXiv:2610.15709 | part | Corrects lost writes, without matching retention.
arXiv:2606.15007 | part | Stochastic state rounding at FP16.
arXiv:2604.12374 | part | Stochastic state rounding at FP16.
arXiv:2610.15139 | part | Diagnoses scale feedback and tests scale anchoring.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback study.
NeurIPS2026:173810 | part | Same scale-feedback study.
arXiv:2611.12127 | part | Same-width stochastic rounding repair.
arXiv:2612.29580 | part | Protects slow-forgetting heads with FP32.
arXiv:2611.40077 | part | Changes forgetting directly, without precision matching.
arXiv:2609.39185 | part | Dither controls repeated rounding error.
arXiv:2603.06060 | part | Finite-randomness rounding theory.
arXiv:2609.04490 | part | Feedback repairs recurrent write-back errors.
github:tomalmog/carrykernel | part | Stores an additional error residual.
arXiv:2610.29545 | part | Changes recurrent requantization frequency.
arXiv:2609.38169 | part | Propagates state errors for precision allocation.
arXiv:2609.30950 | part | Readout-weighted recurrent distortion.
arXiv:2610.39418 | part | Preserves exact recurrence through rotations.
doi:10.18653/v1/2025.findings-acl.551 | part | Calibrates quantized recurrence.
ACL:2025.findings-acl.551 | part | Same Q-Mamba study.
PMLR:267/chiang25a | part | Quantizes selective state-space computation.
pmlr:v267/chiang25a | part | Same Quamba2 study.
PMLR:chiang25a | part | Same Quamba2 study.
arXiv:2611.07552 | part | Allocates state ranks across heads.
arXiv:2610.36617 | part | Spectral state-rank allocation.
arXiv:2608.30386 | different | Compresses checkpoints using decay horizons.
arXiv:2611.36893 | different | Encodes checkpoint changes using native evolution.
arXiv:2609.04098 | different | Quantizes linear layers, leaves state storage outside intervention.
arXiv:2605.22791v2 | different | Architectural separation of erase and write gates.
arXiv:2605.22791 | different | Same architectural intervention.
arXiv:2610.14754v2 | different | Recurrent signals guide KV eviction.
arXiv:2610.14754 | different | Same GateSight intervention.
OpenReview:b47jrUdTcU | different | Recurrent signals guide KV retention.
arXiv:2609.02029 | part | Per-head KV residency, native recurrent state.
arXiv:2609.24298 | part | Optimizes KV bits and rank together.
arXiv:2605.08317 | part | Joint KV eviction and precision allocation.
arXiv:2605.06675 | part | Separable KV rate-distortion optimization.
arXiv:2610.18642 | part | Budgeted KV precision allocation.
arXiv:2505.18610v2 | part | Progressive KV block precision.
arXiv:2505.18610 | part | Same PM-KVQ method.
arXiv:2612.18060 | part | Runtime KV precision demotion.
arXiv:2612.14202 | part | Runtime mixed-precision KV infrastructure.
arXiv:2612.22714 | part | Query-weighted KV distortion.
arXiv:2611.10096 | part | Coordinates KV precision across agents.
arXiv:2502.04420 | part | Searches layer-wise KV precision.
arXiv:2506.08018 | part | Gradient-based KV allocation.
OpenReview:Ha1JYBbjAn | part | Per-head KV sensitivity and scale timing.
arXiv:2611.29497 | part | Constant-budget KV utility selection.
arXiv:2610.05685 | part | Exchanges KV precision against coverage.
arXiv:2609.07966 | part | Adapts KV configuration to memory constraints.
arXiv:2610.25431 | different | Searches eviction counts at fixed precision.
arXiv:2611.35589 | part | Fisher-weighted allocation for weights.
arXiv:2605.18475 | part | Global weight-bit allocation across budgets.
rStation:kv_cache_pareto_frontier/1 | part | Selective KV page precision after question arrival.
rStation:kv_cache_pareto_frontier/9 | different | Measures recurrent-state cost crossover.
```

# Claude: GO
```
VERDICT: GO. Nobody publishes a deterministic correction to the write that keeps each head's retention of old content at one law from 2 to 8 bits. Nobody publishes one damage-per-byte queue across state heads and KV blocks either. The size of what this still buys over the best published method is unknown. The best uniform result loses a lot (4-bit state with error feedback: GSM8K 0.345 vs bf16 0.600, 8-gram repetition 0.375 vs 0.086; arXiv:2611.38968 §6.6). Per-head STEPQuant claims near-FP32 at 4 bits, but it allocates no KV. So the first measurement is accuracy at an equal packed peak against STEPQuant state plus a KV grid.

Closest works (HTML full text opened; the PDFs returned binary)
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12). It shows rounding biases retention per head: "rounding discards decay steps whose size falls below about half a ULP" (§3.1, Prop 3.1), and decay "predicts each head's measured update loss with a rank correlation ≥0.96" (§4.3). It fixes this with stochastic rounding, or a per-head fp32 scale times a remainder so that "rounding affects only writes" (§3.3, Alg. 1). Differs: tested only at fp32/bf16/fp16, it fixes the rounding rule rather than adding constants to the write, the delta-rule erase stays rounded, and there is no allocation.
- arXiv:2609.38169 STEPQuant (2026-09). It weights each unit's error by its lifetime and sets bits per unit under an average budget (Eq. 8, §3.2). At nominal 4 bits it averages 84.72 vs FP32 84.61 (Table 6). Its error model assumes "identical gates" in the reference and quantized runs (Prop 1), so it never studies how rounding shifts retention. It allocates no KV.
- arXiv:2611.38968 Joint KV/state (2026-11). It finds "when the per-token update … is smaller than the quantization step, the stored state freezes" (§4.3). It repairs this with an error-feedback residual that costs 16|S| bits per request. Widths are uniform and set by grid search (§4.5), and it reports that the KV and state errors add almost exactly.
- arXiv:2610.39931 GGA+PW (2026-10). It allocates per head with a squared-gradient cost solved by dynamic programming (Eq. 8, §4.2.3). There is no rounding-bias analysis, no claim that damage is monotone in bits, and no KV.
- arXiv:2611.01864 (2026-11). RTN errors from different steps "reinforce" each other (Prop 3), and the fix is stochastic rounding. It promotes the slowest-decaying half of heads, with INT4→INT5 Δℓ 0.825→0.006 (Table 5).

Ids
- 2612.29580 part: retention bias and per-head loss are published; the fix at every bit width is not.
- 2611.38968 part: joint state+KV, but uniform widths and EF instead of a law.
- 2609.38169 part: per-head allocation; gates assumed unchanged; no KV.
- 2610.39931 part: allocation; no bias, no KV.
- 2611.01864 part: RTN bias and the decay ranking.
- 2608.27513 DAMP part: decay-aware mixed precision (seen via a mirror and a listing only).
- 2611.12127, 2604.12374, 2606.15007 part: RTN bias at 16 bits; SR fixes it.
- 2609.39185, 2610.29545 PACE, 2610.15709 BDR part: change the rounding rule or schedule; no fixed law, no joint queue.
- 2610.15139 different: scale feedback.
- 2609.04098, 2608.30386, 2611.40077, 1901.06588 different: lifetime, horizon or swamping only.
- rStation/1, 2609.24298, 2610.19605, 2612.28739, 2611.07552 different: KV-only or rank-only allocation.

Is the need real: yes. People who store low-bit state in hybrids at 16K generation hit budget caps and loops (2611.38968, 2612.29580). Today they keep the state in fp32 or bf16 with SR, or use STEPQuant/GGA for the state, with the KV at one uniform width.

Strongest comparator: STEPQuant (or GGA+PW) for state widths, plus the best uniform KV width at the same packed peak. Also include the EF and SR arms, because the retention law must beat them at equal bytes, EF's residual counted.
```

Sources:
- [Cannot Forget, Cannot Stop (arXiv:2612.29580)](https://arxiv.org/html/2612.29580v1)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/html/2609.38169)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/html/2611.38968)
- [Low-Bit GDN Recurrent-State Quantization: GGA and PW (arXiv:2610.39931)](https://arxiv.org/html/2610.39931)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv:2611.01864)](https://arxiv.org/html/2611.01864)
- [LinQuant (arXiv:2610.39418)](https://arxiv.org/html/2610.39418)
- [DAMP (arXiv:2608.27513)](https://arxiv.org/pdf/2608.27513) (did not open; details from the [roboticscenter.ai mirror](https://www.roboticscenter.ai/research/papers/damp-decay-aware-mixed-precision-recurrent-state-quantization-2608))
- [Low-Discrepancy Dither (arXiv:2609.39185)](https://arxiv.org/html/2609.39185v1), [Nemotron 3 Super (arXiv:2604.12374)](https://arxiv.org/pdf/2604.12374), [PACE (arXiv:2610.29545)](https://arxiv.org/pdf/2610.29545), [ReplaySSM (arXiv:2610.13778)](https://arxiv.org/html/2610.13778v1): search snippets only

