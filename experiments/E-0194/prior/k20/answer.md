# Codex: GO
```text
VERDICT: GO — Whether allocating recurrent-state bits by measured old-content erasure loss improves generated-answer accuracy over GGA+PW at equal physical memory remains open, size unknown.

Decision sequence
1. On independent reasoning traces with exact states, measure each precision’s per-write destruction of old content and attenuation of updates.
2. Impose that destruction on individual heads and measure excess teacher-forced loss through the final answer.
3. Test joint interventions for nonadditivity, then optimize discrete head precisions under a memory constraint.
4. Compensate updates with three constants per head and independently enforce a thinking deadline.

Closest published work

Huang et al., October 2026, https://arxiv.org/pdf/2610.39931
Appendix C.1: “We then quantize the entire accumulated state of only the target head once, reconstruct it in FP32, and replay the fixed sequence”.
This already does finite head interventions at four widths. However, Appendix C.2 measures 256-token predictive KL for diagnosis. Equation 8 and §4.2 use additive squared-gradient-weighted residuals for allocation. This is the closest precedent.

CLADO, July 2023, https://arxiv.org/pdf/2307.05657
§4.2: “Importantly, (12) and (13) compute all sensitivities by only forward evaluations of DNNs on the small sensitivity set.”
Already estimates individual and pairwise quantization effects and solves an integer quadratic program for layer weights. The interaction/optimization principle is published.

Cannot Forget, Cannot Stop, December 2026, https://arxiv.org/pdf/2612.29580
Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”
Protecting slow heads removes 88% of excess BF16 budget hits. Appendix E directly manipulates memory duration. Crucially, shortening memory can improve accuracy. Preservation alone is therefore an unsafe objective.

Preserving Updates, October 2026, https://arxiv.org/pdf/2610.15709
§3: “It accumulates small updates in a compact low-rank buffer”.
LRB and directional rounding address weakened writes through different mechanisms.

Think-Budget, December 2026, https://arxiv.org/pdf/2612.12635
§4: “If it closes its thinking phase before B is reached, Think-Budget does nothing.”
The independent deadline is published.

Need and decisive comparison

Hybrid-model serving has a demonstrated accuracy problem. Huang Table 1 reports Qwen3.5-4B seven-task averages of 75.54% FP32, 63.67% STEP+PW and 69.83% GGA+PW at nominal four bits. Appendix B.5 charges 5.784 actual bits/value for GGA+PW. The remaining 5.71 points against FP32 are not an estimate of recoverable allocation gain.

First measure paired generated accuracy against GGA+PW with identical packed memory, codec, compensation and deadline. Separately ablate finite scoring, interactions and compensation. Check whether erasure scores predict actual precision swaps.

File IDs (unquoted entries assessed from listings unless otherwise indicated)

arXiv:2610.39931 | part | finite diagnostic, gradient allocation
arXiv:2609.38169 | part | lifetime-weighted distortion and discrete allocation
arXiv:2608.27513 | part | decay-based channel allocation
arXiv:2609.30950 | part | propagated readout distortion
arXiv:2612.29580 | part | calibrated memory interventions and head protection
arXiv:2611.12127 | part | precision-induced stopping failure
arXiv:2611.40077 | part | direct decay intervention
arXiv:2610.15709 | part | update preservation
arXiv:2611.38968 | part | residual feedback at uniform widths
arXiv:2609.04490 | part | writeback loss and feedback
arXiv:2611.01864 | part | accumulated rounding errors
arXiv:2610.15139 | part | scale-state feedback
NeurIPS2026-LCFM-173810 | part | same scale-feedback study
NeurIPS2026:173810 | part | same scale-feedback study
arXiv:2609.39185 | part | writeback dithering
arXiv:2610.29545 | part | periodic rounding
arXiv:2610.39418 | part | recurrence-preserving rotation
arXiv:2612.12939 | part | memory-corrected Fisher pruning
arXiv:2611.07552 | part | heterogeneous recurrent ranks
arXiv:2610.36617 | part | spectral rank allocation
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2612.07603 | different | compresses resting states
arXiv:2612.08134 | part | state clearing after ingestion
arXiv:2612.23920 | part | recurrent memory intervention
arXiv:2609.33093 | part | causal state replacement
arXiv:2609.04434 | part | recurrent causal localization
2026.findings-emnlp.2061 | part | same localization study
arXiv:2606.27510 | part | intervention interactions
OpenReview:Ha1JYBbjAn | part | isolated KV sensitivity and interactions, listing only, PDF blocked by browser verification
arXiv:2502.04420 | part | measured KV sensitivity and joint search
arXiv:2610.18642 | part | additive KV allocation
arXiv:2506.08018 | part | gradient-based KV allocation
arXiv:2605.08317 | part | rate-distortion KV allocation
arXiv:2605.06675 | part | rate-distortion precision selection
arXiv:2609.25916 | part | cross-layer loss refinement
arXiv:2605.18475 | part | global weight-bit optimization
arXiv:2611.35589 | part | Fisher-weighted allocation
arXiv:2611.37751 | part | stopping-sensitive expert precision
arXiv:2612.12635 | part | independent deadline
arXiv:2610.19934 | part | stopping recovery after pruning
arXiv:2605.05561 | part | bit-dependent reasoning budgets
arXiv:2609.04098 | different | quantizes weights and activations
arXiv:2605.22791 | different | architectural erase/write separation
arXiv:2605.22791v2 | different | same architectural intervention
```

# Claude: GO
```
VERDICT: GO
Nobody has published whether a head ranking from a finite, non-gradient intervention on the loss of later tokens gives a better per-head width plan at equal state bytes than the gradient cost of GGA (2610.39931). Size unknown. The first measurement to make is the change in plan and in accuracy between the two, at @44 and @55, on Qwen3.5-4B.

Closest works
- GGA+PW, arxiv.org/html/2610.39931 (2026-10), opened in full. It shares a per-head width plan from a candidate set under a sum constraint, solved by "global dynamic programming" (§4.2.3), plus 32 FP16 pivot heads. It differs at the observation step. Its cost is a gradient-weighted residual on the reference trajectory, which the paper calls "an additive risk proxy" (§1). §3.1 does run a finite test: "one quantization perturbation to its state, hold subsequent token inputs fixed, and measure the KL" and finds "the STEPQuant allocation does not increase consistently with this measured sensitivity." That test is only a diagnostic. GGA is never checked against it, and head interactions are never tested.
- Cannot Forget, Cannot Stop, arxiv.org/html/2612.29580 (2026-12), opened in full. It ranks heads by the measured share of updates that bf16 discards. "Keeping the slowest 10% in fp32 removes most of the degradation", Table 1: 88% [77,99]; "a random 10% … removes none." It differs on width (16-bit only), and the decision is about protecting heads, not allocating bits by integer program.
- Lost in Rounding, arxiv.org/html/2611.12127 (2026-11), opened in full. Table 5: the band of heads gives F_log 1.03, while the top-teacher-forced-KL octiles give 0.59. §9 says teacher-forced KL "ranked head groups differently from their closed-loop effect." It differs on width (bf16 with stochastic rounding) and has no byte budget.
- STEPQuant, arxiv.org/html/2609.38169 (2026-09), opened in full. It uses an analytic lifetime weight L_u·d_u(b) and an additive budget (Eq. 8). It makes no finite intervention.
- QBitDelta, Research Square rs-12098009. I saw only a search listing; the page would not open. It is a per-head budget scored by how far error persists to later queries, with KL −66% against uniform 4-bit.

Ids from the files
2610.39931 part (cost step) | 2609.38169 part (cost step) | 2612.29580 part (head choice by measured update loss; 16-bit) | 2611.12127 part (finite closed-loop ranking; no budget) | 2608.27513 DAMP part (decay ranking, INT8/FP16) | 2609.30950 part (Gramian weights) | 2610.15709 BDR different (rounding rule) | 2611.01864 different (error analysis) | 2610.15139 / NeurIPS2026:173810 part (learned per-layer allocation worth no more than dropping the state at 32K: a negative prior) | 2610.29545 PACE different (codec) | 2611.38968 different (uniform widths) | 2612.07603 different (slot policy) | 2611.07552 SPARE part (finite rank allocation, no gradient arm) | 2612.28739 FastRebase part (energy-based ranks) | 2602.04852 part (gradient comparator was about equal on perplexity) | github inside-deltanet-hybrids part (finite wipe per layer, not per head, not seen) | 2611.37751 RTAQ part (Fisher knapsack, MoE weights) | 2611.35589, 2609.25916 CASA, 2607.00908 TASA different (allocation for weights) | 2612.12939 part (correction to Fisher, pruning)

Is the need real?
Yes. GGA@44+PW reaches 69.83 (4B) and 78.63 (9B), and §6 says "some responses still reach the token limit." Two opened papers show that rankings from local or teacher-forced costs miss what matters in closed-loop generation. Anyone deploying today uses GGA's gradient cost or a decay-based ranking. Old caveats: summed per-unit finite costs have long been used for weight bits (ZeroQ-style KL per layer; I saw only its abstract, which does not confirm this), so the integer program and finite cost are not new on their own. The three constants per head for decay resemble "Li et al." (cited in 2612.29580; not opened). Stopping is out of scope.

Strongest method to compare with
GGA+PW at the same packed bytes, including scales and pivots. Add, as a second arm, the head ranking by measured update loss from 2612.29580 carried over to low bits.
```

Sources: [GGA+PW 2610.39931](https://arxiv.org/html/2610.39931) · [2612.29580](https://arxiv.org/html/2612.29580) · [2611.12127](https://arxiv.org/html/2611.12127) · [STEPQuant 2609.38169](https://arxiv.org/html/2609.38169) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [ZeroQ 2001.00281](https://arxiv.org/abs/2001.00281) · [PACE](https://arxiv.org/pdf/2610.29545) · [2611.38968](https://arxiv.org/pdf/2611.38968) · [2609.30950](https://arxiv.org/pdf/2609.30950) · [DAMP](https://arxiv.org/pdf/2608.27513)

