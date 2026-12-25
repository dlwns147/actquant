```
VERDICT: GO
Unmeasured: how much cancelling or reinforcing between recurrent-state heads,
and across the token schedule, a per-head additive DP/ILP misses at a fixed
byte budget on a GDN hybrid. Nobody has measured this; the head-pair
additivity index is the first measurement. The KV×state part is already
measured as small: +0.029 nats [0.009, 0.049], about 3% of joint loss at 0.8B,
−0.002 at 9B (2611.38968 §7.1).

Closest works
- CLADO, arXiv:2307.05657 (Jul 2023, DAC'25). Sec. 4.2 splits the Taylor
  expansion into per-layer and cross-layer terms, measures the signed pair term
  Ω_ij from loss differences, applies a PSD projection ("a small sensitivity
  set can introduce measurement errors, making it indefinite") and solves an
  IQP under a size budget. Table 1, ResNet-34 at 10.13 MB: 62.59 vs 54.47
  without cross terms, HAWQ 56.86. It already has the core (a non-additive
  price searched by IQP). It differs in using a second-order term with the
  gradient dropped (Sec. 4.1), PSD projection instead of held-out shrinkage,
  weights only, and no time schedule.
- CASA, arXiv:2609.25916 (Sep 2026). §4.2: "retain off-diagonal Fisher blocks
  only between adjacent layers". Table 5, Llama-3-8B at 2.25 BPW: 28.15 PPL
  self-only vs 22.41 with cross terms. Same idea for LLM weights; no KV, state
  or schedule.
- Joint KV/state, arXiv:2611.38968 (Nov 2026, HTML). Uniform width per memory.
  "The two memories can be allocated almost independently" (§7.1). It leaves
  per-head allocation open ("We leave a mixed-precision scheme to future
  work", §7.2).
- LoReS, arXiv:2611.01864 (Nov 2026, HTML read to 100k chars). §4.3 Prop. 3:
  RTN cross terms across steps "can reinforce or cancel"; Fig. 3d shows them
  mostly positive under RTN and near zero under SR. Allocation (§4.2) promotes
  the slowest-decaying half of heads, a ranking. Cross-head terms not analysed.

Ids
2307.05657 same core (IQP over signed pair terms) | 2611.38968 part (KV×state measured, small) | 2611.01864 part (cross-step terms; SR removes them in expectation) | 2609.25916 part (cross-layer, weights only) | 2611.35589 different (assumes cross terms negligible) | 2502.04420 different (additive screen) | 2610.25431 different (black-box search) | 2509.08315 different | 2607.28699 part (cross-layer cancellation observed, not priced) | 2610.15139 / LCFM-173810 part (feedback loop = the exclusion step) | NeurIPS2026-156960 part (first-order theory under-predicts flips 3.5–454×) | 2611.37751 part (signed first-order mean ≈ 0, noise-dominated) | OpenReview:34VlQmtqkM part (non-additive composition, MAE 1.10 vs additive 1.55) | 2606.27510 part (interaction effects) | 2208.11580 different (additive DP) | 2607.00908 different | 2505.18610 part (progressive lowering) | 2608.23599 part (one-way demotion) | 2603.08727 part (online demotion) | 2611.26322 part (signed first-order gap, PDE) | 2612.28739, 2611.07552, 2610.39418, 2611.28318, 2612.07603, 2612.29580 different

Is the need real
Yes. Hybrid serving needs per-head state and KV widths under a byte cap. Today
people use uniform per-memory widths (2611.38968), decay ranking (LoReS, DAMP)
or per-head additive scores (QBitDelta), all of which assume additivity. The
evidence that cross terms matter is from weights: CLADO +8 points, CASA −5.7
PPL. In the state, the KV×state term is about 3%, so any gain would have to
come from head×head and schedule terms. Also, the signed first-order mean is
about zero and noisy (RTAQ), and first-order theory under-predicts flips. So a
first-order price needs the held-out check before anything else.

Baselines a plan must beat at the same packed bytes
(1) A per-head additive DP/ILP over measured per-head losses.
(2) CLADO-style measured pairwise IQP, which is the direct non-additive rival.
(3) Stochastic rounding at the same width, which removes cross-step terms in
    expectation (Prop. 3).

Only seen in search listings: QBitDelta (Research Square rs-12098009), DAMP
2608.27513, CoopQ 2509.15455 (Shapley cross-layer; the PDF would not open).
The 2611.38968 PDF would not open; I used the HTML.
```
