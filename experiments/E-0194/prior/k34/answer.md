# Codex: GO
```text
VERDICT: GO
Whether repeated single-head codec replay scored by high-confidence probability loss improves generated answers over GGA at equal resident bytes remains open. Size unknown.

STEPS
1. Record confident next-token predictions from the exact model.
2. Quantize every write of one recurrent head at each candidate width, carrying its resulting errors forward through fixed text.
3. Measure probability lost on those predictions, sum isolated head costs within each text, then average texts equally.
4. Minimize this additive objective by integer programming under a byte cap.

CLOSEST WORKS — full texts opened

Huang et al., GGA, October 2026
https://arxiv.org/html/2610.39931v1
Appendix C.1: “We then quantize the entire accumulated state of only the target head once, reconstruct it in FP32”. C.2 averages subsequent KL equally over questions. This nearly anticipates steps 1–3, but uses a single intervention for diagnosis. Equation 8 prices allocation using gradient-weighted residuals. Equations 10–11 already solve global discrete allocation.

Kotlar, October 2026, implementation report
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“Every other head remains BF16.” Under “Allocating precision under a calibration budget”: “The budget limits the accumulated single-head scores.” Direct isolated output measurements drive additive allocation, using ordinary KV, mean KL and greedy transitions. Estimated aggregate KL 0.009986 versus held-out joint KL 0.001528 illustrates the interaction concern.

STEPQuant, September 2026
https://arxiv.org/html/2609.38169v1
§3.2: “This objective accounts for both the magnitude of quantization error and how long it persists through subsequent updates.” Proposition 1 and Appendix B establish propagation. Allocation estimates lifetime-weighted distortion, without directly measuring confident output loss.

TASA, July 2026
https://arxiv.org/html/2607.00908v1
Appendix, Stage 2: “For each of the L layers, we quantize it to |B| candidate bit-widths and evaluate the three objectives”. Algorithm 1 uses ILP. Direct candidate profiling and step 4 already exist for weights using task losses.

AMQ, September 2025
https://arxiv.org/html/2509.12019v1
Appendix G: “Layers are first ranked by JSD sensitivity”. Tables 11–12 compare discrete searches. Weight allocation uses distribution divergence and joint search.

ON-FILE IDS — remaining entries are listing-only unless opened above
arXiv:2610.39931 | part | single injection, gradient allocation
arXiv:2609.38169 | part | lifetime-weighted state distortion
arXiv:2607.00908 | part | measured weight sensitivity and ILP
arXiv:2509.12019 | part | JSD and configuration search
arXiv:2608.27513 | part | decay-based recurrent precision
arXiv:2609.30950 | part | Gramian-based recurrent precision
arXiv:2611.07552 | part | covariance-based head ranks
arXiv:2612.28739 | part | retained-energy head ranks
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2610.15139 | part | recurrent feedback and layer allocation
NeurIPS2026-LCFM-173810 | part | same feedback study
NeurIPS2026:173810 | part | same feedback study
arXiv:2611.01864 | part | repeated rounding-error interactions
arXiv:2611.38968 | different | uniform widths with error feedback
arXiv:2610.15709 | different | preserves updates through codec changes
arXiv:2609.38166 | different | buffers recent writes
arXiv:2609.39185 | different | changes rounding
arXiv:2610.29545 | different | periodic state encoding
arXiv:2608.30386 | different | decay-based checkpoints
arXiv:2612.12939 | part | finite-window Fisher pruning
arXiv:2610.18642 | part | additive gradient-priced KV allocation
arXiv:2609.24298 | part | attention-KL bit/rank allocation
arXiv:2605.08317 | part | KV rate-distortion allocation
arXiv:2605.06675 | part | separable KV distortion
arXiv:2608.23599 | part | attention-weighted precision demotion
arXiv:2612.22714 | part | query-weighted score distortion
arXiv:2606.24033 | part | rotational KV bit allocation
arXiv:2610.19605 | part | pair-norm KV sensitivity
arXiv:2506.08018 | part | gradient-ranked KV layers
arXiv:2502.04420 | part | layerwise KV sensitivity search
arXiv:2610.25431 | part | multiobjective cache search
arXiv:2509.08315 | part | evolutionary cache search
arXiv:2609.02029 | part | head residency decisions
arXiv:2610.06479 | part | future-logit KL eviction
arXiv:2612.21564 | part | cross-loop codec KL allocation
OpenReview:Ha1JYBbjAn | part | head interactions and scale timing, PDF blocked
OpenReview:34VlQmtqkM | part | composes isolated margin effects
OpenReview:yjr2jX41qO | part | retrieval-channel precision
arXiv:2604.13440 | part | isolated forward-KL sensitivity
arXiv:2511.06516 | part | task-prompt KL sensitivity
arXiv:2609.25916 | part | Hessian knapsack and joint refinement
arXiv:2605.18475 | part | reconstruction-based global allocation
arXiv:2607.23047 | part | upstream-plan sensitivity
arXiv:2611.35589 | part | Fisher compression allocation
arXiv:2609.33923 | part | random-probe sensitivity
arXiv:2611.07217 | part | tile-level gradient pricing
arXiv:2611.28318 | part | equal-byte NLL search
arXiv:2611.37751 | part | termination-aware Fisher knapsack
arXiv:2608.30564 | part | joint model-level selection
arXiv:2607.17568 | part | finite interventions and cross-module terms
arXiv:2610.00694 | different | measures decision flips
arXiv:2606.19558 | different | evaluates fidelity rankings
byteshape-2026-07 | different | evaluates fidelity rankings
arXiv:2407.09141 | different | measures correctness flips
HF:Jakevin/kev-d3-paper-v9.1 | part | measured weight sensitivity at equal size

NEED AND DECISIVE TEST
Hybrid-model inference engineers already face this choice. GGA Table 7 reports Qwen3.5-4B seven-task scores of 69.83 versus STEPQuant’s 63.67 with PW-S8 at 5.784 versus 5.790 bits/value. That 6.16-point difference establishes allocation matters, not the proposed gain.

Compare against GGA+PW-S8 using identical codecs, candidate widths, calibration texts and measured resident bytes. Include repeated-replay KL and JSD with the same solver. Measure paired held-out generated accuracy, output length and calibration cost. Test whether isolated scores predict joint damage. Equal-text averaging and integer optimization alone provide no novelty. The substantive uncertainty is whether confident-token losses identify consequential recurrent failures while overlooking fewer fragile decisions near ties.
```

# Claude: GO
```
VERDICT: GO — no one has chosen GDN head widths by the actual measured output loss of a single head's codec error, so nobody knows whether this beats GGA's Eq. 8 gradient price at equal bytes (size unknown). The first measurement is that comparison at matched bytes.

Steps: (1) write one head's real codec residual at every step of a calibration text; (2) score the probability lost at tokens the FP model is sure of; (3) sum over heads, weight each text equally; (4) solve an integer program under a byte cap.

Closest works:
- GGA, arXiv 2610.39931 (2026-10), §3.1: "For each head, we introduce one quantization perturbation to its state, hold subsequent token inputs fixed … measure the KL divergence". This gives I_u, which is only a diagnostic (Fig. 1). The allocation uses Eq. 8, a squared-adjoint × residual² price, solved by global DP. Shares steps 1, 3, 4. Differs at step 2: the measured cost never drives allocation, and the metric is KL. Result: GGA+PW 69.83 vs STEP+PW 63.67 (4B).
- STEPQuant, arXiv 2609.38169 (2026-09), §3.2: "each unit u is an entire head in Qwen". Cost = reconstruction distortion × a lifetime weight taken from gate retention, Eq. 6–8. Differs at step 1: error growth is modelled, not run through the text.
- Low-Bit Recurrent States, arXiv 2609.30950 (2026-09), §3: closed-form decay/range cost; for GDN "only decay determines widths". §4: 2-bit decay allocation gives excess NLL 0.219 vs 0.057 for the uniform block quantizer. So an analytic proxy can lose to uniform. Differs at steps 1–2.
- ReQAT, arXiv 2606.15682 (2026-06), abstract: "FP4 failures concentrate on low-entropy tokens", Fig. 2d/e. This supports step 2, but for weights, and nothing is allocated.
- KL Lens, arXiv 2604.13440 (2026-04): forward-only KL with one layer quantized at a time, for SSM hybrids. Weights only, threshold split, no byte-capped solver.
- QBitDelta, Research Square rs-12098009 (2026-12): per-head GDN widths from error surviving to later queries; −66% KL vs uniform 4-bit. Seen only in a listing; the full text did not open. Must be read before planning.

On-file ids:
2610.39931 part (step 2) | 2609.38169 part (step 1) | 2208.11580 OBC part (measured per-layer loss + DP; no recurrence) | 2611.07552 SPARE part (per-head ranks by covariance) | 2612.29580 part (heads kept FP32 by slowness; log p(</think>) at the FP32 stop measured; 16-bit) | 2609.24298 KV-COBRA part (DP cut the summed surrogate 12–16% but PPL rose ~0.5 → step-3 additivity risk) | 2509.12019 AMQ part (measured JSD, search) | 2611.28318 part (measured NLL, equal bytes) | 2607.00908 TASA part (ILP on layer scores) | 2611.37751 RTAQ part (Fisher knapsack) | 2609.24322 part (top-1 gap drives allocation, retrieval) | 2605.02404 part (EAR metric only) | 2610.00694 part (flips ≈ TV) | 2608.06564 part (margin model) | 2610.15139 different (per layer) | 2611.38968 different (uniform widths) | 2610.15709 different (rounding rule) | 2612.28739 different (rank) | 2611.12127, 2612.07603, 2611.01864, NeurIPS2026:173810 different (no head allocation) | rStation/1, 2611.14418 different.

Need is real: anyone serving a hybrid like Qwen3.5 at a state-byte cap. Today they use GGA/STEP-style proxy-priced DP. The gap between the two proxies (≈6 pts) and proxies losing to uniform show the choice of cost changes accuracy.

Baseline to beat: GGA Eq. 8 + DP with PW, at matched persistent bytes (b_eff, Eq. 26). Also include an arm that allocates from GGA's own measured single-head KL (I_u), to isolate the effect of step 2.

Not opened: QBitDelta full text, DAMP, PACE (listing only); the last ~20% of the GGA/STEPQuant HTML (appendices).
```

Sources: [GGA](https://arxiv.org/html/2610.39931) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950) · [ReQAT](https://arxiv.org/html/2606.15682) · [KL Lens](https://arxiv.org/html/2604.13440) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [DAMP](https://arxiv.org/html/2608.27513) · [PACE](https://arxiv.org/pdf/2610.29545)

