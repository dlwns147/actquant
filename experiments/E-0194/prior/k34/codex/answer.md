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