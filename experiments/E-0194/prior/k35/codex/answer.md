```text
VERDICT: GO — Whether finite, joint write-error measurements on confident recall tokens improve fixed-memory head allocation over gradient-based allocation remains open, size unknown. Measure that advantage first.

THE DECISION

1. Select recall-dependent calibration sequences and positions where the full-precision model is confident.
2. Inject actual codec errors into individual recurrent heads and groups against a low-damage background.
3. Measure subsequent probability loss and infer vulnerability, including interactions.
4. Allocate head precisions under a fixed runtime-memory budget.
5. Check whether those allocations preserve held-out recall during persistent quantized execution.

CLOSEST WORKS — full texts opened

GGA, October 2026
https://arxiv.org/pdf/2610.39931
Appendix C.1, p.19: “We then quantize the entire accumulated state of only the target head once, reconstruct it in FP32, and replay the fixed sequence”
This already implements the central single-head intervention across 768 heads and four integer precisions. Appendix C uses subsequent 256-token KL diagnostically. Equation 8 allocates using squared writeback gradients. Crucially, GGA’s mean isolated KL is 0.21% worse than STEP’s despite substantially better task performance.

Beyond the Calibration Window, December 2026
https://arxiv.org/pdf/2612.12939
Table 5, p.12: “States are quantized at every token, including the prompt.”
At equal state bits, GDN-1.3B retrieval rises from 35.22 to 37.64 with longer GGA calibration. Corrected short-window GGA reaches 36.63. This establishes practical allocation sensitivity and supplies a strong comparator.

KVSteer, December 2026
https://arxiv.org/pdf/2612.40477
Appendix C.3, Table 8: “The functional gain of the same layer group varies with the precision configurations of other layer groups and can even reverse sign.”
Evaluates conditional group effects and searches budget-preserving swaps using output KL. Uses MoE attention caches and layer groups.

STEPQuant, September 2026
https://arxiv.org/pdf/2609.38169
Appendix C, p.24: “Qwen uses a multiple-choice dynamic program over candidate precisions and remaining budget.”
Same allocation decision using lifetime-weighted reconstruction distortion.

DAMP, August 2026
https://arxiv.org/pdf/2608.27513
§5.1: “We use the same count across layers and heads to maintain a uniform memory layout”
Protects channels using actual quantization errors weighted by subsequent decay.

LOCAL CANDIDATE IDS — full text above, otherwise listing/notes only

2610.39931 | part | Single-head codec injection already demonstrated, diagnostic only.
2612.12939 | part | Retrieval-tested head-bit allocation using corrected gradients.
2609.38169 | part | Fixed-budget head allocation using lifetime.
2608.27513 | part | Decay-weighted channel allocation.
2609.30950 | part | Readout Gramian substitutes for predictive damage.
2611.07552 | part | Allocates recurrent ranks by covariance.
2610.36617 | part | Spectral state-rank allocation.
2602.04852 | part | State-channel selection and recovery training.
2608.30386 | part | Decay-based state compression.
2611.01864 | part | Temporal error interactions without allocation.
2610.15709 | part | Preserves recurrent updates through codec design.
2611.38968 | part | Joint runtime quantization with uniform state precision.
2609.38166 | different | Changes write frequency.
2610.29545 | different | Periodic state encoding.
2610.15139 | different | Scale-feedback mechanism.
NeurIPS2026-LCFM-173810 | different | Same scale-feedback study.
NeurIPS2026:173810 | different | Same scale-feedback study.
2609.04490 | part | Recurrent writeback damage.
2612.29580 | part | Rounding-induced state failure.
2611.12127 | part | Recurrent precision changes generation.
github:Jeevash23/inside-deltanet-hybrids | part | Memory wiping and copying interventions.
2612.23920 | part | Recurrent-to-attention retrieval interventions.
2609.32942 | part | Hybrid retrieval attribution.
2609.04434 | part | Memory-component interventions.
2026.findings-emnlp.2061 | part | Same memory-component study.
2612.20573 | part | Isolates recurrent recall.
2611.32969 | part | Recall calibration and capacity.
2404.15574 | part | Retrieval-head localization and ablation.
2606.21249 | part | Retrieval-head intervention.
2604.01094 | part | Induction-head causal effects.
2504.03022 | part | Induction pathways.
2606.07560 | part | Opposing head contributions.
2610.18674 | part | Shared head interventions.
2611.41395 | part | Retrieval-head memory selection.
2510.08525 | part | Learned head-history allocation.
2609.02029 | part | Budgeted head residency.
2609.32663 | part | Joint head-distance retention.
OpenReview:Ha1JYBbjAn | part | Isolated and joint KV precision damage, teacher-forced loss. Listing only, OpenReview PDF blocked.
OpenReview:yjr2jX41qO | part | Retrieval-sensitive KV channel protection.
2502.04420 | part | Layer sensitivity and whole-cache search.
2607.23047 | part | Sensitivity under multiple precision backgrounds.
2612.21564 | part | Coupled codec precision evaluated by KL.
2609.24298 | part | KL-guided KV bit-rank allocation.
2610.18642 | part | Gradient-based cache allocation.
2506.08018 | part | Gradient-based layer precision.
2605.06675 | part | Separable rate-distortion allocation.
2605.08317 | part | Joint eviction and precision.
2606.24033 | part | Retrieval-oriented positional bit allocation.
2612.22714 | part | Query-weighted distortion.
2610.06479 | part | Future-logit KL for eviction.
2610.22130 | part | Output perturbation for eviction.
2605.03562 | part | Model-visible distortion correction, withdrawn.
2505.18610v2 | part | Calibrated progressive KV precision.
2505.18610 | part | Earlier PM-KVQ version.
2609.24322 | part | Retrieval-gap-guided precision.
2604.13440 | part | Isolated predictive KL sensitivity.
2609.26173 | part | One-component quantization damage.
2609.01587 | part | Restoration-based damage attribution.
2609.33923 | part | Isolated versus propagated sensitivity.
2609.25916 | part | Cross-layer allocation refinement.
2607.00908 | part | Task-conditioned sensitivity allocation.
2504.07389 | part | Task-circuit gradient localization.
2605.18475 | part | Learned global weight allocation.
2611.35589 | part | Fisher-based compression allocation.
2611.28318 | part | Equal-byte allocation search.
2608.21019 | part | Confidence-aware calibration selection.

NEED AND COMPARISON

Deployment researchers already allocate recurrent precision using GGA and STEPQuant. GGA Table 1 reports Qwen3.5-4B seven-task averages of 69.83 versus 63.67 with the same pure-write window. Table 3 charges approximately 5.78–5.79 effective bits.

Compare against long-window and corrected GGA with identical codec, window, packed bytes and calibration compute. Include KVSteer-style conditional swaps, isolated KL, and confidence-unfiltered controls. The decisive measurement is held-out recall improvement under persistent writes. The isolated-KL ranking reversal makes that experiment essential.
```