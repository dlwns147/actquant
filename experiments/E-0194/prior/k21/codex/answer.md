```text
VERDICT: GO
Whether protecting confident structural completions reduces generated-answer failures beyond gradient-based recurrent-state allocation at equal memory remains unmeasured. Size unknown.

WHAT TO TEST
1. Replay full-precision trajectories with individual head/width interventions.
2. Measure one-sided probability losses on confident reference tokens, distinguishing structural closers.
3. Validate their ability to predict held-out free-generation failures under the deployed codec.
4. Allocate recurrent-state bits using validated costs, treating reasoning termination separately.

CLOSEST WORKS — full texts opened

GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
§1: “weighting squared candidate quantization residuals coordinatewise with squared gradients.”
Already solves per-head budgeted allocation using future-loss sensitivity. Its calibration objective does not isolate confident structural completions. Appendix D, Table 7, reports Qwen3.5-4B GGA@4+PW-S8 at 5.784 bits/value and 69.83%, versus STEP at 5.790 and 63.67%.

Cannot Forget, Cannot Stop, December 2026
https://arxiv.org/pdf/2612.29580
Table 11: “Change in log p(</think>) at the fp32 stop (nats)”
Identical-prefix replay measures −1.59/−1.87 nats for bf16. Table 1 shows protecting the slowest 10% of heads removes 88% of excess budget hits. This substantially anticipates the termination branch. Head selection uses update loss, without optimizing low-bit structural-token risk.

RATIO, September 2026
https://arxiv.org/pdf/2609.39801
§3.2.1: “retain tokens with positive shifts in both models”
Already compares probabilities under fixed prefixes and validates sensitive tokens on generated trajectories. It penalizes overproduced tokens following weight quantization. The proposed intervention protects underproduced completions through state allocation.

RTAQ, November 2026, revised December
https://arxiv.org/pdf/2611.37751
p.5: “an expert is termination-aware if it is activated on at least a fraction τ of the closing positions.”
Protects closing experts within a bit budget. Removing protection increases LiveCodeBench length from 37.5K to 43.1K. Targets MoE weights.

STEPQuant, September 2026, revised November
https://arxiv.org/pdf/2609.38169
Appendix C.2: “The row-impact-weighted MSE in Equation 18 supplies the head-level distortion term for Lifetime-aware Bit Allocation.”
Already allocates recurrent precision through propagated readout damage.

NEED AND DECISIVE COMPARISON
Hybrid-model serving engineers face a real residual loss. GGA+PW’s 4B seven-task average remains 5.71 points below FP32 (Table 1). That gap establishes need, not recoverability through closure protection.

Compare against GGA+PW at identical packed peak memory, alongside slow-head protection and ordinary token KL. Measure paired answer accuracy, malformed completions and budget hits. Require incremental predictive value beyond confidence alone and termination alone before optimizing allocations.

FILE IDS — remaining entries marked L were assessed from listings only.

2610.39931 | part | gradient-based head allocation
2612.29580 | part | fixed-prefix stop loss and head protection
2609.39801 | part | token shifts and rollout validation
2611.37751 | part | closing-specific precision protection
2609.38169 | part | propagated state distortion allocation
2610.00694 | part | teacher-forced divergence predicts agreement, not task failures
2608.27513 | part | decay-based head precision L
2609.30950 | part | recurrent readout Gramian L
2611.12127 | part | state rounding and stopping failures L
2611.38968 | part | uniform-width state failure and feedback L
2611.07552 | part | heterogeneous recurrent ranks L
2612.21564 | part | calibration KL and held-out allocation L
2607.11317 | part | failure monitoring from trace statistics L
2405.00632 | part | confidence-conditioned quantization damage L
2024.findings-naacl.124 | part | confidence-conditioned damage L
2607.28495 | part | fixed-prefix cache intervention L
2611.22243 | part | token perturbations versus task failure L
2609.26621 | part | directional decision flips L
2609.23125 | part | perplexity versus downstream damage L
2606.00206 | part | hesitation-token shifts and correction L
2606.02011 | part | commitment failures and loop rescue L
2606.02011v2 | part | commitment failures and loop rescue L
2612.11997 | part | nontermination and forced answers L
2605.05561 | part | precision-dependent stopping correction L
2610.19934 | part | termination recovery after pruning L
2609.03633 | part | termination versus clean answer transition L
2611.40077 | part | recurrent decay controls reasoning length L
2612.12491 | part | risk-based early termination L
2606.25519 | part | token inflation and accuracy tradeoff L
2510.08525 | part | rollout-based head selection L
Ha1JYBbjAn | part | matched-cost head precision and scale timing L
2610.06479 | part | future-logit KL for cache eviction L
2610.18642 | part | gradient-weighted cache allocation L
2605.08317 | part | joint cache rate-distortion allocation L
2605.06675 | part | separable cache distortion allocation L
2502.04420 | part | layerwise cache precision search L
2506.08018 | part | gradient-based cache importance L
2612.22714 | part | query-weighted cache distortion L
2610.25431 | part | task-based cache budget search L
2609.25916 | part | end-to-end loss refinement L
2605.18475 | part | global mixed-bit optimization L
2611.28318 | part | equal-byte NLL selection L
2612.12939 | part | memory-aware Fisher pruning L
2611.01864 | different | rounding-error correlation L
2610.15139 | different | scale-state feedback L
NeurIPS2026-LCFM-173810 | different | scale-state feedback L
2609.38166 | different | buffered state writes L
2610.29545 | different | periodic state encoding L
2610.15709 | different | update-preserving rounding L
2609.39185 | different | rounding dither L
2609.04098 | different | weight and activation precision L

No full-text opening failures among the six examined papers. I found no direct test of confident structural-closure losses as a recurrent-head allocation objective.
```