# Codex: GO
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

# Claude: GO
```
VERDICT: GO
What is left is measurement: GGA's best low-budget setting still trails its own high-budget setting by 2.0 pts on 4B (69.83 vs 71.83), with 4.61% of 4B responses hitting the 100K cap (arXiv 2610.39931 Tab.1, §5.2). Whether a cost based on confident or closing tokens changes GGA's per-head widths and recovers any of that loss is size unknown, so that check is the first measurement.

Closest works
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2 Eq.8: per-head cost C=(1/2N)Σ‖G^wb⊙ΔS^(b)‖², from "the sum of the 2047 next-token cross-entropies", over 32 WikiText-2 segments, solved by DP under a bit sum with 32 FP16 heads. It shares the fixed-text, per-head, budgeted allocation. It differs at the cost step and the validation step: tokens are weighted uniformly, and no held-out check ties the cost to caps or loops (§5.2: long outputs "require further study"). Note that the gradient of cross-entropy vanishes where p≈1, so this cost barely sees confident tokens until they have already dropped. That is exactly the difference this plan tests.
- RTAQ, arXiv 2611.37751 (2026-11), §3/Fig.5b: experts "activated on at least a fraction τ of the closing positions" are held at higher precision, the rest go to a knapsack. Fisher leaves "39% of 𝒫 outside its top 10%". This is the same idea of a separate termination rule, but for MoE weights, not state heads. Without the protection, LiveCodeBench length goes 37.5K→43.1K (Fig.2b).
- Cannot Forget, Cannot Stop, arXiv 2612.29580 (2026-12), §4.3: "slowest 10% in fp32 removes most… random 10% removes none". App.D: log p(</think>) at the FP32 stop falls by −1.46 nats. It shares the observation that the closing probability drops on fixed text. It is bf16 only and proposes no low-bit allocation.
- ReQAT, arXiv 2606.15682 (2026-06), §3.2: "injecting noise on low-entropy token predictions causes a large drop in accuracy". It shares the confident-token damage. It covers weights and QAT, not state allocation.

Ids
2610.39931 part (cost step) | 2612.29580 part (observation, no allocation) | 2611.12127 part (observation, 16-bit) | 2611.37751 part (termination rule, MoE) | 2606.15682 part (confident tokens, weights) | 2609.38169 different (readout Gramian, untargeted) | 2609.30950 different | 2610.29545 different | 2611.38968 different (uniform widths) | 2612.21564 different (KV) | 2612.07603 different | 2609.38166 different | 2610.15139 different (per layer) | 2612.28739 different (rank) | 2611.07552 different (rank) | 2607.11317 part (monitor, not allocation) | 2606.19558 part (KLD silent zone, validation step) | 2605.05561 different | 2612.12635 different (forced stop) | 2606.02011 different | 2611.14418 different (weights, per step) | 2405.00632 part (confidence drop, weights) | 2505.18610 different (KV) | QBitDelta (Research Square rs-12098009) different (KL, checkpoints), seen only in a listing, page would not open | 2606.00206 different (entropy markers), seen only in a listing | RATIO 2609.39801, seen only in a listing

Is the need real?
Yes. Anyone running a GDN hybrid with low-bit state under a byte cap meets it. Today they use GGA+PW, which gives up 2.0 pts on 4B and 4.61% caps at @44. GGA's own text leaves the cause of long outputs open. RTAQ shows that cost averaged over ordinary tokens misses the components that decide termination, but only in MoE weights.

Strongest baseline
GGA@44+PW-S8 (Eq.8 cost, DP, FP16 heads), at equal packed bytes and with the deployed codec. Add an RTAQ-style protection of closing positions as a second baseline, and the slowest-heads-first rule (2612.29580) as a cheap control.
```

Sources:
- [GGA+PW, arXiv 2610.39931](https://arxiv.org/html/2610.39931v1) (full text opened; last ~21K characters not read)
- [RTAQ, arXiv 2611.37751](https://arxiv.org/html/2611.37751) (opened; Appendix H not read)
- [Cannot Forget, Cannot Stop, arXiv 2612.29580](https://arxiv.org/html/2612.29580)
- [ReQAT, arXiv 2606.15682](https://arxiv.org/html/2606.15682)
- [QBitDelta, Research Square](https://www.researchsquare.com/article/rs-12098009/v1) (would not open)
- [arXiv 2606.00206](https://arxiv.org/abs/2606.00206), [RATIO arXiv 2609.39801](https://arxiv.org/pdf/2609.39801) (seen only in listings)

