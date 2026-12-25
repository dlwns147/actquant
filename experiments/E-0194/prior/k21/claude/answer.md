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
