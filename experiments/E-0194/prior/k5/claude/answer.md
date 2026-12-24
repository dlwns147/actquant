I found no published method that matches this exact combination, but every part of it exists separately in other work. My verdict is GO; the full answer is below.

```
VERDICT: GO — The best existing per-head state allocator (GGA+PW at @44) still lets 4.61% (4B) / 2.44% (9B) of responses hit the 100K cap, plus 0.46% / 0.10% repetition stops (arXiv:2610.39931 §5.2, Table 8). It ranks heads only by next-token loss. Whether ranking heads by their effect on stopping recovers those failures at 2–8 bit is size unknown, so that is the first measurement.

Closest works
- 2610.39931 GGA+PW (2026-10, HTML read to 100k chars). Shares the per-head next-token step. §4.2.1: "Adjoint propagation includes the forgetting term and key-selective correction". Widths {2,4,6,8} per head, set by DP; calibration is 32×2048 WikiText-2 segments. Differs at the stopping step: there is no termination term. §6 says: "The mechanisms behind excessively long outputs … require further study."
- 2612.29580 Cannot Forget, Cannot Stop (2026-12, HTML read; Table 11 cut off). Shares the forgetting→stopping step. §4.3: "Keeping the slowest 10% in fp32 removes most of the degradation, whereas keeping a random 10% in fp32 removes none." In a replay of fixed fp32 text, bf16 lowers log p(</think>) at the fp32 stop by 1.87 nats (App. D). Differs: bf16 only, heads ranked by lost-update share rather than stop sensitivity, and the stop measurement is pooled over all heads, not per head.
- 2611.37751 RTAQ (2026-11, HTML read to 100k chars). Shares the two-signal design: termination-critical parts are pinned at 3 bits and the rest get a Fisher next-token knapsack. Its §5.2 finds that Hessian, NLL and Fisher criteria "rank these experts poorly". Differs: MoE weights, chosen by routing rate at the token before </think>, not recurrent state.
- 2609.30950 Low-Bit Recurrent States (HTML read). Per-head GDN widths from the weight c_i = Γ̂_i·R̃_i² (decay Gramian). No stop criterion.
- 2608.27513 DAMP (abstract only). Decay-aware FP16/INT8 at the key-channel level.

IDs
near.md:
2611.12127 part (bf16 length, no allocation) | 2611.38968 different (uniform widths) | 2612.28739 different (rank, energy) | 2611.07552 different (rank by covariance) | 2610.15139 different (per layer) | 2611.01864 different | 2606.25519 different | 2605.05561 different | 2607.05316 different (length probe)
near_rest.md:
2612.29580 part (forgetting→stop, 16-bit) | 2610.39931 part (gradient per head) | 2609.30950 part (decay per head) | 2608.27513 part (decay, channel) | 2611.37751 part (termination + Fisher, MoE) | 2611.40077 part (decay→length; weights changed) | 2612.07603 different | 2609.38166 different | 2610.15709 different | NeurIPS2026:173810 different (per-layer allocation adds nothing at 32K) | 2609.39185 different | 2612.11997 different | 2610.19934 different (pruning, steering)
Web only: 2606.00206 (seen only in a listing: quantization noise at uncertain positions causes "wait"-style branches) | 2612.02307 (seen only in a listing)

Is the need real?
Yes. GGA+PW, DAMP and the Cannot Forget paper all report that low-bit or bf16 state lengthens outputs and causes cap hits. Today people protect the slowest heads (by decay or lost updates) or use GGA+PW with an FP8 window. RTAQ is direct evidence that next-token sensitivity misses the components that decide stopping. That is only an analogy here: it was measured on weights, not state.

Baseline a plan must beat
GGA@44+PW-S8 at equal packed bytes, plus a decay-ranked "slowest heads high-precision" arm. Also run GGA alone, so the gain from the stop term is separated from what the FP8 write window already fixes.
```

Sources:
- [arXiv:2610.39931 (GGA+PW)](https://arxiv.org/html/2610.39931)
- [arXiv:2612.29580 (Cannot Forget, Cannot Stop)](https://arxiv.org/html/2612.29580)
- [arXiv:2611.37751 (RTAQ)](https://arxiv.org/html/2611.37751)
- [arXiv:2609.30950 (Low-Bit Recurrent States)](https://arxiv.org/html/2609.30950)
- [arXiv:2608.27513 (DAMP)](https://arxiv.org/abs/2608.27513)
- [arXiv:2606.00206](https://arxiv.org/abs/2606.00206)
- [arXiv:2612.02307](https://arxiv.org/pdf/2612.02307)
