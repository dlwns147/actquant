# Codex: GO
```text
VERDICT: GO — Whether separating stopping sensitivity from write sensitivity improves generated-answer accuracy over GGA+PW at equal runtime memory remains open. Size unknown. Measure this first.

THE PROPOSED STEPS
1. Replay fixed reasoning text and perturb forgetting separately in each recurrent head. Estimate the change in the probability of closing reasoning.
2. Weaken writes separately and estimate ordinary next-token loss.
3. Combine both costs to allocate head widths before generation. Evaluate freely generated answers under a memory constraint.

CLOSEST WORKS — full texts opened

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), Dec 2026. Appendix D, Table 11, “Change in log p(</think>) at the fp32 stop (nats)”. Stretching the slowest tenth’s memory changes this by −0.60 nats on Qwen3.5-9B. Table 1 shows protecting that tenth removes 88% of excess budget hits. Nearly establishes step 1, but selects groups by decay and never jointly prices writes.

[Low-Bit GDN](https://arxiv.org/pdf/2610.39931), Oct 2026. §4.2.1, “On an unquantized calibration trajectory, we use the next-token language-model loss”. GGA globally allocates head widths using squared gradients and candidate writeback errors. Covers step 3 and much of step 2, without separating forgetting from writes.

[RTAQ](https://arxiv.org/pdf/2611.37751), Nov 2026, revised Dec. §3.2, “an expert is termination-aware if it is activated on at least a fraction τ of the closing positions.” Combines closing-token protection with ordinary loss allocation for MoE weights. Appendix Table 6 shows termination rising from 85.2% to 90.1% at 2.02 bits. Strong conceptual precedent.

[DAMP](https://arxiv.org/pdf/2608.27513), Aug 2026. Calibration, p.8, “observed decay factors over the next H = 256 updates”. Combines decay and quantization error to protect channels, without estimating stopping effects.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), Nov 2026. p.4, “every decay rate by one factor, shared by all heads”. Table 3 establishes causal length effects, without allocating precision.

NEED AND DECISIVE COMPARISON

Hybrid-model operators need compact live states that preserve reasoning. Compare against GGA@4+PW-S8 with identical codec, window and actual bytes. Tables 1, 7–8 show 4B scores 69.83 versus FP32 75.54 at 5.784 bits/value, yet cap hits are already 4.61% versus 4.54%. The 5.71-point deficit is real. Its attribution to stopping is unproven. Test both scores separately and jointly against GGA and slow-head protection, measuring accuracy, closing probability, cap hits and ordinary loss.

FILE IDS — full text above
arXiv:2612.29580 | part | grouped forgetting intervention and selective precision
arXiv:2610.39931 | part | next-token gradient allocation without mechanism separation
arXiv:2611.37751 | part | dual-objective expert allocation
arXiv:2608.27513 | part | decay-based channel allocation
arXiv:2611.40077 | part | global forgetting intervention
arXiv:2609.38169 | part | propagated state errors and precision allocation, methods opened

FILE IDS — listing or supplied notes only
arXiv:2611.12127 | part | rounding changes reasoning length and protects selected heads
arXiv:2610.15709 | part | preserves suppressed writes directly
arXiv:2609.30950 | part | readout-weighted state error and NLL
arXiv:2611.01864 | part | teacher-forced accumulated rounding damage
arXiv:2610.15139 | part | scale feedback changes state damage
NeurIPS2026:173810 | part | same scale-feedback work
NeurIPS2026-LCFM-173810 | part | same scale-feedback work
arXiv:2611.38968 | part | uniform state precision with error feedback
arXiv:2611.07552 | part | heterogeneous state ranks
arXiv:2612.12939 | part | memory-corrected Fisher pruning
arXiv:2608.30386 | part | decay-guided checkpoint compression
arXiv:2609.38166 | part | buffers recent writes
arXiv:2610.29545 | part | periodic writeback
arXiv:2609.39185 | part | rounding intervention measured by KL
arXiv:2609.04490 | part | lost recurrent writes outside language modeling
arXiv:2612.01267 | part | fixed-input state quantization evaluation
arXiv:2610.39418 | part | state quantization and perplexity
arXiv:2612.07603 | different | retains full precision during active generation
arXiv:2611.36893 | different | checkpoint compression
arXiv:2609.04098 | different | weight and activation quantization
arXiv:2605.22791 | part | separates erase and write architecturally
arXiv:2605.22791v2 | part | same erase/write architecture
github:Jeevash23/inside-deltanet-hybrids | part | imposed memory half-life and token loss
sglang#51531 | part | deployed state precision and cutoffs
arXiv:2612.11997 | part | compression-induced nontermination
arXiv:2610.19934 | part | restores stopping after pruning
arXiv:2606.25519 | part | quantization-induced length inflation
arXiv:2606.00206 | part | hesitation intervention after quantization
arXiv:2609.20511 | part | termination preference mismatch
arXiv:2612.12635 | different | forces termination at runtime
arXiv:2609.03633 | different | intervenes after forced closure
arXiv:2510.01290 | part | thought-aware KV compression
arXiv:2505.18610 | part | progressive mixed-precision KV
arXiv:2505.18610v2 | part | same progressive KV method
arXiv:2506.08018 | part | gradient-based KV precision
arXiv:2502.04420 | part | sensitivity-calibrated KV precision
arXiv:2610.25431 | part | multi-objective cache allocation
arXiv:2605.08317 | part | rate-distortion KV allocation
arXiv:2605.06675 | part | rate-distortion KV precision

No attempted closest-work PDF failed to open.
```

# Claude: GO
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

