I read the three local files and opened the full texts of LeapQuant, PACE, GGA+PW and 2611.38968. The verdict is GO. The building blocks are all published, but nobody chooses the write rule per head, prices it jointly with the KV heads, or compares the two rules at the same bytes. How much that gains over simply folding every head has not been measured.

```
VERDICT: GO — no one measures what is lost by giving every head one write rule (all fold-then-round, or all per-write behind PW's queue) instead of a rule chosen per head together with KV, at the same bytes; size unknown. The first measurement: all-PW vs all-fold vs the mixed plan at one cap.

Closest works
- PACE, arxiv.org/abs/2610.29545 (2026-10): rounds once every dP writes from a buffer; Eq. 5 gives E_h = e_h/(1−a_h^(2dP)); one period for all heads, a per-head width (4/8) "once per checkpoint" (§5.3). Table 3, INT4, Qwen3.5-4B: dP=1 76.7, dP=8 84.1, dP=32 86.0, but resident bits rise 4.60→5.28→7.64. Differs: no per-head rule, no KV, not at equal bytes, generation ≤1K/8K tokens. Eq. 5 gives slow-forgetting heads the largest gain from a longer period, the opposite of our 2-bit observation. So the open-loop theory would choose wrongly, and the closed-loop prices are the new part.
- LeapQuant, arxiv.org/abs/2609.38166 (2026-09): "Only at ℓ = p do we materialize S_p and quantize it" (§3.2); Table 2, INT8, 9B AIME: per-step 7.1 → per-window 82.4 → +compensator tokens 86.6 → +smoothing 87.9. Widths 8/6/4 only, global, no KV.
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10): "the old state is still quantized at every step" (§1), behind an FP8 queue of m=8; DP over heads at INT2–8; KV is excluded from storage accounting (App. B.5); no equal-byte comparison against folding.
- 2611.38968 (2026-11): joint KV+state grid; "the state is quantized after every token" (§4.1); uniform widths, with mixed precision left to future work (§7.2).

Ids
2610.29545 part (rule fixed globally) | 2609.38166 part (same) | 2610.39931 part (per-write only) | 2611.38968 part (uniform, no rule) | 2610.15709 part (merge every m, no choice) | 2611.01864 part (why per-write RTN compounds) | 2609.30950 part (per-head weights, no rule) | 1901.06588 part (chunked accumulation, no allocation) | 2609.38169 different | 2610.15139 different | 2612.29580 different | 2611.12127 different | 2604.12374 different | 2606.15007 different | 2612.07603 different | 2611.40077 different | 2609.24298 different | github Kiriti96-Ray/stateqat part (joint KV+state scheduler; seen only as a README listing, no results). All other ids: different (no state write rule).

Need: real. Serving a hybrid under a cap, people today use one global period (PACE dP=8) or a per-step rule; nobody switches per head.

Must compare with: all heads on fold-then-round in the same 8 slots, plus GGA DP widths plus KV in the same queue. That is PACE/LeapQuant at PW's bytes.

Settings
- Queue/period 8 (inherited, GGA+PW): PACE dP=32 beats dP=8 by +1.9 (4B) / +2.7 (9B) points at more bytes; LeapQuant p=16 87.9 vs p=8 87.1 (Table 3).
- The fold rule leaves out LeapQuant's compensator tokens and smoothing: worth +5.5 points together (Table 2).
- PW queue is FP8, not exact (GGA+PW §2.3); question.md says "exact": fix the wording.
- Arm S without error feedback: paper shows 6-bit .105→.560 with it; group size 128→32 cuts the 4-bit state cost 1.105→0.304 nats (§7.3).
- PM-KVQ widths 4>3>2 vs paper 16>8>4>2; learned K scaling and the exact first token dropped.
- Others (weights, items, sampling, cap, exact window, KV code, metric): no published work sets them otherwise.
Unopened: stateqat results; GGA+PW limitations section.
```

Sources:
- [PACE (2610.29545)](https://arxiv.org/abs/2610.29545)
- [LeapQuant (2609.38166)](https://arxiv.org/abs/2609.38166)
- [GGA+PW (2610.39931)](https://arxiv.org/abs/2610.39931)
- [Joint KV-Cache and Recurrent-State Quantization (2611.38968)](https://arxiv.org/abs/2611.38968)
- [STEPQuant (2609.38169)](https://arxiv.org/pdf/2609.38169)
- [stateqat repo](https://github.com/Kiriti96-Ray/stateqat)
- [hybridquant repo](https://github.com/skytinstone/hybridquant)
