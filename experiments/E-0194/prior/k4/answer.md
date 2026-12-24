# Codex: GO
```text
VERDICT: GO — Whether head-specific write amplification calibrated from measured attenuation improves generation over existing fixed-width rounding methods remains open; size unknown.

Breakdown
1. Measure how much of each head’s intended new write survives quantization, separating it from decay and erasure.
2. Select a compensating gain from that measurement.
3. Apply the gain during generation without changing head precision.

Closest works (full texts opened)

Li et al., October 2026
https://arxiv.org/pdf/2610.15709
§3.2: “removing the errors of overshoots helps less, and removing those of undershoots does not help.”
BDR already strengthens reversed updates by one grid step at unchanged precision. Appendix Table 7 reports GDN 8K perplexity 79.76→63.15 versus FP32 24.19. It corrects individual reversals, without estimating head-specific gains. The undershoot result directly challenges the proposal.

Qin and Shao, December 2026
https://arxiv.org/pdf/2612.29580
§4.3: “On Gated DeltaNet, lost decay drives the damage.”
Appendix D, Table 12 measures slow-head write losses. Stochastically rounding remainder writes recovers 4.0 accuracy points on Nemotron Nano and 3.2 on Lightning. They distinguish writes from decay and restore writes probabilistically. They do not calibrate amplification at integer low precision.

Khilar, September 2026
https://arxiv.org/pdf/2609.39185
§6.1: “The reductions range from 11% to 49%, with a median of 31%”
Weyl dither improves KL over stochastic rounding by distributing rounding decisions across time, without increasing write magnitude.

Nazari et al., November 2026
https://arxiv.org/pdf/2611.01864
Appendix Table 20: “Stochastic rounding outperforms round-to-nearest for all three models.”
Qwen-3.5 INT8 AIME improves 54.0→79.5%, versus FP32 82.3%. No attenuation-conditioned gain.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
Appendix Table 7: “GGA@4+PW-S8 5.784 69.83 29.07”
They protect recent writes through FP8 buffering and allocate historical precision. This costs extra memory.

ID audit (* listing/project notes only; all five requested PDFs opened)
2610.15709 | part | Measures effective updates and amplifies reversals elementwise.
2612.29580 | part | Measures write loss and restores writes stochastically.
2609.39185 | part | Preserves small writes through deterministic dither.
2611.01864 | part | Unbiased rounding preserves expected updates.
2610.39931 | part | Separately buffers recent writes.
2611.12127* | part | Same-width stochastic rounding.
2610.15139* | part | Diagnoses scale feedback and coherent update loss.
2611.38968* | part | Carries quantization residuals.
2609.04490* | part | Measures lost writes and restores residuals in GRU/LSTM.
github:tomalmog/carrykernel* | part | Stores residuals alongside state.
2610.29545* | part | Delays rounding through buffering.
2609.38169* | part | Measures propagated state errors.
2609.30950* | part | Weights errors by future readout.
2608.27513* | different | Changes precision according to decay.
2610.39418* | different | Rotates the state representation.
2609.33051* | different | Retains full writes and approximates reads.
2611.07552* | different | Allocates projection ranks.
2612.28739* | different | Compresses state through online low-rank rebasing.
2611.36893* | different | Compresses checkpoint changes.
2605.22791* | part | Learns independent write and erase gates.
2605.22791v2* | part | Same gate separation.
2611.40077* | part | Intervenes on decay during generation.
2611.34985* | different | Corrects key interference.
2611.32063* | different | Learns an additional integral state.
2611.34051* | different | Controls architectural instability.
1901.06588* | part | Quantifies accumulator swamping.
2603.06060* | part | Analyzes unbiased accumulation.
2610.18139* | different | Shapes weight errors.
2610.16020* | part | Calibrates inherited-error compensation outside recurrence.
sglang#51531* | part | Documents generation damage from reduced state precision.
NeurIPS2026:173810* | part | Scale feedback.
NeurIPS2026-LCFM-173810* | part | Scale feedback.

Need and decisive comparison

Hybrid-model serving teams face real accuracy and generation-length losses. Existing stochastic rounding already recovers much of the damage.

First measure signed write retention per head on matched trajectories, then compare calibrated gain against BDR, stochastic rounding, Weyl dither and decay-only correction at identical widths. Include GGA+PW at matched total bytes. Require improved generated-answer accuracy and budget exhaustion. If correcting undershoots adds nothing, stop. Fixed-width amplification alone does not allocate memory.
```

# Claude: STOP
```
VERDICT: STOP
The core of the method is already published. BDR+LRB (arXiv:2610.15709) counts the
writes that low-bit rounding loses, then pushes them through without changing the bit
width (BDR adds no storage). Error feedback and write buffers already recover most of
the rest at fixed width. A follow-up would only run BDR on top of GGA+PW: a baseline,
not a new allocation method.

Closest works (full text opened)
- arxiv.org/abs/2610.15709 (Oct 2026). Sec 2.3: an update is "lost" when the rounded
  value does not change. Table 5, INT4 at 4K: GDN 68.0%, GLA 83.7%, Mamba2 72.4% lost.
  Sec 3.2 Eq 9: an element whose rounded update has the opposite sign "is moved one
  grid step toward d"; BDR needs no extra storage. Table 2, GDN WikiText-103 PPL:
  FP32 24.19, INT4 79.76, BDR+LRB 26.85 at 5.25 bits.
  Shares: measuring lost writes, and strengthening them at a fixed grid.
  Differs: 1.3B pure recurrent models, uniform 4-bit; no hybrids, no 2-3 bit, no
  per-head widths, contexts only up to 8K (Sec 6).
- arxiv.org/abs/2611.38968 (Nov 2026). Sec 6.6, Qwen3.5-4B GSM8K, uniform state bits:
  6-bit 0.105 -> 0.560 with error feedback (EF); 4-bit 0.045 -> 0.345, while
  "repetition rate stays at 0.375". Sec 4.3: EF "costs one full-precision residual
  buffer". Differs: uniform widths, and the buffer adds bytes.
- arxiv.org/abs/2609.04490 (Sep 2026). Sec 2.2 defines the "deadband fraction", the
  share of proposed changes thrown away by rounding. Sec 3.2: failure comes from
  same-direction runs ("132 of the 134 live decoder write steps"), not from the
  deadband fraction alone. EF brings forced 4-bit RMSE from 1.89 to 0.34 ns.
  Differs: 32-unit GRU, not an LLM.
- arxiv.org/abs/2610.39931 (Oct 2026). Per-head widths (GGA, Eq 8) plus PW, which
  keeps the last 8 writes as "FP8 vector pairs". Table 1, 4B: GGA+PW @44 69.83 vs
  FP16 state 74.27; @66 73.96. Sec 6: "not yet fully characterized how information
  written by tokens is retained". It never measures write loss.
- arxiv.org/abs/2609.38166 (Nov 2026, v3). Buffers the last 16 rank-1 writes in BF16,
  about 8 KiB per head. Table 1: 4-bit average 78.3 vs FP32 84.0. Uniform widths.

Ids from the files
2610.15709 same (measure step and fixed-width fix) | 2611.38968 part (fix, uniform) |
2609.04490 part (measure + EF, GRU) | github carrykernel part (EF, INT8) |
2609.38166 part (write buffer) | 2610.39931 part (fixed per-head widths, no write
measure) | 2610.29545 PACE part (periodic rounding) | 2609.39185 part (dither drops
small writes) | 2611.12127 part (SR at bf16) | 2612.29580 part (RTN stalls state,
bf16) | 2611.01864 part (coherent RTN error) | 2610.15139 part (scale feedback) |
1901.06588 part (swamping theory, no decay) | 2606.15007 part (SR in production) |
2610.18139 part (error feedback, weights only) | 2609.38169 part (error propagation) |
2612.07603 different | 2609.04098 different | 2612.13272 different |
2605.22791 different | 2603.06060 different

Is the need real
Yes. Qwen3.5 hybrids serving with low-bit state lose accuracy and get long, looping
outputs (2611.38968 Sec 6.6). Today's practice is FP32 or SR state, EF, or buffered
recent writes (LeapQuant, PW) at uniform or fixed per-head widths.
What is still lost: GGA+PW @44 sits 4.4 points below FP16 state (2610.39931 Table 1).
How much of that gap comes from lost writes is unmeasured. Finding out takes one
ablation (BDR on and off at the same widths), not a new method.

Strongest comparators
GGA+PW-S8 at matched widths, plus BDR (zero storage) applied on top of it. If you
charge the extra bytes, also EF (2611.38968) and LeapQuant.

Seen only in a listing: 2609.30950 (opened; no fix for weak writes, SR only as a
baseline), 2612.02307, carrykernel. GRU paper Table S9 was cut off; 2610.39931 and
2609.04490 were read to about 100K characters.
```

Sources: [2610.15709](https://arxiv.org/html/2610.15709), [2611.38968](https://arxiv.org/html/2611.38968), [2609.04490](https://arxiv.org/html/2609.04490), [2610.39931](https://arxiv.org/html/2610.39931), [2609.38166](https://arxiv.org/html/2609.38166), [2609.30950](https://arxiv.org/html/2609.30950), [2612.02307](https://arxiv.org/pdf/2612.02307), [2611.12127](https://arxiv.org/pdf/2611.12127), [2609.39185](https://arxiv.org/pdf/2609.39185)

