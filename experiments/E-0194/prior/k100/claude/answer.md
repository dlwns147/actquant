```
VERDICT: GO — no published method prices a recurrent-state head by the error its own codec actually accumulates (signed sum, then squared, against model-sampled gradients) and puts those heads in one byte queue with KV. Size unknown; first measurement: X vs G accuracy at the same cap. A related size exists: an uncorrelated-noise model overestimates allocation gain by 1.7–2.6× (2609.30950 §5).

Closest works (full text read unless marked)
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10), §4.2.2 Eq. 8: C = (1/2N)Σ_t‖G^wb ⊙ ΔS^(b)‖², which "uses diagonal sensitivity weighting on the reference trajectory to aggregate the single-perturbation quantization residuals". Shares: gradient-priced per-head state widths. Differs: one-shot residuals on the FP trajectory, squared per step, ground-truth WikiText gradients, DP over state only (App. B.5 excludes KV). Table 1: 4B 69.83 vs FP16 74.27.
- STEPQuant, arxiv.org/abs/2609.38169 (2026-09), Eq. 7–8: cost L_u·d_u(b), where L_u comes from gate decay alone. No gradient, no KV.
- Low-Bit Recurrent States, arxiv.org/abs/2609.30950 (2026-09), §1: "an observability Gramian determines accumulated readout distortion". Accumulates error, but models it as zero-mean uncorrelated noise, with no gradient and no KV.
- Joint KV+state, arxiv.org/abs/2611.38968 (2026-11), §2: "uniform group quantization within each memory"; the abstract: errors "only weakly super-additive". This argues the joint queue may gain little.
- 2611.01864 Prop. 3 (on file, not opened): nearest-rounding errors at different steps reinforce. This supports summing before squaring.

Ids
2610.39931 part (prices one step, squared, no KV) | 2609.38169 part (decay weight) | 2609.30950 part (uncorrelated noise) | 2611.38968 part (uniform widths) | 2611.01864 part (shows the cross terms, no allocation) | 2608.27513 DAMP part (decay) | 2610.15709 different (rounding, not allocation) | 2611.07552 SPARE part (rank, covariance) | 2612.28739 FastRebase part (rank by energy) | 2602.04852 different | 2505.18610 PM-KVQ part (KV blocks; abstract only) | 2506.08018 KVmix part (KV, layers) | 2610.18642 MultiAlloc part (KV, additive gradient L1) | 2610.15139 different (scale feedback) | 2612.12939 part (Fisher memory length, pruning; listing only) | QBitDelta (Research Square rs-12098009) possibly part: query- and retention-aware head bits; only the title opened, a snippet says KL −66% vs uniform 4-bit.

Need: real. GGA's 4B result at 44 sits 4.4 points under FP16, and SGLang bf16-state reports show state error costs accuracy. Today people pick GGA DP for the state and set KV separately.

Strongest comparator: GGA+PW DP at the bytes left after KV (arm G), plus RateQuant-style gradient water-filling for KV (2605.06675, listing only).

Settings
- PM-KVQ widths: paper 16>8>4>2, ours 4>3>2 (from the user); the paper also keeps the first token exact. Effect size not published.
- 2611.38968: error feedback left out; with it, 4-bit state accuracy goes .045→.345 (its own Table). Inherited omission.
- GGA calibration: WikiText ground-truth loss vs our sampled gradients. Inherited difference.
- Clip .5 / λ .05 and sampling: inherited, still open.
- Others: no published value found.
Seen only in listings: QBitDelta body, PM-KVQ method, RateQuant, KVmix. The STEPQuant PDF would not parse; its HTML version opened.
```

The arXiv abstract page for GGA+PW did not include Eq. 8, so that equation and its quote come from the HTML version.
