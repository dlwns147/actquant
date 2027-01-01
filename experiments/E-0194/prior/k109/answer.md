# Codex: GO
```text
VERDICT: GO — Whether choosing the decayed previous grid improves naturally completed correct answers at equal runtime memory remains open, size unknown.

The proposed decision

At each recurrent writeback, form the updated matrix for each head. Reconstruct it twice at the assigned precision, using the previous grid multiplied by decay and a newly fitted grid. Compare both reconstruction errors against that same matrix. Store the better encoding and carry its grid forward.

Closest published work

October 2026 — Preserving Updates in Low-Bit Recurrent State Quantization
https://arxiv.org/pdf/2610.15709
Appendix, p.13: “In both cases, ∆t and zt are refitted to the state being stored”. It identifies exactly why refitting moves previously represented values. It preserves codes between merges and changes rounding direction at merges.

September 2026 — Low-Bit Recurrent States in Hybrid Language Models
https://arxiv.org/pdf/2609.30950
§3: “We fit f over 16 values in [1/4, 1] by squared error per scale group”. This already selects grids by reconstruction error. Its candidates come from the current range.

September 2026 — STEPQuant
https://arxiv.org/pdf/2609.38169
Appendix C.2: “Online Key-Row-Aware Dual-axis Fitting subsequently refits the shared scales to each updated state.” It minimizes weighted reconstruction error without testing the decayed old grid.

October 2026 — When Dynamic Scaling Fails
https://arxiv.org/pdf/2610.15139
§5: “Yoking returns 1.82 nats of excess NLL at 0.8B, from 5.39 to 3.57”. An independent full-precision trajectory supplies the scales.

October 2026 — GGA+PW
https://arxiv.org/pdf/2610.39931
Algorithm 1, line 19: “Encode and write back old at every step”. Table 7 reports “GGA@4+PW-S8 5.784 69.83 29.07” for 4B, giving bits/value, accuracy and thousands of generated tokens.

IDs checked

2610.15709 | part | Decayed codes survive between merges, followed by refitting.
2609.30950 | part | Searches current-range grids by squared error.
2609.38169 | part | Fits weighted scales afresh.
2610.15139 | part | Changes the scale source.
NeurIPS2026:173810 | part | Same scale intervention, listing only.
NeurIPS2026-LCFM-173810 | part | Same scale intervention, listing only.
2610.39931 | part | Requantizes persistent history after eviction.
2611.01864 | part | Oracle scales and stochastic rounding.
2610.29545 | part | Periodic rounding and channel grouping.
2608.27513 | part | Decay determines protected precision.
2609.38166 | part | Delays requantization, listing only.
2609.39185 | part | Changes rounding noise, listing only.
2611.38968 | part | Carries a residual instead of a candidate grid.
2612.29580 | part | Protects slow heads against rounding stalls.
2611.12127 | part | Diagnoses recurrent rounding, listing only.
2609.04490 | part | Residual feedback, listing only.
2610.39418 | different | Changes basis, listing only.
2611.36893 | different | Predicts checkpoint changes, listing only.
2612.28739 | different | Recycles low-rank subspaces, listing only.
2612.02307 | different | Shared basis and adaptive residual, listing only.
2608.30386 | different | Checkpoint precision allocation, listing only.
2611.40077 | different | Changes model decay itself.
2505.18610 | different | Progressively reduces KV precision.
2402.02750 | different | Quantizes KV groups.
https://github.com/HallerPatrick/StateQuant | part | Implements GGA+PW.
https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md | part | Documents repeated rounding and alternative codecs.

Need and decisive comparison

Hybrid-model serving engineers already have StateQuant. Compare GGA+PW against the proposed selector and an equally expensive fresh-grid search. Hold the allocation fixed. Measure selection frequency, subsequent readout error, completed accuracy, latency and actual peak bytes. Lower immediate error alone cannot establish better generation.

Settings that matter

Weights — GGA uses BF16. W4 interaction unknown.
Items — GGA uses frozen benchmark lists. Completion-selection bias unknown.
Sampling — GGA matches 1/.95/20. Inherited engine settings remain unverified.
Cap — GGA counts storage without all runtime overhead. Peak difference unknown.
Exact window — KIVI Table 5, residual 32 versus 128, GSM8K 20.62 versus 20.77.
KV code — Same table, groups 32 versus 128, 20.77 versus 17.29.
State codec — GGA Table 7, PW-S8 gains 2.60 points over similar-storage GGA@5. Inherited clip .5 and lambda .05 remain unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 κ=2 shortens total outputs 3.1–21.7%.
PM-KVQ — https://arxiv.org/pdf/2505.18610 starts at 16 bits. Port omissions have unknown cost.
GGA — Published allocation includes FP16 pivots. Removing them has unknown cost here.
S — https://arxiv.org/pdf/2611.38968 feedback raises joint KV4/S6 GSM8K from .100 to .555, with additional storage.
Metric — GGA permits 100K tokens and stops periodic repetition. Effect under shorter natural-end scoring unknown.

All five closest PDFs opened. No failed full-text access among them.
```

# Claude: GO
I found no published work that does this, so the verdict is GO. The nearest paper shows that how the state's scale is chosen is worth about 1.8 of 5.4 nats, but only with a scale taken from a full-precision copy of the state, which a deployed codec does not have. I could not open the PDFs directly, so all passages come from the arXiv HTML pages as read by a fetch tool, not verbatim from the PDFs.

```
VERDICT: GO
Open: whether a per-head rule "keep the decayed previous grid if its
reconstruction error is lower than a fresh fit" recovers any of the loss from
re-fitting the scale every step. Size unknown; the nearest measured size is
the 1.8 of 5.4 nats recovered by an oracle scale from the full-precision state
(2610.15139 §5). The first measurement is our method (X) vs GGA+PW (G) at the
same cap.

Closest works:
- When Dynamic Scaling Fails, https://arxiv.org/html/2610.15139 (2026-10).
  §5: "Yoking eliminates the numerical explosion"; GDN-0.8B excess NLL
  5.39 -> 3.57. Table 1: a capped scale gives 3.58. Table 2: one persistent
  scale gives 4.82, worse than zeroing the state (3.05).
  Shares: the problem, the scale choice. Differs at the decide step: it does
  not test reusing the previous scale, choosing per head, or hysteresis.
- Quantizing Recurrent LMs Is Easier, https://arxiv.org/html/2611.01864
  (2026-11). §4.4: "scales are derived from an already noisy state", which
  can "coarsen the quantization grid". The oracle scale reduces the penalty.
  Shares: the loop. Differs: no scale you can deploy.
- GGA+PW, https://arxiv.org/html/2610.39931 (2026-10). §4.3.2: "The old state
  is updated and quantized at every step". App. B.4: queue scales are
  "re-encoded and their scales updated". Reuse vs refit is not tested (§6).
  Caution: A_t is not a scalar decay, so old codes leave the decayed grid.
- PACE, https://arxiv.org/html/2610.29545 (2026-10; web, not on file).
  §5.2: step "proportional to the absolute maximum of the group", refit at
  every flush.
- LeapQuant, https://arxiv.org/html/2609.38166 (web): "recomputed from the
  new residual at every boundary" (§3.4).
  Also web: 2612.02307 (App. B), fresh max-abs scale per column.

Ids from the files:
2610.15139 / NeurIPS2026:173810 (same paper): part (decide step missing)
2611.01864: part (oracle only)
2610.39931: part (baseline codec, refits every step)
2611.38968: different (error feedback, uniform widths)
2610.15709: different (direction of rounding, not the scale)
2609.38169, 2609.30950, 2608.27513: different (allocation)
2610.39418: different (rotation)
2609.04098: different (weights and activations)
2605.06675, 2505.18610: different (KV only)
2603.16731: part (stall |Δ|<u/2; optimizer state, not a cache)
Cross-field: backward-adaptive ADPCM step sizes (patents, listing only)
adapt the step from past codes, but none picks by measured distortion.

Is the need real: yes. Everyone who stores a GDN state at low bits refits
a max-abs scale every step or flush (PACE, GGA+PW, LeapQuant, 2612.02307).
2610.15139 shows this loop costs nats. Its deployable fix is a calibrated
cap (3.58), no better than the unusable oracle (3.57).

Strongest baseline: GGA+PW with its per-step refit. Also test the capped
dynamic scale from 2610.15139 on the same codec. This is the rival that
matters: a cap can recover the same nats without any per-head comparison.

Settings:
- State codec, PW: the paper refits queue scales every step (B.4); the arm
  must keep this. Clip .5 and lambda .05 are inherited, OPEN.
- Added forgetting, kappa 2 (2611.40077, changes the decay rate): the decayed
  grid scales with it, so the test moves with it. The decay change shortened
  MATH-500 traces 11.7-18.6%.
- The others, inherited or the user's and left as they are: weights W4,
  items, sampling (still OPEN), cap, exact window (PM-KVQ also keeps the first
  token exact), KV code, the PM-KVQ and 2611.38968 ports, the natural-end
  metric. Published work does not show any of these changing the scale-reuse
  comparison.
Not opened: the PDFs (only their HTML pages opened); the last ~14-21K
characters of the 2611.01864, 2610.39931 and 2612.02307 pages were not read
(incl. 2611.01864 App. F).
```

Sources:
- [When Dynamic Scaling Fails, 2610.15139](https://arxiv.org/html/2610.15139) · [NeurIPS listing](https://neurips.cc/virtual/2026/173810)
- [Quantizing Recurrent Language Models Is Easier Than You Think, 2611.01864](https://arxiv.org/html/2611.01864)
- [Low-Bit GDN GGA+PW, 2610.39931](https://arxiv.org/html/2610.39931)
- [PACE, 2610.29545](https://arxiv.org/html/2610.29545)
- [LeapQuant, 2609.38166](https://arxiv.org/html/2609.38166)
- [Shared Value Basis GDN, 2612.02307](https://arxiv.org/html/2612.02307)
- [Preserving Updates, 2610.15709](https://arxiv.org/html/2610.15709) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Joint KV+State, 2611.38968](https://arxiv.org/pdf/2611.38968v1)
- [TE FP8 Delayed Scaling](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html) · [ADPCM patent CA 3024167](https://brevets-patents.ic.gc.ca/opic-cipo/cpd/eng/patent/3024167/summary.html) · [WO2017196833A1](https://patents.google.com/patent/WO2017196833A1/enExample)

