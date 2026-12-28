```
VERDICT: GO
What is still open: when a head's state width is cut during generation, how much does keeping the gains fitted at the start width cost, compared with switching to gains fitted for the new width or with unbiased rounding (SR / Weyl dither) at the same width? Size unknown. No paper has measured it, so that comparison is the first measurement. The attenuation figures in question.md (gain 0.2 median, 0.9 top tenth at 3 bit) are the project's own.

Closest works (all opened as arXiv HTML; the PDFs would not parse):
- arXiv 2610.15709 BDR (2026-10), §2.3: "we say that the update is lost in rounding". Table 5 gives the lost fraction at INT4 (68.0 % for GDN). Shares the lost-write step. The fix is a sign-forced rounding rule tied to the grid step Δt, not a fitted gain. It tests only 4 bit, has no mixed widths and no width cuts.
- arXiv 2609.39185 Weyl dither (2026-09), App. C: "rtn on writes smaller than half a step is biased against the write direction by −0.064" (INT4). Shares the measured bias. The fix is unbiased dither, with no gain correction and fixed formats.
- arXiv 2611.12127 Lost in Rounding (2026-11), §2: "RTN freezes decay completely"; effective rate 0.17× at 1.5u. bf16 only; the fix is SR.
- arXiv 2610.39931 GGA+PW (2026-10), App. B.5: "both the window length and the bit width of every head are frozen". No write-gain term.
- arXiv 2609.30950 (2026-09), §2: "Deterministic rounding at C=1 can suppress updates below half a quantization step". The model is zero-mean noise. Widths appear to be updated online from moving averages (not stated directly). No gain correction.

Ids from the files:
2610.15709 part (lost-write measurement; differs at the fix and the width cut)
2609.39185 part (bias; differs at the fix)
2611.12127 part (attenuation law at 16 bit; differs at the widths)
2612.29580 part (RTN stall at 16 bit; seen in the notes only)
2610.39931 different (frozen widths; it is the base codec)
2611.38968 part (error feedback undoes the attenuation; needs a residual buffer; snippet only)
2609.30950 part (online widths; no gain correction)
2609.04490 part (lost writes plus feedback, GRU; notes only)
carrykernel part (error feedback; notes only)
2610.29545 / 2608.27513 / 2609.38169 / 2611.01864 / 2610.15139 different (static rounding schedule or allocation; notes only)
2606.15007 part (SR at FP16; notes only)
2612.18060 / 2608.23599 / 2603.08727 different (demote KV precision during generation, not state writes; notes only)
1901.06588 / 2603.06060 part (swamping, SR bounds; outside LLMs; notes only)
2609.38166 LeapQuant different (rank-one compensator; opened)

Is the need real? Partly. Online width changes exist for KV (Downshift, Geodesia) and possibly for state (2609.30950). Nobody pairs width cuts with write-strength correction. Today people use RTN at frozen widths, or switch to SR, dither or error feedback.

Strongest comparison: SR or Weyl dither on the same FP8-PW codec at the same width mix. Unbiased rounding keeps write strength at any width with no calibration (dither beat SR on KL in 15/15 cases, median 31 %). Also compare with your own start-width b, c correction.

Settings:
- Rounding (nearest in every arm): SR / dither are set otherwise in 2611.12127 (bf16 accuracy 70.8 → restored with SR) and in 2609.39185. This can change the outcome.
- 2611.38968 error feedback, left out: at 4-bit state its GSM8K accuracy goes .045 → .345.
- PM-KVQ: its paper keeps the first token exact and uses learned K scaling (both noted in question.md).
- GGA+PW: its paper has no KV and freezes widths.
- Clip / lambda (c145) and sampling are inherited. Published work does not set them otherwise.
- Items, cap, KV code and metric: published work does not set them otherwise.
```

Sources: [2610.15709](https://arxiv.org/html/2610.15709v1), [2609.39185](https://arxiv.org/html/2609.39185v1), [2611.12127](https://arxiv.org/html/2611.12127v1), [2610.39931](https://arxiv.org/html/2610.39931v1), [2609.30950](https://arxiv.org/html/2609.30950v1), [2609.38166](https://arxiv.org/html/2609.38166v1), [2611.38968](https://arxiv.org/pdf/2611.38968), [KTH describing-function lecture](https://kth.se/social/upload/4fd0a7fdf276547736000003/lec08.pdf)
