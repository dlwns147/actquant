# Codex: GO
```text
VERDICT: GO — Whether switching per-head write gains after precision cuts improves natural completion over existing write-preservation methods at equal memory, independently of cut order, remains unmeasured; size unknown.

STEPS
1. Measure attenuation of new writes under nearest rounding by head and width.
2. Fit corrective gains separately at each width.
3. Establish transfer across other heads’ widths and previous precision histories.
4. Switch gains when cutting a head during generation.
5. Preserve write strength and improve completed-answer accuracy under a shared memory cap.

CLOSEST FULL TEXTS
[Preserving Updates](https://arxiv.org/pdf/2610.15709), October 2026, Appendix, Table 7, p.15: “LRB preserves the magnitude of small updates, and BDR preserves the direction of those still lost in rounding.” GDN 8K perplexity falls from 79.76 to 26.85. Directly addresses steps 1–2 through buffering and directional rounding, without calibrated switching.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, Appendix B.1, Table 2: “PW configurations not listed separately use the same bit-width tables as their corresponding configurations without a window.” Mixed head widths and protected writes, frozen plans. Table 1 gives 69.83 versus STEP+PW’s 63.67 on 4B.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, §4.4: “With an fp16 remainder, exact decay thus suffices on Gated DeltaNet and falls short on both Nemotron models”. Head-specific stalls are real, but lost decay and lost writes require separate diagnosis.

[Joint KV–State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, p.6: “Error feedback costs one full-precision residual buffer per layer during generation”. GSM8K six-bit accuracy rises from .105 to .560 (p.9). Uniform widths, expensive correction.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), May 2025, revised July 2026, §3.1: “Specifically, we use powers of two for quantization bit-widths, gradually decreasing them in the order of 16, 8, 4, and 2 bits.” Step 4 for KV, without recurrent-write calibration.

FILE IDS
Unmarked entries below were assessed from supplied listings only. * indicates full text opened.
*arXiv:2610.15709 | part | preserves update magnitude and direction, steps 1–2
*arXiv:2610.39931 | part | mixed head precision and buffered writes, frozen allocation
*arXiv:2612.29580 | part | head-dependent stalls and selective rounding
*arXiv:2611.38968 | part | shared budget and residual correction
*arXiv:2505.18610v2 | part | progressive KV cuts
arXiv:2505.18610 | part | same progressive KV method
arXiv:2611.01864 | part | coherent rounding errors and stochastic correction
arXiv:2610.15139 | part | scale-state feedback challenges step 3
NeurIPS2026-LCFM-173810 | part | same scale-state feedback
NeurIPS2026:173810 | part | same scale-state feedback
arXiv:2611.12127 | part | rounding changes completion behavior
arXiv:2609.39185 | part | dither preserves accumulated writes
arXiv:2609.04490 | part | subthreshold write loss and residual recovery
github:tomalmog/carrykernel | part | residual write recovery
arXiv:2609.38169 | part | state-error propagation and allocation
arXiv:2609.30950 | part | readout-weighted state errors
arXiv:2608.27513 | part | decay-dependent precision allocation
arXiv:2609.38166 | part | buffered writes and periodic rewriting
arXiv:2610.29545 | part | periodic state encoding
arXiv:2610.39418 | different | rotates recurrence coordinates
arXiv:2611.07552 | different | calibrates projection ranks
arXiv:2612.28739 | different | online low-rank state representation
arXiv:2612.02307 | different | shared basis and adaptive residual
arXiv:2611.36893 | different | compresses checkpoints
arXiv:2609.33051 | different | retains full-state writes
arXiv:2611.40077 | different | deliberately accelerates forgetting
arXiv:2605.22791 | part | independently controls write and erase
arXiv:2605.22791v2 | part | separately trained write gates
arXiv:2609.04098 | different | quantizes linear layers rather than stored state
doi:10.18653/v1/2025.findings-acl.551 | different | static state quantization
ACL:2025.findings-acl.551 | different | same Q-Mamba method
pmlr:v267/chiang25a | different | static Mamba quantization
PMLR:267/chiang25a | different | same Quamba2 method
PMLR:chiang25a | different | activation precision search
arXiv:1901.06588 | part | precision-dependent accumulator swamping
arXiv:2603.06060 | part | stochastic rounding of sums
arXiv:2608.15914 | part | grid-induced absorption
arXiv:2610.16020 | part | conditional validity of error compensation
arXiv:2610.18139 | part | feedback coefficient design for weights
arXiv:2612.18060 | part | runtime KV precision reduction
arXiv:2612.14202 | part | mixed KV precision execution
arXiv:2502.04420 | part | calibrated layerwise KV widths
arXiv:2605.26266 | part | systematic quantization bias correction for keys
arXiv:2606.03458 | part | KV variance correction

NEED AND DECISIVE COMPARISON
Hybrid serving operators face genuine completion failures and competing memory demands. Existing remedies include stochastic rounding, buffered writes, selective precision and residual feedback.

Compare against GGA+PW with identical cuts, stochastic rounding, BDR, frozen starting gains and freshly refitted gains. Charge actual peak bytes. First measure held-out write-gain drift under crossed width mixtures and reversed cut orders, then paired natural-end accuracy. Separate write attenuation from decay distortion. The supplied 3-bit attenuation estimates establish neither transfer nor downstream benefit.

All five selected PDFs opened. No full-text access failure among them.
```

# Claude: GO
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

