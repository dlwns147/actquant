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