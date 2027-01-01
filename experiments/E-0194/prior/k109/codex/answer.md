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