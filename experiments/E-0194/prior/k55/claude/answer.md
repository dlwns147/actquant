I've read the three files and opened the full text of five papers. Here is the verdict.

```
VERDICT: GO — nobody has measured how much a per-write choice scored by estimated future-prediction damage gains over the fixed heuristic rounding guard of BDR (Li et al.) or over the project's own guard + penalty at equal bytes. Size unknown, so that comparison is the first measurement.

Closest works (full text opened unless marked)
- arXiv:2610.15709 BDR+LRB (Oct 2026, HTML v1; the PDF would not open). Eq. 9 moves an element one grid step toward the write's sign "only when |d|>ϵB Δt" and when nearest rounding reverses the update. Queries do not affect rounding: "The output at each step is read from the updated state before it is quantized." Shared: the same per-write candidate (nearest vs one step toward the write). Differs: the decision uses the write's sign and size, not estimated damage. The authors call the guard a heuristic tuned per model (ε_B 0.25–0.30). GDN 1.3B PPL 26.85 vs FP32 24.19 at 5.25 bits.
- arXiv:2610.39931 GGA+PW (Oct 2026, HTML). Eq. 8 weights candidate residuals by a squared writeback adjoint (Eq. 6), but "Gradients and candidate costs are used only for offline calibration" (§4.2.3). Shared: the damage estimate. Differs: it sets a bit width per head offline; it does not choose each write online. 4B: 69.83 vs STEP+PW 63.67.
- arXiv:2609.30950 (Sep 2026, HTML). Gramian weights c_i = Γ̂_i R̃_i², updated online at every write-back, but used only to allocate bits. Caveat: under correlated rounding the model "overestimates gains by 1.7–2.6 times". At C=64 it is best in only 4 of 15 model–budget pairs.
- arXiv:2609.38169 STEPQuant (Sep 2026, HTML; App. B not read). Lifetime-weighted widths are set offline, then each entry goes "to the nearest representable level".
- arXiv:2611.38968 (Nov 2026, HTML; web only, not on file). Plain nearest rounding plus optional error feedback, which costs a full-precision residual buffer. 8-bit state on GSM8K: 0.345 without error feedback, about lossless with it.

Ids
- 2610.15709 part: same candidate, guard rule differs (decision step)
- 2610.39931 part: same damage estimate, offline width only (when step)
- 2609.30950 part: online read weights, used for allocation only
- 2609.38169 part: offline, nearest rounding
- 2609.39185 different: fixed Weyl threshold, no damage input
- 2611.01864 different: diagnoses correlated errors, no choice rule
- 2610.15139 different: scale feedback
- 2610.29545 different: changes rounding schedule
- 2608.27513 different: decay-based widths
- 2612.29580 / 2611.12127 different: bf16 precision and SR
- 2609.26425 part: query-weighted, but channel-level KV centroids (abstract only)
- 2610.18139 part: error-feedback weights (snippet only)
- github carrykernel different: error-feedback residual (listing only)

Is the need real?
Yes. Qwen3.5 GDN hybrids lose most of their long-generation accuracy at 4-bit uniform state. Today people use offline widths (GGA, STEPQuant), heuristic per-write rules (BDR), or extra residual bytes (error feedback). None of them scores a write by its effect on later predictions while generating.
Nearest general practice: per-coefficient level choice by distortion + λ·rate in video coding (RDOQ), and AdaRound for weights. I know these from memory and did not open them here. Their core idea is the same, but they work offline or on single-shot reads, not on a recurrent write that is read again later.

Risk
At write time the future queries are not known, so the estimate has to be a calibrated or decay proxy. 2609.30950 shows that such proxies overestimate gains 1.7–2.6× when rounding errors are correlated.

Strongest comparator
BDR+LRB's sign guard, and the project's guard + penalty, both on top of GGA+PW at matched resident bytes. Add error feedback at equal total bytes.
```
