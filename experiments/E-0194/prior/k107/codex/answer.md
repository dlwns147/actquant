```text
VERDICT: GO
Whether correcting queued writes changes which heads deserve scarce memory and improves naturally completed correct answers at equal bytes remains unmeasured. Size unknown.

What is already known

1. Round the recurrent matrix and observe its residual.
2. Project that residual onto a pending write’s right vector, adjust its left vector before FP8 encoding, and reuse existing storage.
3. Repeat at each width reduction.
4. Price each head’s lower width using the corrected representation and allocate memory accordingly.

Closest work

GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
Appendix B.4, Algorithm 1, lines 18–19: “Append (RFP8(pnew), RFP8(v)) to R” precedes “Encode and write back old at every step”. Equation 7 prices uncorrected snapshots. It supplies the queue and allocator, but misses steps 2–4 together.

GPFQ, January 2022
https://arxiv.org/pdf/2201.11113
Section 3, equation 10: “qₜ = Q(wₜ + Xₜᵀuₜ₋₁/‖Xₜ‖₂²)”. This is essentially step 2 applied row by row. The projection itself is established. It quantizes network weights without recurrent queues or head allocation.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/pdf/2611.38968
Section 4.3: “Error feedback costs one full-precision residual buffer per layer during generation”. It corrects subsequent writes and evaluates width pairs, paying 16 additional bits per state element.

Preserving Updates, October 2026
https://arxiv.org/pdf/2610.15709
Section 3: “It accumulates small updates in a compact low-rank buffer”. It retains selected updates across periodic merges, without projecting rounding errors onto existing writes.

PACE, October 2026
https://arxiv.org/pdf/2610.29545
Section 7.1: “rounding every eight tokens scores above per-token rounding at every width below eight bits on all four backbones.” It combines buffering and head allocation through a different rounding schedule.

Local candidates (listing only unless opened above or marked opened)

2610.39931 | part | FP8 queue and uncorrected allocation
2610.15709 | part | selective update bypass
2611.38968 | part | separate residual storage
2610.29545 | part | periodic rounding and head allocation
2609.38166 | part | buffered rank-one writes
2609.38169 | part | state sensitivity and width selection
2608.27513 | part | decay-based state widths
2609.30950 | part | read-weighted state error
2609.39185 | different | changes rounding noise
2612.29580 | different | diagnoses stalled rounding
2610.15139 | different | scale feedback
2611.01864 | different | rounding intervention
2611.07552 | part | fixed projection and rank allocation
2612.02307 | part | separate adaptive residual
2612.28739 | part | recycled subspace and rank allocation
2611.36893 | part | encodes native state changes
2608.30386 | different | offline state dropping
2611.14246 | different | SVD state compression
2609.04490 | part | recurrent error feedback
2610.16020 | part | inherited-error compensation
2610.18139 | part | causal quantization feedback
2609.36654 | part | weight error redistribution
2609.24298 | part | KV bit-rank allocation
2602.22268 | part | precision and adapter optimization
2602.17698 | part | prices already quantized models
2208.11580 | part | compensated weights and budget optimization
2505.18610 | part | progressive KV widths
2605.06675 | part | KV rate-distortion allocation
2612.21564 | part | residual codec bit allocation
2609.26425 | part | separately stored correction
2605.03562 | part | KV score correction
github:tomalmog/carrykernel | part | separate residual, opened
https://github.com/HallerPatrick/StateQuant | part | implements GGA+PW
https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md | part | uncorrected queue, opened

Need and decisive comparison

Hybrid inference engineers already have StateQuant’s GGA+PW implementation. The joint paper’s Section 6 reports 99.5% budget exhaustion at six-bit state versus 48.5% for BF16. Feedback raises accuracy from 10.5% to 56%, establishing the need, without measuring this proposal.

Compare against GGA+PW with identical memory and KV coding. Separately test correction with frozen allocation, then corrected allocation. Measure actual peak bytes, changed head choices and paired naturally completed accuracy on fresh items. At the all-two-bit floor, allocation cannot improve anything. Any gain there belongs to correction alone.
```