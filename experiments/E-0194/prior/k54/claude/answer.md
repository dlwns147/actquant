```
VERDICT: GO — Nobody has measured how much extra KL or accuracy you get at 2–6-bit state from choosing a decay correction per (head, width) on top of width-only allocation at equal bytes. Size unknown, so this is the first measurement to take. Two hints exist, both from changing decay alone: +9.5 pts MATH-Dev at fp32 (2611.40077 §4.2) and +7.5 pts at bf16 from shortening only the slowest heads (2612.29580 §4.3).

Closest works (full text opened as arXiv HTML; the PDFs would not decode):
- Cannot Forget, Cannot Stop, arXiv 2612.29580 (2026-12). Abstract: "rounding to nearest, which stalls updates smaller than half a unit in the last place". §4.3 shortens the slowest heads' memory, which raises accuracy with fewer tokens. Shares the observation (rounding destroys forgetting) and the decay intervention. Differs at the decision step: the decay change is diagnostic only, bf16/fp16 only, and the fix it proposes is precision (fp32 heads, SR). No width × decay search, no KL fit, no KV queue.
- Forget Faster, Think Shorter, arXiv 2611.40077 (2026-11). §3: "A_h ← A_h + ln κ", with κ=2 picked "by hand". §2: "we keep the state in float32 and change the decay rate itself." Shares the correction knob (A_log). Differs: one global κ, no quantization, no objective.
- STEPQuant, arXiv 2609.38169 (2026-09). §3.2 minimises Σ_u L_u d_u(b_u) with lifetime weight L_u from the gate. Table 1: 6-bit 80.59 vs FP32 80.60. Shares per-head width chosen by decay. Differs: gate left fixed (Eq. 4), state only, no KV.
- GGA+PW, arXiv 2610.39931 (2026-10). §4.2: gradient-aware DP over {2,4,6,8}. App. B.5 leaves out "full-attention KV caches". Shares the per-head width DP. Differs: decay untouched, no joint KV.
- DAMP, arXiv 2608.27513 (2026-08). Eq. 15 risk score uses observed decay over H=256 steps. Only allocates precision. §6.3 has a fixed total budget for state plus KV, but only in a separate serving setup.

Ids from the files:
2612.29580 part (decay intervention only diagnostic) | 2611.40077 part (knob, no quantization) | 2608.27513 part (allocation, decay fixed) | 2609.30950 part (Gramian bits, gates kept full precision) | 2611.01864 part (decay bounds error; allocation only) | github inside-deltanet-hybrids part (imposed half-life, no quantization; not opened) | 2608.30386 DASC part (static decay horizon; listing only) | 2611.38968 part (joint KV+state, uniform widths) | 2611.12127 part (bf16 RTN; SR fix) | 2610.15709 different (rounding toward the write's sign) | 2610.15139 different (scale feedback) | 2609.39185 different (dither) | 2610.18139 different (weight error feedback) | 2609.04098 different (gates/weights, not state) | 2604.12374, 2606.15007 different (SR at fp16) | sglang#51531 different (measures the loss only) | 1901.06588 different (accumulator swamping, no decay) | 2612.28739 different (rank).

Other field: leaky LMS, where leakage is added to fight finite-precision drift at the cost of bias. It is the same trade written for a single filter. I saw it only in listings (Nascimento & Sayed 1999; Rocher 2010); Gitlin–Mazo–Taylor 1973 did not come up.

Is the need real: yes. STEPQuant, GGA and DAMP all compress state per head, and serving runs with a joint state/KV cap. Today people pick width per head with decay held fixed, use SR/dither at 16 bits, or apply a global κ edit.

Risk: the κ edit helps even at fp32. A gain could just be "forget faster" and not a correction for rounding.

Baseline the plan must beat: GGA DP widths (or STEPQuant) plus PW, with a separately tuned global κ (2611.40077) stacked on top, at equal packed bytes and with KV in the same queue. Report whether the joint (width, decay) gain beats the sum of the two applied separately.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580v1), [2611.40077](https://arxiv.org/html/2611.40077), [2609.38169](https://arxiv.org/html/2609.38169), [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/html/2608.27513), [2609.30950](https://arxiv.org/html/2609.30950), [2610.39418](https://arxiv.org/html/2610.39418), [Nascimento–Sayed](https://infoscience.epfl.ch/record/233108?ln=en), [Rocher 2010](https://core.ac.uk/download/357572682.pdf)
