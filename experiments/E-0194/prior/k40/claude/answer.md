```
VERDICT: GO. Nobody publishes a deterministic correction to the write that keeps each head's retention of old content at one law from 2 to 8 bits. Nobody publishes one damage-per-byte queue across state heads and KV blocks either. The size of what this still buys over the best published method is unknown. The best uniform result loses a lot (4-bit state with error feedback: GSM8K 0.345 vs bf16 0.600, 8-gram repetition 0.375 vs 0.086; arXiv:2611.38968 §6.6). Per-head STEPQuant claims near-FP32 at 4 bits, but it allocates no KV. So the first measurement is accuracy at an equal packed peak against STEPQuant state plus a KV grid.

Closest works (HTML full text opened; the PDFs returned binary)
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12). It shows rounding biases retention per head: "rounding discards decay steps whose size falls below about half a ULP" (§3.1, Prop 3.1), and decay "predicts each head's measured update loss with a rank correlation ≥0.96" (§4.3). It fixes this with stochastic rounding, or a per-head fp32 scale times a remainder so that "rounding affects only writes" (§3.3, Alg. 1). Differs: tested only at fp32/bf16/fp16, it fixes the rounding rule rather than adding constants to the write, the delta-rule erase stays rounded, and there is no allocation.
- arXiv:2609.38169 STEPQuant (2026-09). It weights each unit's error by its lifetime and sets bits per unit under an average budget (Eq. 8, §3.2). At nominal 4 bits it averages 84.72 vs FP32 84.61 (Table 6). Its error model assumes "identical gates" in the reference and quantized runs (Prop 1), so it never studies how rounding shifts retention. It allocates no KV.
- arXiv:2611.38968 Joint KV/state (2026-11). It finds "when the per-token update … is smaller than the quantization step, the stored state freezes" (§4.3). It repairs this with an error-feedback residual that costs 16|S| bits per request. Widths are uniform and set by grid search (§4.5), and it reports that the KV and state errors add almost exactly.
- arXiv:2610.39931 GGA+PW (2026-10). It allocates per head with a squared-gradient cost solved by dynamic programming (Eq. 8, §4.2.3). There is no rounding-bias analysis, no claim that damage is monotone in bits, and no KV.
- arXiv:2611.01864 (2026-11). RTN errors from different steps "reinforce" each other (Prop 3), and the fix is stochastic rounding. It promotes the slowest-decaying half of heads, with INT4→INT5 Δℓ 0.825→0.006 (Table 5).

Ids
- 2612.29580 part: retention bias and per-head loss are published; the fix at every bit width is not.
- 2611.38968 part: joint state+KV, but uniform widths and EF instead of a law.
- 2609.38169 part: per-head allocation; gates assumed unchanged; no KV.
- 2610.39931 part: allocation; no bias, no KV.
- 2611.01864 part: RTN bias and the decay ranking.
- 2608.27513 DAMP part: decay-aware mixed precision (seen via a mirror and a listing only).
- 2611.12127, 2604.12374, 2606.15007 part: RTN bias at 16 bits; SR fixes it.
- 2609.39185, 2610.29545 PACE, 2610.15709 BDR part: change the rounding rule or schedule; no fixed law, no joint queue.
- 2610.15139 different: scale feedback.
- 2609.04098, 2608.30386, 2611.40077, 1901.06588 different: lifetime, horizon or swamping only.
- rStation/1, 2609.24298, 2610.19605, 2612.28739, 2611.07552 different: KV-only or rank-only allocation.

Is the need real: yes. People who store low-bit state in hybrids at 16K generation hit budget caps and loops (2611.38968, 2612.29580). Today they keep the state in fp32 or bf16 with SR, or use STEPQuant/GGA for the state, with the KV at one uniform width.

Strongest comparator: STEPQuant (or GGA+PW) for state widths, plus the best uniform KV width at the same packed peak. Also include the EF and SR arms, because the retention law must beat them at equal bytes, EF's residual counted.
```

Sources:
- [Cannot Forget, Cannot Stop (arXiv:2612.29580)](https://arxiv.org/html/2612.29580v1)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/html/2609.38169)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/html/2611.38968)
- [Low-Bit GDN Recurrent-State Quantization: GGA and PW (arXiv:2610.39931)](https://arxiv.org/html/2610.39931)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv:2611.01864)](https://arxiv.org/html/2611.01864)
- [LinQuant (arXiv:2610.39418)](https://arxiv.org/html/2610.39418)
- [DAMP (arXiv:2608.27513)](https://arxiv.org/pdf/2608.27513) (did not open; details from the [roboticscenter.ai mirror](https://www.roboticscenter.ai/research/papers/damp-decay-aware-mixed-precision-recurrent-state-quantization-2608))
- [Low-Discrepancy Dither (arXiv:2609.39185)](https://arxiv.org/html/2609.39185v1), [Nemotron 3 Super (arXiv:2604.12374)](https://arxiv.org/pdf/2604.12374), [PACE (arXiv:2610.29545)](https://arxiv.org/pdf/2610.29545), [ReplaySSM (arXiv:2610.13778)](https://arxiv.org/html/2610.13778v1): search snippets only
