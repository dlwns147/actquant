```
VERDICT: GO. Fixed per-head state-width allocation that protects long-lived heads under a budget is already published (STEPQuant, GGA, DAMP, "Cannot Forget"). What is still lost is accuracy at the same nominal 4-bit budget: the best published allocator, GGA+PW-S8, reaches 69.83 vs FP32 75.54 on Qwen3.5-4B (−5.7 pt) and 78.63 vs 79.95 on 9B (−1.3 pt) (arXiv:2610.39931, Table 1). Nobody has measured whether choosing bands from answer-writing tests and capping forgetting in them closes any of that. That is the first measurement.

Closest works:
- STEPQuant, https://arxiv.org/abs/2609.38169 (2026-09), §3.2 Eq. 8: minimize Σ L_u d_u(b_u) subject to Σ n_u b_u ≤ b̄ Σ n_u, with L_u = Σ exp(2jℓ_u) built from each head's mean log retention. This is a lifetime-weighted (forgetting-weighted) fixed per-head allocation. Differs at step 1 (lifetime proxy, not answer tests) and step 2 (weighted cost, not a cap). Table 1: 27B reaches FP32 at 4.62 bits.
- GGA+PW, https://arxiv.org/abs/2610.39931 (2026-10): "allocate head bit widths under a model-wide mixed-precision budget", with residuals weighted by squared gradients of future LM loss. This already favors widths by downstream effect. Differs at step 1: calibration loss, not band tests; "allocated across the entire model", with no band constraint.
- Cannot Forget, Cannot Stop, https://arxiv.org/abs/2612.29580 (2026-12), §4.3 Table 1: "Keeping the slowest 10% in fp32 removes most of the degradation, whereas keeping a random 10% in fp32 removes none" (88 % [77, 99] of excess budget hits). Heads are chosen by lost updates, not by layer. Only 16/32-bit formats tested.
- DAMP, arXiv:2608.27513 (2026-08), abstract only: "jointly considers quantization error and decay-based error retention". Channel level, FP16/INT8, 9.9 bits.
- QBitDelta (Research Square rs-12098009): seen only in a search snippet; the page would not open. Per that snippet: retention- and query-aware fixed per-head bits, −66 % KL vs uniform INT4.

Ids from the files:
2610.39931 part (step 1: loss gradient, no bands) | 2609.38169 part (step 2: lifetime weight in place of a cap) | 2608.27513 part (channel level, ≥8-bit) | 2612.29580 part (slow-head protection, 16-bit only) | 2609.30950 part (Gramian weights, NLL) | 2610.15139 / NeurIPS2026:173810 part (learned per-layer allocation collapses to the first layers and is worth nothing at 32K) | 2612.28739 FastRebase part (per-head rank, not bits) | 2611.07552 SPARE part (per-head rank) | 2609.04434, 2612.23920, 2612.21548 part (step 1: answer tests locate memory roles, no allocation) | 2611.38968 different (uniform widths) | 2612.07603 different (FP32 active slot) | 2610.15709 different (rounding rule) | 2609.04098 different (weights) | 2208.11580 OBC part (budgeted DP solver) | 2607.00908 TASA part (task vs PPL layer ranks, weights) | 2611.37751 RTAQ part (protects components active before </think>, MoE weights) | 2608.30386 DASC different | github inside-deltanet part (layer half-life, no quantization) | 2502.04420, 2610.25431 different (KV).

Is the need real (from what I opened): yes. Hybrid serving (Qwen3.5 in vLLM) runs BF16 or FP32 state today. Research allocators come close at 9B/27B but leave about 5.7 pt at 4B with 4-bit state. vLLM's BF16 default alone costs up to 9.2 pt (2612.29580). One warning: 2610.15139 found learned per-layer allocation no better than dropping the state at 32K. So band choices need a held-out check.

The plan must compare with GGA+PW-S8 at the same nominal 4-bit budget, including the window bytes. It should also run STEPQuant's lifetime allocation and the simple "slowest-decay heads at high width" rule as controls.

Opened in full text: STEPQuant, GGA, Cannot Forget (each read only through the first 100k characters). DAMP was abstract only. The other ids were judged from the on-file notes.
```

Sources:
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/abs/2609.38169)
- [GGA + Pure-Write Sliding Windows (arXiv:2610.39931)](https://arxiv.org/abs/2610.39931)
- [Cannot Forget, Cannot Stop (arXiv:2612.29580)](https://arxiv.org/abs/2612.29580)
- [DAMP (arXiv:2608.27513)](https://arxiv.org/abs/2608.27513)
- [QBitDelta (Research Square)](https://www.researchsquare.com/article/rs-12098009/v1)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
