```
VERDICT: GO — no one has chosen GDN head widths by the actual measured output loss of a single head's codec error, so nobody knows whether this beats GGA's Eq. 8 gradient price at equal bytes (size unknown). The first measurement is that comparison at matched bytes.

Steps: (1) write one head's real codec residual at every step of a calibration text; (2) score the probability lost at tokens the FP model is sure of; (3) sum over heads, weight each text equally; (4) solve an integer program under a byte cap.

Closest works:
- GGA, arXiv 2610.39931 (2026-10), §3.1: "For each head, we introduce one quantization perturbation to its state, hold subsequent token inputs fixed … measure the KL divergence". This gives I_u, which is only a diagnostic (Fig. 1). The allocation uses Eq. 8, a squared-adjoint × residual² price, solved by global DP. Shares steps 1, 3, 4. Differs at step 2: the measured cost never drives allocation, and the metric is KL. Result: GGA+PW 69.83 vs STEP+PW 63.67 (4B).
- STEPQuant, arXiv 2609.38169 (2026-09), §3.2: "each unit u is an entire head in Qwen". Cost = reconstruction distortion × a lifetime weight taken from gate retention, Eq. 6–8. Differs at step 1: error growth is modelled, not run through the text.
- Low-Bit Recurrent States, arXiv 2609.30950 (2026-09), §3: closed-form decay/range cost; for GDN "only decay determines widths". §4: 2-bit decay allocation gives excess NLL 0.219 vs 0.057 for the uniform block quantizer. So an analytic proxy can lose to uniform. Differs at steps 1–2.
- ReQAT, arXiv 2606.15682 (2026-06), abstract: "FP4 failures concentrate on low-entropy tokens", Fig. 2d/e. This supports step 2, but for weights, and nothing is allocated.
- KL Lens, arXiv 2604.13440 (2026-04): forward-only KL with one layer quantized at a time, for SSM hybrids. Weights only, threshold split, no byte-capped solver.
- QBitDelta, Research Square rs-12098009 (2026-12): per-head GDN widths from error surviving to later queries; −66% KL vs uniform 4-bit. Seen only in a listing; the full text did not open. Must be read before planning.

On-file ids:
2610.39931 part (step 2) | 2609.38169 part (step 1) | 2208.11580 OBC part (measured per-layer loss + DP; no recurrence) | 2611.07552 SPARE part (per-head ranks by covariance) | 2612.29580 part (heads kept FP32 by slowness; log p(</think>) at the FP32 stop measured; 16-bit) | 2609.24298 KV-COBRA part (DP cut the summed surrogate 12–16% but PPL rose ~0.5 → step-3 additivity risk) | 2509.12019 AMQ part (measured JSD, search) | 2611.28318 part (measured NLL, equal bytes) | 2607.00908 TASA part (ILP on layer scores) | 2611.37751 RTAQ part (Fisher knapsack) | 2609.24322 part (top-1 gap drives allocation, retrieval) | 2605.02404 part (EAR metric only) | 2610.00694 part (flips ≈ TV) | 2608.06564 part (margin model) | 2610.15139 different (per layer) | 2611.38968 different (uniform widths) | 2610.15709 different (rounding rule) | 2612.28739 different (rank) | 2611.12127, 2612.07603, 2611.01864, NeurIPS2026:173810 different (no head allocation) | rStation/1, 2611.14418 different.

Need is real: anyone serving a hybrid like Qwen3.5 at a state-byte cap. Today they use GGA/STEP-style proxy-priced DP. The gap between the two proxies (≈6 pts) and proxies losing to uniform show the choice of cost changes accuracy.

Baseline to beat: GGA Eq. 8 + DP with PW, at matched persistent bytes (b_eff, Eq. 26). Also include an arm that allocates from GGA's own measured single-head KL (I_u), to isolate the effect of step 2.

Not opened: QBitDelta full text, DAMP, PACE (listing only); the last ~20% of the GGA/STEPQuant HTML (appendices).
```

Sources: [GGA](https://arxiv.org/html/2610.39931) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950) · [ReQAT](https://arxiv.org/html/2606.15682) · [KL Lens](https://arxiv.org/html/2604.13440) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [DAMP](https://arxiv.org/html/2608.27513) · [PACE](https://arxiv.org/pdf/2610.29545)
