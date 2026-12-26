```
VERDICT: GO — nobody has tested whether allocating head widths by measured single-head injection damage (recall text, confident tokens) beats GGA's gradient cost at equal state bytes. GGA itself measures this per-head injection KL but only to describe its results, and never allocates by it. Size unknown; this is the first measurement.

Closest works
1. GGA+PW, arXiv:2610.39931 (2026-10; full HTML read, including App. C). §3.1: "For each head, we introduce one quantization perturbation to its state, hold subsequent token inputs fixed, and measure the KL divergence … gives an empirical sensitivity I_u." App. C.2: I_u is a "descriptive analysis conducted after the experiment". Bits come from Eq. 8, a squared writeback adjoint times the residual, calibrated on 32×2048 WikiText-2 with no token weighting. Shares: per-head injection on Qwen3.5 GDN heads. Differs at the decision step: allocation uses the gradient cost; the text is generic, all tokens count, and injection is from FP rather than from a low-damage baseline. C.2: single-head KL is about 0.21% higher for GGA than for STEP. GGA@44 scores 50.92 vs @66 71.83 (Table 1), so allocation matters at low width.
2. ZeroQ, arXiv:2001.00281 (2020-01). §3.2: "The sensitivity of the 8-th layer when quantized to 4-bit … is defined as the KL-divergence between the output of these two models". Then Pareto/DP under a size budget. Same core recipe (inject, measure, solve under a budget) for CNN weight layers. Differs: object, text and tokens.
3. When Dynamic Scaling Fails, arXiv:2610.15139 (2026-10; HTML). Single-layer INT4 injection: "the first GDN layer alone accounts for 63–78%" (§8). "No learned or search-based allocation adds anything over the trivial heuristic" (§8). "We do not test within-layer … allocation." Differs: per layer, not per head. It warns that calibration-measured allocations overfit.
4. STEPQuant, arXiv:2609.38169 (abstract only): an analytic single-injection Gramian, with allocation by error magnitude × lifetime. Differs: it predicts damage rather than measuring it.
5. DAMP, arXiv:2608.27513 (abstract only): FP16/INT8 per channel by error × decay.

IDs
2610.39931 part (decision step) | 2609.38169 part (measured vs analytic) | 2610.15139 = NeurIPS2026-LCFM-173810 = NeurIPS2026:173810 part (per layer) | 2612.29580 part (pick slowest heads, 16-bit) | 2611.12127 different | 2611.38968 different (uniform widths) | 2609.24322 part (margin-driven allocation, weights) | NeurIPS2026-156960 different (predicts flips, no allocation) | 2605.20868 part (per-head KV bounds) | 2609.24298 part (KV head bits by KL) | OpenReview:Ha1JYBbjAn part (per-head KV) | 2611.07552 part (head ranks, equal state bytes) | 2612.28739 part (head rank by energy) | 2612.12939 part (Fisher, state channels, retrieval) | 2611.37751 part (Fisher knapsack, termination) | 2609.02029, 2609.32663, 2610.29545, 2610.15709, 2611.14418, 2611.01864 different

Is the need real: yes. Hybrid serving keeps the state at FP32/BF16 (2612.07603) or uses STEP/GGA. Near.md (2611.38968, its "open" note) lists matched-peak per-head allocation with GGA+PW as open. The recall/confident-token weighting has no published counterpart: one search found only gradient-weighted tokens.

Compare against: GGA+PW at the same packed bytes (4B 69.83). Also include two cheap arms: the trivial rule (protect the first GDN layers or slowest-decay heads, per 2610.15139 and 2612.29580), and plain ZeroQ-style injection KL on all tokens, to isolate the recall/confident weighting. Use calibration and test splits from different articles.

Seen only in listings: 2609.30950 (PDF would not parse), RateQuant 2605.06675, KVTuner, DAMP full text.
```

Sources: [GGA 2610.39931](https://arxiv.org/html/2610.39931) · [ZeroQ](https://arxiv.org/pdf/2001.00281) · [When Dynamic Scaling Fails](https://arxiv.org/html/2610.15139) · [STEPQuant](https://arxiv.org/abs/2609.38169) · [DAMP](https://arxiv.org/abs/2608.27513) · [Low-Bit Recurrent States](https://arxiv.org/pdf/2609.30950) · [RateQuant](https://arxiv.org/pdf/2605.06675) · [KVTuner](https://arxiv.org/pdf/2502.04420)
