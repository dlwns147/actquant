```
VERDICT: GO
Still open: would allocating per-head GDN state widths by losses measured on the model's own replayed generations, scored on confident full-precision tokens and taking the worst case across texts, beat the strongest current practice (GGA: gradient cost on WikiText, averaged over snapshots) at equal bytes? Size unknown. Nobody has measured it, so the first measurement is GGA vs replay-max at @44/@66 on GGA's seven-task macro-average.

Closest works
- arXiv:2610.39931 GGA (2026-10; full HTML opened). §4.2.2: Eq. 8 "uses diagonal sensitivity weighting on the reference trajectory…" and "averages over the calibration snapshots". §5.1: "offline calibration on 32 segments from the WikiText-2 training set". The measured KL I_u in §3.1/App. C.2 is only a diagnostic, "a single intervention on each head". No predicted-vs-measured comparison is given. Shares: per-head state widths, global budget. Differs at every step: the cost is first-order, the texts are a corpus, the aggregate is a mean, all tokens count. Measured stakes: 4B @44 GGA 50.92 vs STEP 31.44, and 69.83 with PW.
- QBitDelta, Research Square rs-12098009 (seen only in a listing; the page had no body text). It scores candidate widths per GDN head by reconstruction error that survives to later calibration queries, plus the shift in head output. Reported KL vs uniform 4-bit: −66.5% on 0.8B. This is the nearest "measure at candidate widths" result. Its aggregate and texts are unknown, and it has no long-generation tail.
- arXiv:2609.30950 (2026-09; opened). An Eq. 4 high-rate rule uses decay only, with "no calibration data" and no KL measured at candidate widths.
- arXiv:2208.11580 OBC (on file). Measures the loss per layer at each candidate width, then runs a DP, but for weights, with additive mean losses.
- Self-calibration, NAACL 2025 (2410.17170; abstract only). Calibrating on the model's own generations is competitive with or better than real data, but this is for weights.

Ids from the files
2610.39931 part (step: cost/texts/aggregate) | 2609.38169 part (local metric) | 2609.30950 part (rule, no measurement) | 2608.27513 part (decay) | 2610.29545 part (ranks heads by retained error, mean) | 2611.38968 part (uniform widths) | 2612.29580 part (replay log-p drop of a confident token, bf16, no allocation) | NeurIPS2026:173810 / LCFM-173810 part (learned per-layer allocation collapses) | 2208.11580 part (weights) | 2611.35589 part (Fisher × measured error, weights) | 2609.25916 part (end-to-end search, weights) | NeurIPS2026-156960 part (first-order under-predicts flips; FP margin predicts) | 2608.06564 part (margin model) | 2609.24322 part (top-gap allocation, retrieval) | 2605.02404 part (EAR metric) | 2405.00632 part (confidence drop) | 2612.21564 part (measured KL choice, KV; accuracy did not follow) | 34VlQmtqkM part (margin composition) | 2611.37751 part (Fisher knapsack, MoE) | 2610.38095 part (AutoQuantize, weights) | 2505.18610 different (KV) | 2611.12127 / 2612.07603 / 2610.15709 / Q-Mamba / Quamba2 different (codec, not allocation) | 2611.28318 / 2610.25431 / 2509.08315 / 2605.18475 / 2607.23047 different (search over weights/KV)

Need: real. Anyone serving Qwen3.5 with low-bit GDN state today would use GGA (or PACE/DAMP heuristics), calibrated on corpus text and averaged. The tail is unmeasured. Two warnings: LoopDelta's KL-optimal choices did not improve accuracy, and 173810 found allocation worth little at 32K. A plan must show accuracy, not only KL. Note too the bf16 replay noise of about 0.5 nat per 512 tokens: a max taken over texts must clear it.

Strongest comparator: GGA (+PW) at equal packed bytes, with the measured I_u single-head KL as a second baseline.
Did not open: QBitDelta body, the KL Lens full text (2604.13440), the PACE full text (abstract only).
```

Sources:
- [GGA 2610.39931](https://arxiv.org/html/2610.39931)
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
- [Low-Bit Recurrent States 2609.30950](https://arxiv.org/html/2609.30950)
- [PACE 2610.29545](https://arxiv.org/abs/2610.29545)
- [KL Lens 2604.13440](https://arxiv.org/abs/2604.13440)
- [Self-calibration 2410.17170](https://arxiv.org/abs/2410.17170?context=cs)
- [STEPQuant](https://arxiv.org/pdf/2609.38169)
- [Joint KV/state 2611.38968](https://arxiv.org/pdf/2611.38968)
