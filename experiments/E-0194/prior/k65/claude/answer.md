```
VERDICT: GO — nobody has measured whether an online ranking of state-width cuts and KV cuts, using a paired-continuation log-odds value that can come out negative (a cut that helps), beats the current offline plans (arm G, GGA+PW + DP) at equal cap. Size unknown, so that comparison is the first measurement.

Closest works
- STEPQuant, arXiv 2609.38169 (2026-09), §3.2 Eq. 7–8: "minimize the lifetime-weighted reconstruction distortion", with L_u from the mean log retention, per head. "pivot selection and bit allocation are determined during offline calibration and fixed across requests". Shares: the age/retention-weighted state width. Differs: the score is distortion, not answer log-odds; it never treats a cut as beneficial; no KV; offline. Qwen3.8-27B long-generation 4-bit 80.51 vs FP32 80.60.
- QBitDelta, Research Square rs-12098009 (2026-12; seen only in a listing, page body would not open): "query- and retention-aware" per-head bits for GDN checkpoints, scored by KL. Shares: retention-aware head bits. Differs: checkpoints, KL, no KV.
- Joint KV/State Quant, arXiv 2611.38968 (2026-11), opened: the split comes from a measured grid, "rather than by solving (14) analytically"; §7.2: "The decay half-life does not order the layers." Shares: one budget for KV and state. Differs: uniform widths, offline, nothing per head, no forgetting value. The §7.2 result is a warning for any age-based score.
- Forget Faster, arXiv 2611.40077 (2026-11), full text: one κ for every head. "We show that changing the decay changes reasoning length, but not why"; content age is not measured. Shares: forgetting can raise accuracy. Differs: a weight edit at FP32 state, no precision.
- Cannot Forget, arXiv 2612.29580 (abstract only): nearest rounding "stalls updates smaller than half a unit in the last place"; GDN loses decay in its slowest heads. Shares: precision changes forgetting. Differs: 16-bit only, a repair rather than an allocation.

Ids from the files
- 2611.38968: part (joint budget; offline uniform)
- 2610.39931 GGA+PW: part (head bits; distortion, no KV; not opened)
- 2611.40077: part (forgetting helps; no precision)
- 2612.29580: part (rounding vs forgetting; 16-bit)
- github Jeevash23: part (imposed half-life cost; no quant)
- 2609.04098: different (overwrite stated qualitatively)
- 2608.30386 DASC: part (decay horizon; checkpoints)
- 2612.07603: different (running vs resting precision)
- 2611.29497 Gossamer: part (online utility over evict/merge/quantize; KV only)
- 2505.18610 PM-KVQ: part (progressive KV; no state)
- OpenReview:b47jrUdTcU StacKV: part (age quotas for KV)
- 2610.14754 GateSight: different (eviction signal)
- 2610.15139, NeurIPS2026-LCFM-173810: part (per-layer allocation collapses to the first layers)
- 2611.01864: different (error structure)
- 2612.28739, 2611.07552: different (rank, not bits)

Need: it is real. Serving hybrids under a cap pick uniform or offline per-head widths today (STEPQuant, GGA+PW, the 2611.38968 grid) and decide KV separately.

Baseline to beat: GGA+PW + DP at the bytes left beside the KV (arm G), plus STEPQuant's lifetime-weighted allocation. Run both with κ=2.

Settings
- Error feedback: 2611.38968 shows it matters. Without it, an 8-bit state takes GSM8K from .600 to .345. Arm S leaves it out, so S is handicapped.
- κ=2: set by 2611.40077 on MATH-Dev with FP32 state. Inherited; untested at low-bit state.
- Head protection: STEPQuant shows that protecting 1.39% of heads gives +6.70 points. Any head-level arm must include it.
- Per-layer age/decay ordering: shown not to hold (2611.38968 §7.2).
- Exact first token (PM-KVQ): inherited, left out.
- Sampling: inherited, OPEN.
- Others (W4 AWQ, items, cap ledger, exact window, KIVI code, metric): no published work sets them otherwise.
```

Sources:
- [STEPQuant](https://arxiv.org/html/2609.38169v1)
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
- [2611.38968](https://arxiv.org/html/2611.38968v1)
- [2611.40077](https://arxiv.org/html/2611.40077)
- [2612.29580](https://arxiv.org/abs/2612.29580)
- [2607.08032](https://arxiv.org/html/2607.08032v1)
- [RDKV](https://arxiv.org/pdf/2605.08317)
- [HeadWiseKV](https://arxiv.org/pdf/2609.02029)
- [DeltaS](https://arxiv.org/pdf/2609.27470)
- [2612.07603](https://arxiv.org/html/2612.07603v1)
- [2609.04098](https://arxiv.org/pdf/2609.04098)
- [FlashQLA](https://arxiv.org/pdf/2611.32039)
- [DASC](https://arxiv.org/pdf/2608.30386)
- [2610.39931](https://arxiv.org/pdf/2610.39931)
