```
VERDICT: GO — nobody has measured whether, at equal bytes, dropping state key rows beats lowering state or KV precision under the deployed codec (FP8 PW queue, 2-8 bit) on a W4 hybrid, so the size is unknown. That equal-byte comparison is the first measurement.

Closest works (full text opened unless marked):
- arXiv 2612.12939 "Corrected Fisher" (2026-12, HTML). Sec. 2.1: "The shared query–key dimension dk indexes the rows of Ht". Fisher is squared next-token-loss gradients of channel masks (Eqs. 5-6), allocated greedily per head. Table 3, Qwen3.5-2B hybrid, ρ=50 % (GDN only): RULER16K 63.32 → 67.56. Sec. 5 applies the same window correction to GGA 4-bit quantization, separately. Shares: steps 1-2 (gradient cost of dropping rows). Differs: it never prices row-dropping against quantization on one byte budget, uses no deployed-codec errors, and leaves out the KV cache.
- arXiv 2605.08317 RDKV (2026-05, HTML). Concl.: "Eviction emerges as the zero-rate boundary of the same curve as quantization". Lagrangian knapsack over {0,2,4,8,16} bits. Table 4: joint 47.43 vs quant-only 39.06 vs evict-only 42.53. Shares: step 3 (choosing damage per byte across drop and quantize). Differs: transformer KV only, weights from attention rather than gradients, no state.
- arXiv 2610.39931 GGA+PW (2026-10, HTML). Eq. 8 weights the squared residuals of candidate quantizers on FP snapshots by the writeback adjoint. Per-head DP over widths, KV excluded (App. B.5). Shares: the precision-cost half. Differs: no row dropping, no KV.
- arXiv 2602.04852 (2026-02, HTML). Structured d_k pruning; Grad criterion = first-order Taylor; hybrids are "future work" (Sec. 6).

IDs:
2612.12939 part (steps 1-2) | 2605.08317 part (step 3, KV only) | 2610.39931 part (cost) | 2602.04852 part (step 1) | 2611.38968 part (joint KV/state widths, no pruning) | 2611.07552 SPARE part (rank per head at state bytes, no gradient; note only) | 2612.28739 FastRebase different (energy rank) | 2602.02195 different (head removal) | 2610.36617 different (Mamba-2 basis) | 2612.02307 different (shared basis) | 2611.29497 Gossamer part (evict/merge/quant utilities, transformer; note only) | 2603.08727 ARKV part (BF16/FP8/evict tokens; note only) | 2026.findings-acl.201 HqeKV part (KV only) | 2611.35589 different (weights) | 2208.11580 different (weights) | 2609.38169 STEPQuant different (seen only in a listing)

Is the need real? Partly. Row pruning is published for throughput (2612.12939 Table 4: 2.03× at ρ=30 %), and RDKV shows that in KV, joint drop-or-quantize beats either alone by 4.9-8.4 points. Today a hybrid deployer would use GGA+PW widths plus a uniform KV width, with no row dropping.

Strongest comparison: GGA+PW at the same bytes (arm G), plus Corrected Fisher pruning on top of GGA+PW, plus an RDKV-style λ rule on KV.

Settings that published work sets otherwise or shows to matter:
- Gradient calibration window: Fisher at 2K vs 32K gives retrieval 33.80 vs 38.86 at ρ=30 % (2612.12939 Table 1). The correction recovers 38.88. Ours must state its window.
- Pruning granularity: 2612.12939 uses blocks of 16 channels, at least 32 channels per head. Not set by us.
- Errors added together: 2611.38968 calls KV/state errors "weakly super-additive". This supports our additive cost, but it was measured without row dropping.
- Error source: GGA uses FP-snapshot residuals; ours uses deployed-codec errors (our departure).
- PM-KVQ keeps the first token exact; ours does not (inherited).
Other settings (W4 AWQ, sampling, items, cap, KIVI code): no published work sets them otherwise.
Not opened: SPARE, Gossamer, ARKV, HqeKV (seen only as notes). The PDFs for 2612.12939, 2602.04852 and 2605.08317 would not decode; their HTML versions were read.
```
