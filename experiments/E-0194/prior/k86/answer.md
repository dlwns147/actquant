# Codex: GO
```text
VERDICT: GO — Whether sacrificing recurrent key rows beats reducing state or KV precision at the same live memory limit remains open; size unknown. First measure the difference in naturally completed correct answers at matched packed peak bytes.

The proposed steps
1. Calibrate future prediction sensitivity to recurrent-state errors.
2. Estimate row deletion damage using the deployed representation, and combine it with precision damage.
3. As KV grows, choose the least damaging of three actions per byte reclaimed.

Closest works, full texts opened

[Lee & Lee, December 2026](https://arxiv.org/pdf/2612.12939), §3, Eq. 10: “For Corrected Fisher, this score is the sum of Fisher importance over the channels in the block”. They already allocate recurrent channels globally using downstream gradients. Table 1, 30% retained, improves RULER from 36.67 to 40.75 over Fisher. Table 5 separately corrects quantization sensitivity. No joint action selection.

[GGA+PW, October 2026](https://arxiv.org/pdf/2610.39931), §4.2 and Appendix B.3: “Candidate costs retain the squared-gradient weighting in Eq. (8)”. They calibrate with an FP8 write queue and FP32 historical state, then optimize head widths globally. No deletion or KV exchange.

[Joint KV/state quantization, November 2026](https://arxiv.org/pdf/2611.38968), §4.5: “We answer it by measuring L on a grid of (bkv,bs) pairs”. Already solves the shared-budget problem for uniform precision pairs. No row selection or online exchange.

[RDKV, May 2026](https://arxiv.org/pdf/2605.08317), Theorem 3.3 discussion: “Tightening the budget B raises λ and pushes more units past the zero-rate boundary into eviction.” Already unifies deletion and precision through rate-distortion optimization, confined to KV.

[MultiAlloc, October 2026](https://arxiv.org/pdf/2610.18642), Appendix p.12: “profiling and budget-aware allocation are performed offline.” Gradient-weighted KV allocation beats PM-KVQ 46.35 versus 44.95 at 423 MB, Table 1. No online reallocation.

File IDs — full-text evidence above; remaining entries listing-only
2612.12939 | part | gradient-ranked recurrent channel removal
2610.39931 | part | writeback gradient × candidate residual, state DP
2611.38968 | part | joint memory frontier
2605.08317 | part | deletion as zero-bit allocation
2610.18642 | part | gradient-weighted KV budget
2602.04852 | part | structural Q/K pruning and gradient comparator
2611.07552 | part | heterogeneous key-side state ranks
2612.28739 | part | adaptive state basis and rank
2610.36617 | part | spectral state rank allocation
2612.02307 | part | value-basis state reduction
2602.02195 | different | diagnoses state rank
2609.38169 | part | future writeback error propagation
2609.30950 | part | readout Gramian weighting
2608.27513 | part | decay-weighted state precision
2608.30386 | part | decay-based checkpoint compression
2610.15709 | different | preserves low-bit updates
2610.15139 | different | scale feedback diagnosis
NeurIPS2026-LCFM-173810 | different | same feedback diagnosis
2612.29580 | different | rounding and stopping failure
2611.12127 | different | state precision and generation length
2611.40077 | different | changes forgetting directly
2505.18610v2 | part | progressive KV downgrades
2505.18610 | part | same method, earlier version
2506.08018 | part | gradient-ranked KV precision
2502.04420 | part | layerwise KV width search
2605.06675 | part | rate-distortion KV allocation
2609.24298 | part | joint KV rank and bits
2608.23599 | part | one-way KV precision changes
2612.18060 | part | online memory reclamation
2612.14202 | part | serving-time KV precision policies
2611.29497 | part | constant-budget KV utility
2603.08727 | part | online KV importance
2609.07966 | part | budget-conditioned compression choice
2609.37988 | part | learned KV compression choices
2610.05685 | part | byte-matched count versus precision
2510.10964 | part | reasoning memory trade-offs
OpenReview:b6qQmQ2F13 | part | memory-optimal reasoning
OpenReview:Ha1JYBbjAn | part | KV precision interactions
2026.findings-acl.201 | part | KV eviction and quantization
ACL:2026.findings-acl.201 | part | duplicate HqeKV
acl:2026.findings-acl.201 | part | duplicate HqeKV
2608.05326 | part | recoverable quantized eviction
2610.09827 | part | low-bit key pruning
2611.35589 | part | Fisher-weighted error allocation
2605.18475 | part | arbitrary-budget bit allocation
Choi:WarpQuant | part | output Fisher and residual per byte
release:WarpQuant | part | same weight allocation
2612.17776 | different | joint checkpoint reuse scheduling
2610.14754v2 | different | recurrent signal selects KV eviction
2610.14754 | different | same cross-memory signal
2609.27470 | different | state guides video KV eviction
2609.02029 | part | hybrid KV residency budget

Need and decisive comparison

Hybrid reasoning serving has a real problem. Joint quantization §6 reports Qwen3.5-4B GSM8K accuracy 60.0% BF16, 59.5% KV4, 34.5% state8, and 3.0% KV2/state8. These establish sensitivity, not the proposed gain.

Compare against a jointly optimized frontier combining Corrected Fisher pruning, GGA+PW and MultiAlloc/PM-KVQ, including the best static split. Ablate deployed-error scoring and online exchange separately. Measure interaction error before trusting additive costs. No closest PDF failed to open.
```

# Claude: GO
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

