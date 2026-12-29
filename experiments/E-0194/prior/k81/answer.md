# Codex: GO
```text
VERDICT: GO — Whether sacrificing recurrent rank beats sacrificing precision to accommodate more tokens at the same peak memory and natural-end accuracy remains open. Size unknown.

The proposed decision
1. Calibrate fixed key/query bases and estimate future log-probability damage for each head’s rank–precision combinations without task labels.
2. At capacity, compare marginal damage per freed byte across recurrent rank, recurrent precision and separate K/V precision.
3. Project the live state and pending writes once, continue reduced-space updates, and spend released memory on KV growth.

Closest published work (full texts opened)

SPARE, Nov 2026 — https://arxiv.org/pdf/2611.07552
§3.3: “SPARE performs recurrent reads and updates directly on the compact coefficient matrix”. Table 3 already compares input PCA with state PCA, scoring 61.32 versus 61.55 on OLMo Hybrid. Heterogeneous rank and compact recurrence are established. Rank is assigned offline.

Joint KV-Cache and Recurrent-State Quantization, Nov 2026 — https://arxiv.org/pdf/2611.38968
§6.6: “the joint (KV4,S6) cell from 0.100 to 0.555”. Error feedback achieves this GSM8K recovery but requires another 16 bits per state element (§6.2). The shared-budget grid uses uniform widths.

GGA+PW, Oct 2026 — https://arxiv.org/pdf/2610.39931
Appendix B.5: “both the window length and the bit width of every head are frozen.” Future-loss gradients, global state allocation and buffered writes already exist. Table 1 gives 50.92% versus 69.83% with PW-S8 on 4B at nominal four bits.

KV-COBRA, Sep 2026 — https://arxiv.org/pdf/2609.24298
§3.3: “marginal distortions equalize at the optimum.” Joint headwise rank–bit optimization already exists for KV using spectral distortion.

PM-KVQ, May 2025 — https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Equation 5 already prices first-order KV perturbations, aggregating by block.

Need and decisive comparison

Hybrid reasoning deployments face genuine exhaustion. The joint paper’s §6.6 reports 99.5% versus 48.5% budget hits for six-bit state versus bf16. This does not measure the proposed gain.

Compare against the identical joint queue with rank frozen, then SPARE-style optimized static ranks plus GGA+PW and progressive KV. Include adaptive subspace recycling. Measure paired natural-end correctness on fresh unselected items at equal physical peak bytes, including projection workspace, queues and metadata. Test whether predicted marginal damage orders actual interventions correctly.

Candidate IDs — full text checked
arXiv:2611.07552 | part | Fixed key-side subspaces and heterogeneous compact updates.
arXiv:2611.38968 | part | Joint memory split, uniform precision grid.
arXiv:2610.39931 | part | Downstream gradients and buffered writes, frozen widths.
arXiv:2609.24298 | part | Marginal rank–bit allocation confined to KV.
arXiv:2505.18610 | part | Capacity-triggered KV shrinking.
arXiv:2505.18610v2 | part | Same progressive blockwise method.
arXiv:2612.28739 | part | Adaptive value-side basis, offline ranks. Table 12, Dec 2026, https://arxiv.org/pdf/2612.28739 — GDN “+ Fixed subspace 19.57” versus “+ Subspace recycling 16.91” perplexity at matched ranks. Strong warning about fixed bases.

Candidate IDs — supplied listings only
arXiv:2610.36617 | part | Spectral state rank allocation in Mamba-2.
arXiv:2602.04852 | part | Structural key/query channel reduction.
arXiv:2602.02195 | part | Rank-informed recurrent head removal.
arXiv:2612.12939 | part | Memory-length-corrected Fisher state pruning.
arXiv:2612.02307 | part | Shared value basis and adaptive residual.
arXiv:2611.14246 | part | Online recurrent SVD, adaptive factors.
arXiv:2609.33051 | different | Retains full write state.
arXiv:2610.15709 | part | Buffered low-rank update bypass.
arXiv:2609.38166 | part | High-precision recent writes.
arXiv:2609.38169 | part | Propagated state error and precision allocation.
arXiv:2609.30950 | part | Readout-weighted recurrent quantization damage.
arXiv:2608.27513 | part | Decay-based recurrent mixed precision.
arXiv:2612.29580 | part | Selective head precision restores termination.
arXiv:2611.12127 | part | Recurrent rounding affects generation length.
arXiv:2611.40077 | different | Changes forgetting directly.
arXiv:2608.30386 | different | Checkpoint compression by decay.
arXiv:2612.07603 | different | Active state remains exact.
arXiv:2611.36893 | different | Compresses checkpoint differences.
arXiv:2612.17776 | different | Joint prefix reuse and recomputation.
arXiv:2610.14754 | different | State signals select KV eviction.
arXiv:2610.14754v2 | different | Same eviction decision.
arXiv:2609.02029 | part | Hybrid per-head KV residency.
arXiv:2612.18060 | part | Physical KV precision demotion under pressure.
arXiv:2612.14202 | part | Runtime mixed-precision KV implementation.
arXiv:2610.18642 | part | Gradient-weighted KV budget allocation.
arXiv:2605.08317 | part | Joint KV eviction and precision allocation.
arXiv:2605.06675 | part | Rate-distortion KV precision allocation.
arXiv:2506.08018 | part | Gradient-guided layerwise KV widths.
arXiv:2502.04420 | part | Sensitivity-based mixed K/V widths.
arXiv:2610.06479 | part | Future-output divergence prices KV eviction.
arXiv:2612.22714 | part | Query-weighted key precision.
arXiv:2606.24033 | part | RoPE-aware key bit allocation.
arXiv:2608.23599 | part | Graded rate-distortion KV allocation.
arXiv:2610.19605 | part | Mixed key precision by pair norm.
arXiv:2609.37988 | part | Learned cache precision and depth.
arXiv:2610.02815 | part | Online low-rank KV compression.
arXiv:2407.21018 | part | Query-guided key dimension reduction.
arXiv:2605.03562 | different | Key residual correction, withdrawn.
OpenReview:Ha1JYBbjAn | part | Per-head K/V allocation and scale interactions.
OpenReview:yjr2jX41qO | part | Channel-specific KV precision.
ACL:2026.findings-acl.1314 | part | Asymmetric K/V precision.
arXiv:2610.25431 | part | Search across decoder cache budgets.
arXiv:2605.18475 | different | Global weight precision allocation.
arXiv:2611.35589 | different | Fisher-based weight compression.
arXiv:2602.22268 | different | Joint adapter rank and weight precision during fine-tuning.
arXiv:2609.01587 | different | Global weight restoration.
rStation:kv_cache_pareto_frontier/1 | part | Question-guided KV precision upgrades.
rStation:kv_cache_pareto_frontier/9 | different | Measures recurrent crossover without joint allocation.

No attempted closest-paper PDF failed to open.
```

# Claude: GO
```
VERDICT: GO
Open decision: at equal bytes beside W4 and 2–4-bit KV, does cutting a GDN head's key rank cost less than cutting its bit width over 4K–16K sampled outputs? Size unknown. SPARE shows 4× state compression by rank at no loss on outputs of ≤48 tokens (OLMo 60.10→61.55 at 12.656 vs 50.625 MiB). 2611.38968 reports 4-bit state costs 0.3–1.8 nats. Nobody has put rank and width on one menu with KV, so that is the first measurement.

Closest works
- SPARE, arxiv.org/abs/2611.07552 (11-2026, v3 html): basis = "leading r eigenvectors of Σ" (state second moment, §3.1); "update and readout operate directly on the compact state" (§3.3); "greedily allocate additional dimensions to heads with the largest remaining spectral contributions" (§3.2). Shares the projection, writes in the subspace and greedy rank. Differs: basis from state, not keys/queries; spectral price, not gradient; FP32 state, no bits, no KV in budget; ≤48 greedy tokens.
- FastRebase, arxiv.org/abs/2612.28739 (12-2026, html first 100K chars): rank = smallest r meeting an energy target (§4.3 Eq. 16), plus a buffer of recent pairs; Qwen3.5-9B RULER-16K 93.52 vs 93.86. Differs: online rebasing, no bits, no KV trade.
- KV-COBRA, arxiv.org/abs/2609.24298 (09-2026, html first 100K chars): D(r,b) = projection loss + q(b)·quantization loss, solved "by integer enumeration" per head (§3.2), on a basis from calibration keys and queries. Same joint (rank, width) pricing, but for KV only, with no state and a non-gradient price.
- GGA+PW 2610.39931 and 2611.38968 (seen only in listings/snippets): bit-only state (and KV) allocation; these are arms G and S.

Ids from the files
2611.07552 part (pricing/bits/KV) | 2612.28739 part (bits/KV) | 2609.24298 part (KV only) | 2610.39931 part (no rank) | 2602.02195 part (whole-head removal only) | 2610.36617 part (Mamba-2, no bits) | 2612.02307 part (value basis; listing only) | 2609.33051 different (keeps full writes) | 2407.21018 part (KV channel prune) | 2610.02815 different (KV low rank) | 2609.38166 different (bits only) | 2609.37988 different (fine-tuned) | 2611.29497 different (KV actions) | 2603.08727 different | 2605.03562 different (withdrawn) | 2602.22268 different (weights) | 1807.08305 part (task-aware projection + ADC bits, theory) | 2604.11501 different (V projection).
Seen only on the web: SinkState 2611.14246 (low-rank state, no bits); 2612.07603 (int8 resting state, shared pool, no rank).

Is the need real?
Yes. Serving hybrids put state and KV in one pool (2612.07603). Practice today is bit-only allocation (GGA, 2611.38968) or rank-only allocation (SPARE, FastRebase). Neither has been tested on long outputs under a cap.

Strongest comparison
Arm G/S (bits only), plus a SPARE-H rank-only arm at the same bytes, the rest going to KV. Without the SPARE arm, any gain cannot be credited to mixing rank and width.

Settings
- Basis: SPARE uses state second moments, KV-COBRA uses keys+queries. Which one wins on GDN has not been measured; test both.
- Write queue: FastRebase keeps 4 recent pairs outside the subspace, close to PW's 8. Inherited.
- Exact window / first token: PM-KVQ keeps the first token exact; KVSink 2508.04257 cuts key error up to 81% by keeping sinks exact. Ours keeps 128 tokens.
- Calibration: SPARE and FastRebase use 128 WikiText-2 sequences of 2,048 tokens; our calibration texts are unspecified.
- Sampling: inherited, OPEN.
- Others (W4 AWQ, cap, KIVI code, metric, items): no published work sets them otherwise.

Not opened: GGA and 2611.38968 full text; second half of the FastRebase and KV-COBRA html.
```

Sources: [SPARE](https://arxiv.org/html/2611.07552v3) · [FastRebase](https://arxiv.org/html/2612.28739v1) · [KV-COBRA](https://arxiv.org/html/2609.24298v1) · [2611.38968](https://arxiv.org/pdf/2611.38968) · [GGA](https://arxiv.org/pdf/2610.39931) · [SinkState](https://arxiv.org/abs/2611.14246) · [Run Exact, Rest Compressed](https://arxiv.org/abs/2612.07603)

