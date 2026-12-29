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