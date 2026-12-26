```text
VERDICT: GO
Whether attention-weighted marginal coding error beats oldest-first demotion at identical per-token memory and precision counts remains unresolved; size unknown. Measure that first. The allocation principle itself is already published.

Proposed steps
1. Maintain a decayed average of generated-query attention received by each 128-token block.
2. Estimate the incremental coding error of its next 4→3→2-bit transition.
3. When admission exceeds the cap, repeatedly demote the eligible block minimizing their product.
4. Isolate selection quality against oldest-first with identical width counts throughout generation, then compare with PM-KVQ.

Closest works — full texts opened

[Geodesia-KV](https://arxiv.org/pdf/2608.23599), August 2026, §§3.1–3.3, Eq. 3. “Once a block exits the recent window (regulated via a retire after parameter), its assigned precision becomes immutable.” Already combines causal EMA attention and reconstruction error in a constrained block allocator. Uses analytical precision assignment. Table 3 reports PG-19 perplexity 15.490 at 4.989 resident bits/value versus KIVI-4’s 15.475 at 5.031. This cannot establish the proposed selection gain.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), July 2026 revision, §3.1. “decreasing them in the order of 16, 8, 4, and 2 bits.” Already shrinks existing KV when memory fills. Sensitivity allocation concerns transformer blocks.

[Gossamer](https://arxiv.org/pdf/2611.29497), November 2026, p.7, Eqs. 6–7. “the candidate token tc (identified as the one with the lowest priority score Ψ(tc)) must be acted upon.” Reconstruction fidelity then determines whether to quantize, merge or evict. Candidate selection precedes distortion evaluation.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026, §5.2, Fig.11. “Downshift demotes layers in the order of an offline damage profile.” At equal reclaimed bytes, profiled order adds 37–79% less KL divergence than random. This establishes that ordering matters across layers, leaving temporal block selection unresolved.

[RDKV](https://arxiv.org/pdf/2605.08317), May 2026, conclusion. “A natural extension is streaming re-budgeting: re-running the allocation during decoding”. Its allocation freezes after prefill.

File IDs — part means shared mechanism; † means project listing only.

arXiv:2608.23599 | part | 1–3, analytical block assignment
arXiv:2505.18610v2 | part | 3, progressive shrinking
arXiv:2505.18610 | part | 3, same work
arXiv:2611.29497 | part | 2–3, separate candidate and action decisions
arXiv:2612.18060 | part | 3–4, layer demotion
arXiv:2605.08317 | part | 2, frozen allocation
arXiv:2603.08727 | part | 1–3, heavy-hitter retain/quantize/evict
arXiv:2605.23200† | part | 1, mass-based retention quotas
arXiv:2604.11501v2† | part | 2, weighted projection error
arXiv:2611.10096† | part | 1–2, multi-agent precision allocation
arXiv:2609.37988† | part | 3, learned layer choices
arXiv:2611.38968† | part | joint state/KV quantization
arXiv:2612.28739† | different | recurrent rank compression
arXiv:2606.26472† | part | 1, recent-query eviction
arXiv:2610.11245† | different | read precision, retained bits unchanged
rStation:kv_cache_pareto_frontier/1† | part | 1–2, question-guided page upgrades
arXiv:2610.19605† | part | 2, channel salience
arXiv:2610.18642† | part | 2, gradient-weighted allocation
arXiv:2605.06675† | part | 2, rate-distortion allocation
arXiv:2608.28911† | part | 1–2, semantic precision selection
arXiv:2608.05326† | part | 3, recoverable window quantization
arXiv:2510.01290† | part | 3, thought-level compression
arXiv:2512.19206† | part | 1–2, query-aware salience
arXiv:2612.22714† | part | 2, query-weighted error
arXiv:2611.28171† | different | query-time refinement
arXiv:2610.05685† | part | 4, matched-byte precision/count comparison
arXiv:2610.03007† | part | 2, payload-aware deletion
arXiv:2610.22130† | part | 2, eviction perturbation
arXiv:2606.03928† | part | 2, value-aware eviction
arXiv:2609.33536† | part | 3, runtime fidelity management
arXiv:2612.14202† | part | 3, mixed-precision serving
arXiv:2609.07966† | different | admission-time configuration
arXiv:2607.16184† | different | expert-weight demotion
arXiv:2608.27513† | different | recurrent error decay
arXiv:2610.39931† | different | calibrated state allocation
arXiv:2609.38166† | different | periodic state requantization
arXiv:2611.07552† | different | fixed recurrent projection
arXiv:2609.24298† | part | 2, bit/rank optimization
arXiv:2606.24033† | part | 2, positional distortion proxy
arXiv:2606.08635† | different | transfer precision
arXiv:2612.16389† | part | 2, streaming block geometry
arXiv:2502.04420† | different | offline layer allocation
arXiv:2506.08018† | different | gradient-based layer allocation
2026.findings-acl.201† | part | offline quantization/eviction
ACL:2026.findings-acl.201† | part | same work
acl:2026.findings-acl.201† | part | same work

Need and strongest comparison

Long-reasoning inference operators already reclaim memory through progressive quantization and pressure-triggered demotion. Compare directly against Geodesia-KV adapted to the same ladder, PM-KVQ, oldest-first, attention-only and error-only. Report generated-answer accuracy, cap hits, actual peak bytes and demotion latency.

The proposed rule does not allocate recurrent-state memory. A two-bit floor also imposes a finite maximum length. Neither joint optimality nor indefinite fixed-memory generation follows.

TenureKV surfaced only in search listings. No selected full-text PDF failed to open.
```