# Codex: GO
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

# Claude: GO
```
VERDICT: GO
Open decision: at identical bytes and identical widths at every token, does demoting the block with the least decayed attention mass x step error beat oldest-first demotion in long generation? Size unknown, nobody measured it, so that is the first measurement.

Closest works
- Geodesia-KV, arXiv:2608.23599 (2026-08), HTML opened.
  §3.1: "mb(t)=0.9·mb(t−1)+0.1·mbnew"
  §3.3: minimize "∑b mb·eb(Lb) s.t. ∑b βb(Lb) ≤ B"
  §3.2: demotion 16→4, "no promotion back"
  Shares: the score (EMA attention mass x level error) and monotonic demotion of 64-token pages.
  Differs at "when": precision "becomes immutable" once a block leaves the recent window. Demotion is not triggered by a cap. No oldest-first arm. Only perplexity is reported. Its 8B graded+RD gives 10.54 PPL at 4.99 bits vs 8.21 for uniform 3-bit (Table 1), so mass-weighted grading is not shown to win.
- DiffKV/LeanKV, arXiv:2412.03131v3 (2024-12), HTML opened.
  §4: the "least significant token … is considered for further downgrading … re-quantized to lower precision or pruned"
  Shares: online demotion by score during decode (K8V4→K4V2→pruned).
  Differs: "Rather than imposing a fixed memory budget", it uses thresholds, not a cap. The score has no decay and no error term. No recency ablation.
- ARKV, arXiv:2603.08727 (2026-03), HTML opened.
  "triggered when the KV cache reaches the limit"; score μ+γσ² of attention, tiers original/FP8/evict.
  Shares: a hard cap and online, attention-ranked demotion.
  Differs: no error term, one quantized level, no recency arm.
- PM-KVQ, arXiv:2505.18610v2 (2026-07), HTML opened.
  §3.1: "gradually decreasing them in the order of 16, 8, 4, and 2 bits" once memory is full.
  Shares: cap-triggered stepwise shrinking. This is the named comparator.
  Differs: no per-block selection order. Its budget allocation is per layer and offline. No order ablation.
- Downshift, arXiv:2612.18060 (2026-12), HTML opened to 100k chars.
  Nested INT8→4→2 codes. Under memory pressure it picks the requests "that free the most blocks".
  Differs: selects requests, not blocks. It measures SLO, not accuracy.

Ids
- 2608.23599 Geodesia-KV: part. Score is the same; the trigger and the oldest-first test differ.
- 2412.03131 DiffKV (web only): part. Has online demotion; no cap, no error term.
- 2603.08727 ARKV: part. Has the cap; no error term or ladder.
- 2505.18610 / 2505.18610v2 PM-KVQ: part. Has the ladder; no selection.
- 2612.18060 Downshift: part. Selects requests.
- 2605.08317 RDKV (abstract only): different. Allocates once after prefill.
- 2610.11245 ReadKV: different. Precision chosen at read time.
- 2605.06675 RateQuant, 2610.18642 MultiAlloc, 2502.04420 KVTuner, findings-acl.201 HqeKV, 2610.19605 PN-Mix, 2512.19206 MixKVQ, 2611.10096: different. Static allocation.
- 2605.23200 AMS, 2610.02235: different. They evict tokens and do not quantize.
- 2611.38968: different. Uniform state widths only.

Is the need real?
Yes. Long-CoT serving under a cap is the setting of PM-KVQ (+8% at matched memory), ARKV and Downshift. Today people either shrink everything in age order (PM-KVQ) or rank by attention without an error term (ARKV, DiffKV).
The method shrinks KV only, while the goal also names recurrent state. No paper I opened puts state in the same cap. Your plan would also need a state arm, or must say that state is out of scope.

Baseline to beat
PM-KVQ progressive shrinking. Also run the Geodesia-KV mass x error allocator frozen at retirement, at matched packed bytes. Otherwise a gain may come from the score itself, not from cap-triggered selection.

Coverage
- Seen only in a search listing: KVmix (2506.08018).
- Opened only as an abstract: RDKV.
- Not read: the last 8–10k characters of the Downshift and DiffKV pages.
```

Sources:
- [Geodesia-KV](https://arxiv.org/html/2608.23599)
- [DiffKV](https://arxiv.org/html/2412.03131v3)
- [LeanKV](https://arxiv.org/html/2412.03131v2)
- [ARKV](https://arxiv.org/html/2603.08727)
- [PM-KVQ](https://arxiv.org/html/2505.18610v2)
- [Downshift](https://arxiv.org/html/2612.18060)
- [RDKV](https://arxiv.org/abs/2605.08317)
- [ReadKV](https://arxiv.org/pdf/2610.11245)
- [MixKVQ](https://arxiv.org/html/2512.19206v1)
- [KVmix](https://arxiv.org/pdf/2506.08018v3)
- [KVTuner](https://arxiv.org/pdf/2502.04420v5)
- [ReasonAlloc](https://arxiv.org/pdf/2606.11164)

