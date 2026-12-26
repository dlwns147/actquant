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
