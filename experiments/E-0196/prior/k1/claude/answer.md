```
VERDICT: GO — nobody has published how much "lower stored blocks from 4 bit only when memory is full" gains over the best static plan at the same peak bytes and with the same codec. PM-KVQ, the only test of this timing, bundles it with other parts and has no "w/o progressive" row. Size unknown, so this is the first measurement.

Closest works (full text opened unless marked)
- PM-KVQ, arXiv 2505.18610v2 (2025-05, rev. 2026-07). §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (16→8→4→2). Same step as ours: lower bits when memory fills. Where it differs:
  - Budgets are matched by batch size per GPU (§4.1.3), not measured peak.
  - It uses its own group-wise asymmetric quantizer against KIVI, so the codec is not shared.
  - It adds block allocation and positional calibration on top.
  - Table 4 (§4.4.1) only compares shift methods. App. C.3 Table 7 sets static KIVI 4-4 at 39.38/63.33 (truncated when memory ran out) against PM-KVQ 2/4 at 40.21/66.67, at batch sizes 40 and 32.
  - No arm isolates progressive vs static with the same codec. Tasks are AIME/CMIMC, not MATH or ZebraLogic.
- MultiAlloc, arXiv 2610.18642 (2026-10). Table 1, Llama-3-8B at 423 MB: static MultiAlloc 46.35 vs PM-KVQ 44.95 (GSM8K 80.36 vs 79.98). App. D.3: "no dynamic precision reallocation is performed online." This is a static plan beating a progressive one, but codec, allocator and timing all change at once. Peak vs final bytes is not stated, and there are no repeated runs.
- Downshift, arXiv 2612.18060 (2026-12). Same operation: nested INT8 codes drop to INT4/2-bit in place under pressure. Different step: the endpoint is SLO misses and agreement with INT8, with no task accuracy. Abstract and summary only; the full tables were not read.
- Geodesia-KV, arXiv 2608.23599 (2026-08). One-way demotion of 64-token pages, reported as perplexity only (on-file note: 15.490 vs KIVI-4 at 15.475, interval includes equality). Abstract only.

Ids from the files
- arXiv:2505.18610 / 2505.18610v2 (PM-KVQ): part. Same trigger; differs at isolation (no same-codec, equal-peak static arm).
- arXiv:2612.18060 Downshift: part. Same operation; differs at endpoint (latency, not accuracy).
- arXiv:2608.23599 Geodesia-KV: part. Demotion; differs at endpoint (perplexity only, no reasoning).
- arXiv:2603.08727 ARKV: part. Demotes BF16→FP8 or evicts under a cap; LongBench only (on-file note, not opened).
- arXiv:2609.33536 ElasticKV: part. Fidelity follows memory pressure; TTFT only (listing).
- arXiv:2610.18642 MultiAlloc: different. Static comparator.
- arXiv:2611.10096 CoMixKV: different. Static allocation across agents.
- arXiv:2609.07966 MetaKV: different. Chooses a config once at admission.
- arXiv:2606.03458 KVarN: different. It is our codec.
- arXiv:2610.11245 Read What Matters: different. Read-side bit choice.
- rStation:kv_cache_pareto_frontier/1: different. Pages upgraded once from a question.
- arXiv:2609.38166 LeapQuant: different. Recurrent-state requantization.
- arXiv:2607.16184 PagedWeight: different. Weight precision changed at runtime.

Is the need real
Yes. Long-CoT deployments run under a fixed KV cap. Today they either choose a static 2/4-bit plan (KIVI, KVTuner, MultiAlloc, PN-Mix) or use PM-KVQ, which defines its budgets by batch size. The two published comparisons point opposite ways: PM-KVQ beats KVTuner 40.21 vs 34.17 (App. C.4), while MultiAlloc beats PM-KVQ. Neither holds codec and peak fixed, so it is still open which one to deploy.

Strongest comparators
- The best static mixed 2/4 plan that fits at the last token, searched with the same KVarN codec. A MultiAlloc-style profiled allocation is the strongest version.
- PM-KVQ's shrink schedule, with Equivalent Right Shift, running on the same codec.
Both should be held at the same measured peak and sampled with multiple seeds. MultiAlloc's 1.4-point lead has no variance reported.
```

Sources:
- [PM-KVQ arXiv:2505.18610v2](https://arxiv.org/html/2505.18610v2)
- [MultiAlloc arXiv:2610.18642](https://arxiv.org/html/2610.18642)
- [Downshift arXiv:2612.18060](https://arxiv.org/abs/2612.18060)
- [Geodesia-KV arXiv:2608.23599](https://arxiv.org/abs/2608.23599)
- [CoMixKV arXiv:2611.10096](https://arxiv.org/html/2611.10096)
