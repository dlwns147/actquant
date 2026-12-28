```
VERDICT: GO — When the pool fills, no published method ranks precision cuts by estimated damage per byte across running requests, and none covers recurrent state. Downshift (2612.18060) picks requests by how many blocks they free and uses one offline layer order. The size of what that loses is unknown, so the first measurement is our rule against Downshift's rule at the same cap on a GDN hybrid. Its own data suggests the margin may be small: under load its accuracy is −1.4 to +0.3 pts vs static FP8 (Table 7, short-answer items).

Closest works
- Downshift, https://arxiv.org/abs/2612.18060 (2026-12). Shares the method: demote running requests instead of preempting them. Differs at the choose-a-cut step. §3.4: "first looks for a single eligible request that can cover the shortfall alone", else the requests "that free the most blocks". Widths step INT4 → K4V2. Layer order is "calibrated offline based on the accuracy cost". All five models are transformers; quality is measured as KL against BF16 plus MLPerf exact-match.
- ElasticKV, https://arxiv.org/html/2609.33536 (2026-09). Shares shortage-driven demotion of blocks. Differs at the damage estimate. App. B.1: "The objective is to recover the required capacity rather than solve a global KV-selection problem." It ranks by recency and request status, protects sink and recent tokens, and has no recurrent state.
- CoMixKV, https://arxiv.org/html/2611.10096 (2026-11). Shares an online sensitivity estimate under one byte budget across agents. Differs: "previously quantized blocks remain unchanged", the allocation is a layer-pair surrogate rather than damage per byte, and it covers attention KV only.
- 2611.38968 (2026-11, HTML; the PDF would not parse). Shares joint KV and state quantization on Qwen3.5. Differs: a static grid with the rule "the state should be the last memory to lose bits at long context"; single sequence, no concurrency.
- 2605.18856 (2026-06, only partly read). Lagrangian marginal values for token/head precision under a budget, on transformers. I could not confirm whether it works across requests or online.

Ids
- 2612.18060: part (choose-a-cut step).
- 2609.33536: part (damage estimate).
- 2603.08727 ARKV: part (demotes within one request, transformer; abstract only).
- 2608.23599: part (one-way page demotion, single sequence).
- 2611.38968: part (static split).
- 2505.18610 PM-KVQ: part (fixed progressive schedule).
- 2610.39931 GGA+PW: different (state codec; not opened).
- 2607.16892: different (reserves memory from length estimates, no precision).
- 2607.05316: part (remaining length could feed the damage horizon).
- 2510.01290 ThinKV: different (single request).
- 2612.07603: different (resting vs running state).
- 2607.16184 PagedWeight: part (trades weight bits against KV).
- 2610.15629: different (latency model only).

Need: real. vLLM preempts and recomputes. SGLang resizes its Mamba/KV pool ratio. Downshift and ElasticKV were built because preemption breaks SLOs under bursts.

Baseline a plan must beat: Downshift's rule ported to the hybrid, with state cut last per 2611.38968, plus vLLM preempt/recompute as the floor.

Settings
- Exact window: ElasticKV protects sink and recent pairs; PM-KVQ keeps the first token exact. Ours has no sink token.
- Hysteresis: Downshift exempts requests resumed in the last 64 steps. Ours has none.
- Fallback: Downshift preempts when demotion can't cover the shortfall. Ours does not say.
- Cap: Downshift and ElasticKV reclaim real vLLM blocks (about 4 ms per 1.2 GB). Ours is a ledger, so measured peak is still owed.
- Metric: Downshift uses KL plus short exact-match; ElasticKV uses LongBench. Ours, accuracy at a natural end, is stricter and not comparable.
- Sampling (inherited, OPEN): no rival sets it otherwise.
- Clip/lambda (inherited, OPEN): no published value found.
- Others (W4 AWQ, Hadamard KIVI, FP8 PW queue, the arms' own widths, item selection): no published work sets them otherwise.

Seen only in listings: CoMixKV's uniform vs fixed-sensitivity numbers (App. H.2, not reached); the ARKV and 2605.18856 bodies. Would not open: the ElasticKV and 2611.38968 PDFs (their HTML versions were read).
```

Sources: [Downshift](https://arxiv.org/abs/2612.18060), [ElasticKV](https://arxiv.org/html/2609.33536), [CoMixKV](https://arxiv.org/html/2611.10096), [2611.38968](https://arxiv.org/html/2611.38968), [2605.18856](https://arxiv.org/html/2605.18856), [ARKV](https://arxiv.org/abs/2603.08727), [Downshift summary](https://welcome.ai/content/downshift-adaptive-memory-management-for-reliable-llm-serving.md), [SGLang hybrid pools](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/), [MorphServe](https://systems.seas.harvard.edu/blog/make-model-precision-elastic/), [RateQuant](https://arxiv.org/html/2605.06675v1)
