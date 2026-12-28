```
VERDICT: GO — no published system ranks a state cut against a KV cut by later damage per freed byte across the texts sharing one pool. The nearest, Downshift (KV only), picks the requests that "free the most blocks" and leaves the state alone. The loss from leaving out the state lever is size unknown; measuring it is the first experiment.

Closest works (full text opened unless marked):
- Downshift, arXiv 2612.18060 (2026-12, HTML). §3.4: under memory pressure it demotes running requests, choosing "the requests that free the most blocks until the shortfall is covered". It skips any request resumed in the last 64 steps. Layer order comes from an offline KL damage profile (§5.2). Shares: demoting running texts in a shared pool, with long texts giving KV. Differs at the decision step: it ranks by bytes freed, not by damage per byte; it has no recurrent state, no hybrid model and no per-head choice. On Qwen3-8B, Table 6 shows INT4 at 52.5 vs BF16 at 55.4, with intervals that include zero.
- ElasticKV, arXiv 2609.33536 (2026-09, HTML). App. B.1: "uses recent use and request status to prioritize non-urgent pairs … rather than solve a global KV-selection problem". Shares: demoting under pressure instead of preempting. Differs at the selection step: no damage criterion, attention-only models. Loss at a 20% cap: −0.17 LongBench points.
- Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968 (2026-11, HTML). §1: "below a crossover length T⋆ (768 tokens for Qwen3.5-4B) the recurrent state is the larger memory". §6.3: "the state should be the last memory to lose bits at long context, and the KV cache the first". Shares the length rule. Differs: one sequence, uniform widths; it states it does not model a shared pool or mixed lengths.
- ARKV, arXiv 2603.08727 (HTML). Token and layer tiers under a byte budget B; it does not say whether B is per request; KV only.
- Run Exact, Rest Compressed, arXiv 2612.07603 (file note only). A BF16 running state costs −11.1 ±1.2 points on MATH-500, so a state cut is an expensive lever.

Ids from the files:
2612.18060 part (selection: bytes freed, KV only) | 2609.33536 part (selection) | 2611.38968 part (single sequence) | 2603.08727 different (per-request budget) | 2609.07966 MetaKV different (one choice at admission) | 2612.07603 different (state slot policy) | 2609.02029 different (static per-head windows) | 2612.14202 Allotrope different (KV format only) | kv_cache_pareto_frontier/9 different (cost model) | 2611.07552 SPARE different (per-head state rank, one request) | 2608.27513 DAMP, 2609.38169 STEPQuant, 2609.38166 LeapQuant different (state codec) | OpenReview:Ha1JYBbjAn different (per-head KV, static) | 2607.16892 different (reservation, not precision) | 2505.18610 PM-KVQ, 2609.24298 KV-COBRA different (single request)

Is the need real: yes. Hybrid serving engines (vLLM, SGLang) keep the state at BF16/FP32 whatever the KV precision (2611.38968 §2). Today, under pressure they preempt the request (vLLM), or, in research systems, demote KV (Downshift, ElasticKV). For a text shorter than T* (768 tokens on Qwen3.5-4B) the state is most of its memory, and no one can cut it today.

Baseline a plan must beat: Downshift's policy (requests that free the most blocks, layers by profiled KL), ported to the hybrid with the state left at full precision, plus plain preemption. Report accuracy at the same pool size and the same mix of text lengths.

Risk that may decide it: a state cut is 30× or more as costly as a KV cut (4-bit state ≈1 nat vs ≤0.03 nat for 4-bit KV, 2611.38968). The joint rule may therefore cut the state only on very short texts.

Settings: none listed.

Not fully read: 2612.07603, 2608.27513, 2609.38169 and 2609.38166 (file notes only); the last ~8–12K characters of the Downshift and ElasticKV HTML. The PDF fetches of 2609.33536 and 2611.38968 would not decode; I used their HTML versions.
```

Sources: [Downshift](https://arxiv.org/html/2612.18060) · [ElasticKV](https://arxiv.org/html/2609.33536) · [Joint KV/State](https://arxiv.org/html/2611.38968) · [ARKV](https://arxiv.org/html/2603.08727) · [DASC](https://arxiv.org/abs/2608.30386v1) · [MorphServe](https://arxiv.org/abs/2506.02006v2) · [FineServe](https://arxiv.org/html/2509.06261v2)
