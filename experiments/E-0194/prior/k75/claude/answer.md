```
VERDICT: GO — nobody has measured what a fixed plan loses against re-solving the joint state/KV prices at the model's own </think>. Size unknown, so the first measurement is accuracy at one cap: static joint plan vs. the same plan re-solved at </think>, per length class.

Closest works (full text opened unless marked):
- PM-KVQ, arXiv 2505.18610 (v2 2026-07), §3: KV starts at 16 bit and is lowered "once the memory resource is fully occupied", 16→8→4→2, with block widths from an integer program over Taylor sensitivity. Shares: lower KV only when memory is full, budgeted allocation. Differs: no recurrent state; one policy for thinking and answer (no phase step).
- arXiv 2611.38968 (2026-11): "Given a total memory budget B ... for the two caches"; it grids uniform width pairs and finds T*=768 on Qwen3.5-4B. GSM8K with error feedback: state 8 bit .600, 4 bit .345. Shares: one joint cap over state and KV. Differs: whole-memory widths, no per-head plan, fixed widths over time.
- ThinKV, arXiv 2510.01290 (2025-10, ICLR 2026), §3.2.2: "We assign R, E, and T thought tokens to 8-, 4-, and 2-bit precision". Shares: precision tied to reasoning structure. Differs: KV only; width fixed when a token is written; no answer-phase step.
- Crystal-KV, arXiv 2601.16986 (2026-01): keeps think-stage entries the answer will use; its allocation "is periodically triggered", not at </think>. Eviction only, KV only.
- GGA+PW, arXiv 2610.39931: per-head state widths by DP (seen only in a search listing this session).

Ids from the files:
2611.38968 part (joint cap; no per-head plan, no re-solve) | 2505.18610v2 part (KV lowered when memory is full; no state, no phase) | 2612.29580 different (cause: bf16 state lowers log p(</think>); no allocation) | 2611.12127 different (16-bit state from token 0) | 2611.37751 RTAQ part (pins MoE experts active just before </think>; weights, not memory) | 2603.08727 ARKV part (cap with BF16/FP8/evict per token; no state, no phase) | 2609.07966 MetaKV part (one configuration chosen at admission; no re-selection mid-generation) | 2612.18060 Downshift part (dynamic KV precision driven by load) | 2607.16184 PagedWeight different (weights vs KV) | 2603.10335, 2607.05316 different (predict length; no memory plan) | 2609.03633 different (exit-token attention) | 2609.02029, 2611.29497, 2510.10964 different (KV-only budgets) | 2610.15709, 2610.15139, 2609.25916 different (state codec, scalar knapsack proxies) | sglang#51531, 2604.12374, 2606.15007 different (16-bit state rounding).

Is the need real: yes. 2611.38968 shows 4- vs 8-bit state is worth .26 GSM8K accuracy, and sglang#51531 shows state precision moves cut-offs (285 vs 370 per 1,000). Today, practice fixes the state at FP16/FP32 or one width and compresses KV progressively (PM-KVQ). Nobody re-plans at </think>.

Strongest baseline to beat: PM-KVQ for KV plus GGA+PW's per-head state DP, solved once at the same cap. That is arm N+G combined, which question.md lacks as a single arm. Without it, a gain cannot be credited to the </think> re-solve.

Settings:
- PM-KVQ widths: paper 16>8>4>2, ours 4>3>2 (inherited from the user); its positional calibration is dropped, size of that effect not isolated in the paper.
- 2611.38968 error feedback: 4-bit state .045→.345 with it; leaving it out could flip arm S. Inherited.
- ThinKV: R4E4T2 per thought type; it ranks above PM-KVQ at k=1024 (AIME) but is not an arm.
- Sampling: 2611.38968 also uses temperature 1, one seed (inherited).
- Others (AWQ W4, KIVI g128 + Hadamard, 128-token exact window, natural-end metric): no published work found that sets them otherwise.

Seen only in a listing: GGA+PW 2610.39931, HyQuant, LeapQuant, DynTS. 2611.38968's PDF would not parse; I read its HTML version.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610) · [2611.38968](https://arxiv.org/html/2611.38968) · [ThinKV](https://arxiv.org/html/2510.01290v1) · [Crystal-KV](https://arxiv.org/html/2601.16986v1) · [GGA+PW](https://arxiv.org/pdf/2610.39931) · [DynTS](https://arxiv.org/pdf/2601.18383) · [HyQuant](https://arxiv.org/pdf/2608.27875) · [LeapQuant](https://arxiv.org/pdf/2609.38166)
