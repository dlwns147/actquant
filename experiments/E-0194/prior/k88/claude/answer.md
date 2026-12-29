```
VERDICT: GO — nobody chooses online, per byte, between a lower state width and dropped GDN key rows once a hybrid's KV cap is reached; size unknown, so the first measurement is this queue against the offline joint DP (arm G) at equal cap on generated answers.

Steps: (1) follow the precision-cut schedule; (2) detect that the next attention block will not fit; (3) score two state cuts, width-down and key-row drop, by predicted damage to later tokens per byte freed; (4) take the cheapest from one queue; repeat.

Closest works (full text opened):
- arXiv:2611.38968 (2026-11), §8: "bits should be removed from the KV cache first and the state should keep its bits"; "reduce the state bits under error feedback rather than taking the KV cache to 2 bits". It shares the KV/state budget. It differs at steps 1-4: a uniform-width grid, no rows, nothing online ("We leave a mixed-precision scheme to future work").
- arXiv:2607.12550 JoLT (2026-07), §3: greedy "marginal error reduction per byte" between rank and bits under one shadow price λ. That is step 3-4 in kind. It differs at steps 1-2: offline over the prefill cache only, a dense transformer KV, and a Frobenius surrogate the authors say overcharges key rank.
- arXiv:2608.30386 DASC (2026-08), §4.1: "the mask is constructed once offline"; App. C.1: KV "allocation is unchanged across arms". It drops state units (GDN heads, KDA key channels) by decay horizon, with INT8 on top. It differs at steps 2-4: offline, decay rather than damage, no shared cap.
- arXiv:2612.02307 (2026-12), §3-4: a shared value basis plus an online rank-r residual, stored as INT8. Qwen3.5-4B Plane INT8 reaches 7.21x at −0.04 RULER. It shares rank plus quantization on the live state. It differs: fixed ranks, "Attention layers keep their ordinary caches", no width choice.
- arXiv:2603.08727 ARKV (2026-03), §IV-F: at the cap, keep, demote to FP8 or "Evict remaining tokens". That is steps 2+4 for KV tokens only, with per-layer quotas, not one queue per byte.

Ids from the files:
2611.38968 part (3,4) | 2610.15139 / NeurIPS-173810 different (no rows, no cap) | 2610.15709 different (rounding rule) | 2612.28739 FastRebase part (rank only, step 3) | 2611.07552 SPARE part (rank allocation only, offline) | 2612.12939 part (row pruning, offline) | 2602.02195 part (head drop) | 2610.36617 part (Mamba-2 rank) | 2609.33051 different | 2609.30950 part (width weights, no rows) | 2505.18610 PM-KVQ part (step 1 only) | 2612.18060 Downshift part (KV-only reclaim, step 2) | 2603.08727 ARKV part (2,4 for KV) | 2610.25431 MOSAIC different | 2510.10964 different (dense) | 2609.02029 different | 2610.14754 different | 2608.23599 part (KV demotion only)

Need: it is real. Row drop costs little at 50% (2602.04852 Tab. 2: GDN-1.3B PPL 16.8→17.3, but retrieval 40.3→33.0). State width is fragile (2611.38968: 8-bit state without error feedback 0.600→0.345 on GSM8K). So the right cut changes with the item, and today practitioners choose one of the two offline.

Strongest comparator: an offline per-head joint DP over width × rows at the same cap (GGA+PW extended with a DRRQR / Corrected-Fisher row menu), plus arm S (2611.38968).

Settings:
- State codec: 2612.02307 and DASC store INT8 coefficients or states. Rows dropped under the FP8 PW codec are untested anywhere.
- Row criterion: DASC uses decay horizon; 2612.12939 shows a 2K Fisher window underrates long-memory heads on retrieval, size not seen in full text. This matters if calibration is short.
- Error feedback (2611.38968): .345→.600 GSM8K; inherited as excluded.
- Exact window: PM-KVQ keeps the first token exact; inherited.
- Others (W4 AWQ, KIVI g128, sampling, metric): no published work found that sets them otherwise.

Not opened in full: SinkState 2611.14246 (PDF unreadable); 2612.12939 seen in a listing only.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968) · [JoLT 2607.12550](https://arxiv.org/html/2607.12550v4) · [DASC 2608.30386](https://arxiv.org/html/2608.30386v1) · [2612.02307](https://arxiv.org/html/2612.02307) · [ARKV 2603.08727](https://arxiv.org/html/2603.08727) · [2602.04852](https://arxiv.org/html/2602.04852v1) · [2612.12939](https://arxiv.org/pdf/2612.12939) · [SinkState 2611.14246](https://arxiv.org/pdf/2611.14246)
