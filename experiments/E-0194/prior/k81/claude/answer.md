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
