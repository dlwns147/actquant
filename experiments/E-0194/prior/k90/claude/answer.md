```
VERDICT: STOP
The core loop is already published. AMQ refits a JSD-trained surrogate on the plans its own search picks, then searches again. PM-KVQ lowers bits once the memory budget fills. 2611.38968 sets state and KV widths jointly on a hybrid. Combining the three is a new domain for the loop, not a new method. The only evidence on what the refit adds is small: AMQ Tab. 10 shows 9.10→9.03 C4 PPL from 100 to 200 iterations, with "negligible" gains after that. It is also not theory-grounded, which the goal asks for.

Closest works (full text opened):
- AMQ, arXiv 2509.12019 (2025-09), §3.5: candidates are "evaluated to obtain their true quality scores, which are used to update the archive… The quality predictor is retrained on this updated archive, and the search process is repeated." Shares steps 1–4 (measure JSD against the original, refit, search, repeat). Differs at the plan space: static weight bits, no KV/state, no time axis. Nobody tested a refit against a frozen predictor.
- PM-KVQ, arXiv 2505.18610 (2025-05, v2 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2." Shares the "lower precision as the cache fills" step. Differs in that its targets come from first-order sensitivity and an integer program, with no refit from measurements and no state.
- 2611.38968 (2026-11), §4.5: "measuring ℒ on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier." Shares joint state+KV widths on Qwen3.5-4B. Differs in that widths are fixed for the whole generation and there is no predictor.
- MOSAIC, 2610.25431 (2026-10), §3.1: "After each evaluation… an MLP classifier… is trained." The same refit loop, but over token budgets on task score, not precision.
- I2LP, NeurIPS 2026 poster 151893 (listing/abstract only): "surrogates can suffer from surrogate-task mismatch, especially when many layers [change]." Already names the failure that refitting is meant to fix.

Ids:
2509.12019 same (steps 1–4) | 2505.18610(v2) part (schedule) | 2611.38968 part (joint widths) | 2610.25431 part (refit loop, eviction) | 2609.07966 part (whole-config predictor, one pick) | 2502.04420 part (KV pair search) | 2509.08315, 2410.14649 part (evolutionary search) | 2603.08727, 2612.18060, 2611.29497 part (runtime demotion under a cap, no learned predictor) | 2611.28318, 2612.21564, 2610.18642, OpenReview:34VlQmtqkM part (the proxy/predictor fails on accuracy) | 2605.18475, 2611.23388, 2602.22268 part (learned or closed-loop precision choice, weights) | 2610.15139, 2610.15709, 2607.16892, 2610.00694, remaining ids different (no plan search).

Is the need real: yes, but it is met as a search engineering step. People who allocate runtime memory today run AMQ-style search (archive, surrogate, NSGA-II) or PM-KVQ's shrink order. What decides the outcome is the proxy, not the refit: LoopDelta found equal-storage KL gains "did not consistently improve reasoning accuracy". 2611.28318 found NLL gains turned into an ARC-C loss. Refitting on token divergence inherits that problem.

Strongest comparison: AMQ's loop applied to the same time-indexed plans, plus PM-KVQ's progressive shrink and the 2611.38968 grid (i.e. your arms N and S), at the same ledger cap.

Settings: no `Settings:` first line, so not judged one by one. Inherited lines (sampling, clip/λ) stay OPEN as marked.
Seen only in a listing or abstract: I2LP, the AutoQuant KV pages. The last 21K characters of MOSAIC were not read.
```

One open item that is not about novelty: nobody has measured how much a time-varying joint state/KV schedule beats a fixed joint plan at the same cap. That is a measurement on the arms you already have, not a reason to build the refit loop.

Sources:
- [AMQ, arXiv 2509.12019](https://arxiv.org/html/2509.12019)
- [PM-KVQ, arXiv 2505.18610](https://arxiv.org/html/2505.18610)
- [Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968](https://arxiv.org/html/2611.38968)
- [MOSAIC, arXiv 2610.25431](https://arxiv.org/html/2610.25431)
- [I2LP, NeurIPS 2026 poster 151893](https://neurips.cc/virtual/2026/poster/151893)
- [AutoQuant KV, NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/announcements/autoquant-kv.html)
- [KVTuner, arXiv 2502.04420](https://ar5iv.labs.arxiv.org/html/2502.04420)
