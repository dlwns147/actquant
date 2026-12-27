```
VERDICT: GO — size unknown. Nobody has measured how much a per-head state+KV queue whose exchange shifts with length gains over the best published uniform split (KV4+S6 with error feedback at 32 % of bf16: +0.044 nats, GSM8K 0.555 vs 0.600, arXiv:2611.38968 §6.3). That comparison at an equal packed peak is the first measurement.

Steps: (1) per-head damage of each next width step, measured on the lower hull; (2) bytes freed, fixed for a state head, proportional to tokens held for a KV head; (3) when memory is full, take the step with the least damage per byte; (4) state widths come out of the search.

Closest works (full text opened unless marked):
- arXiv:2611.38968 (2026-11). Same two memories, one shared budget, crossover 768 tok. Differs at steps 1 and 3: "use uniform group quantization within each memory"; split read off a measured grid; "the two errors add almost exactly, so the budget can be split per memory rather than searched jointly"; §7.2 "We leave a mixed-precision scheme to future work." Fixed per run, not online.
- PM-KVQ arXiv:2505.18610v2 (2026-07). Step 3 for KV only: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" 16>8>4>2. Final width per block comes from an offline integer program on gradient×error (Eqs. 6–8). No recurrent state, no per-head.
- Gossamer arXiv:2611.29497 (2026-11). Over the cap, Eq. 8 takes argmax over evict/merge/quantize utilities. Utilities are not per byte; KV only.
- ARKV arXiv:2603.08727 (2026-03). BF16/FP8/evict under a token cap, per layer and token. Not per byte; no state.
- Seen as abstract only: DAMP 2608.27513, 2609.30950 and DASC 2608.30386 (state-only, no KV in the budget). RateQuant 2605.06675 and 2605.22416 (KV/SSM pool migration) seen in a listing only.

Ids from the files:
2611.38968 part (steps 1,3) | 2505.18610v2 part (step 3, KV only) | 2611.29497 part (no bytes, no state) | 2603.08727 part (same)
Ha1JYBbjAn part (per-head KV precision, no state) | 2609.24298 KV-COBRA part (DP over KV bits, KV only) | 2608.23599 part (one-way page demotion, KV only)
2609.02029 different (token windows, state kept native) | 2610.25431, 2509.08315 different (eviction budgets, fixed precision)
2612.28739, 2611.07552, 2610.15709, 2610.15139 different (state only)
2609.25916 CASA, 2509.12019 AMQ, 2611.28318 different (MCKP/search over weights)
2612.21564, 2609.07966, 2610.19605, rStation/1 different

Need: real. Serving engines split a hybrid's memory into a fixed KV pool and a state pool (SGLang `--mamba-full-memory-ratio`; TensorRT-LLM falls back to half the max length). The byte ratio between the two moves with length, and no engine trades precision between them. The open note on 2611.38968 asks for exactly this: per-head allocation at a matched packed peak.

Caveats: the queue itself is the classic greedy convex-hull (MCKP) bit allocation, so the novelty is in what it is applied to, not the solver. Additivity (2611.38968) predicts little gain at the level of whole memories. Any gain must come from differences between heads. If per-head damage is roughly uniform, the result collapses to "KV first, state last."

Compare against: uniform KV4+S6 with error feedback (2611.38968) at the same packed peak. Also against PM-KVQ-style offline integer allocation of per-block KV widths with the state held at its best uniform width.
```

Sources:
- [arXiv:2611.38968 (html)](https://arxiv.org/html/2611.38968v1)
- [PM-KVQ](https://arxiv.org/html/2505.18610)
- [Gossamer](https://arxiv.org/html/2611.29497)
- [ARKV](https://arxiv.org/html/2603.08727)
- [DAMP](https://arxiv.org/abs/2608.27513)
- [2609.30950](https://arxiv.org/abs/2609.30950)
- [DASC](https://arxiv.org/abs/2608.30386)
- [RateQuant](https://arxiv.org/pdf/2605.06675)
- [2605.22416](https://arxiv.org/html/2605.22416v1)
- [SGLang unified memory](https://docs.sglang.io/docs/advanced_features/unified_memory)
- [TensorRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)
