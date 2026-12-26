```
VERDICT: GO — Nobody has measured whether choosing a separate switch time for each recurrent-state head group and KV block, weighted by the chance generation is still running, beats lowering the bits when memory fills (PM-KVQ style) on a hybrid at matched peak memory. Size unknown; that comparison is the first measurement.

Closest works (full text opened)
- PM-KVQ, arXiv 2505.18610 (2025-05, ICLR'26), https://arxiv.org/html/2505.18610v1. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2 bits." §3.2 Eq.5: sensitivity = L1 of gradient ⊙ quantization error, then an integer program under a total budget (CVXPY). Shares: lowering bits over time, gradient-times-codec-error score, memory cap. Differs: the switch time is forced by the fill, not chosen. Units are transformer blocks, not heads. No recurrent state, no stopping probability, no error growth after the switch. AIME24 7B 2-bit: 40.2 vs KIVI 32.1.
- Geodesia-KV, arXiv 2608.23599 (2026-08), HTML. §3.2: "Once a block exits the recent window… its assigned precision becomes immutable". Eq.3: minimize Σ m_b·e_b(L_b) s.t. Σβ_b ≤ B, decoupled by a Lagrange multiplier per KV head. Differs: weight = attention mass, not gradient. Switch time = fixed window. The budget is an aggregate only, not checked at every token. No remaining-length term. Gain over KIVI-4 is 0.04% PPL.
- RDKV, arXiv 2605.08317 (2026-05), HTML first 100k chars. §3.1: "Lagrangian relaxation decouples this into independent per-coordinate table lookups". Allocation is "applied once after the prefilling stage"; streaming re-budgeting is listed as future work. Differs: static, attention-weighted, KV only.
- Joint KV/state quantization, arXiv 2611.38968 (2026-11). §2: "uniform group quantization within each memory". The joint problem (Eq.14) is solved by a grid search. Differs: one static width per memory, no heads, no time. KV4+S8 reaches 40% of bf16 memory at ΔNLL +0.003.

Ids from the files
2505.18610 part (who picks the switch time; units) · 2608.23599(web) part (attention-mass score; fixed window) · 2605.08317(web) part (static) · 2611.38968 part (uniform, static) · 2611.35589 part (static weights) · 2610.25431 part (static eviction) · 2509.08315 part (static) · 2612.28739 part (static head rank by retained energy) · 2611.07552 part (static ranks) · 2612.29580 part (protects slow heads by decay; static, 16-bit) · 2609.32663 part (distance schedule, eviction) · 2612.18060 part (lowers bits on memory pressure; abstract only) · 2603.08727 part (demotes by importance) · 2609.24298 part (static) · 2609.02029 part (static per-head windows) · 2611.37751 part (Fisher knapsack, weights) · 2612.12939 part (memory-length Fisher, pruning) · NeurIPS2026-LCFM-173810 part (learned allocation collapses) · 2610.19605 part · 2609.07966 part (one choice at admission) · rStation/1 part · 2610.15709 different · 2610.15139 different · 2607.16184 different.

Is the need real
Yes. Hybrid serving at a memory cap keeps state at bf16/fp32 with uniform FP8 KV, or static widths (2611.38968). Dense long-CoT has PM-KVQ. 2612.29580 (on-file note only) shows heads differ: keeping the slowest 10% of heads in fp32 removed 88% of excess budget hits. So a per-head retention law matters, but it has only been tested at 16 bits and statically.

Strongest comparator
PM-KVQ's fill-triggered 16→8→4→2 schedule with gradient⊙error integer-program allocation, extended per head and to the state. Also a static per-head allocation that protects slow-decay heads, at matched measured peak memory.

Seen only in listings / not opened
- Not opened: the PDF links for Geodesia and RDKV (I used their HTML pages); Downshift beyond its abstract; the NeurIPS'26 "token–head KV lifetime prediction" entry (listing only, evaluation described as planned).
- Not opened, on-file notes only: 2612.29580, 2612.28739, 2611.07552.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v1) · [Geodesia-KV](https://arxiv.org/html/2608.23599v1) · [RDKV](https://arxiv.org/html/2605.08317v1) · [Joint KV/state](https://arxiv.org/html/2611.38968) · [Downshift](https://arxiv.org/abs/2612.18060) · [Lifetime prediction listing](https://neurips.cc/virtual/2026/179466)
