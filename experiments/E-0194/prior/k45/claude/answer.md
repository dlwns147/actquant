```
VERDICT: GO — nobody has measured what a time-varying, survival-weighted joint KV+state width schedule gains over the best static per-head joint allocation at a hard cap (size unknown). That comparison is the first measurement to make.

Steps: (1) per unit (GDN head, KV block) and lowering time, measure the output damage still to come; (2) weight it by P(text still running); (3) hold each head's forgetting equal across widths; (4) ILP over lowering times, with bytes ≤ cap at every token.

Closest works (full text opened unless marked):
- PM-KVQ, arXiv 2505.18610 (2025-05, v2 2026-07), https://arxiv.org/html/2505.18610v2. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (16→8→4→2). §3.2 Eq. 5–8: an integer program over per-block sensitivity s_{i,b}, solved with CVXPY. Shares the lowering over time, the IP and the memory budget. Differs at steps 1, 2, 4: the budget comes from max context length, the sensitivity is a static first-order gradient term, no future or length weighting, per transformer block not per head, and no recurrent state.
- Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968 (2026-11), html. Eq. 14: b_kv|KV|(T)+b_s|S| ≤ B, "measured on a grid rather than by solving" it. §6.3: "the state should be the last memory to lose bits at long context, and the KV cache the first" (a rule, not a schedule). Table 1: KV4+S8 reaches 40% of bf16 memory at ΔNLL ≈ 0. Shares the joint cap. Differs at steps 1, 2, 4: one uniform width per memory, no per-head choice, no timing.
- Low-Bit Recurrent States, arXiv 2609.30950 (2026-09), html. §3: per-head width weight c_i = Γ̂_i·R̃_i², a decay-based observability Gramian (this is future damage for the state). Widths are updated "at each write-back". Excess NLL is 3.3–27.9× lower than baselines at 4 bits. Shares step 1 (state side) and step 3. Differs at steps 2 and 4: no KV, no length probability.
- Geodesia-KV, arXiv 2608.23599 (2026-08), html. §3.2: "Once a block exits the recent window … its assigned precision becomes immutable." Shares one-way demotion. Differs at steps 1, 2, 4: score is past attention mass, no per-step cap, no state.
- QBitDelta, Research Square rs-12098009. Seen only in a search listing; the page body would not open. Per-head GDN bits from "error survival" up to later queries, fixed across requests, for state checkpoints.

Ids from the files:
2505.18610 (both entries) part (1,2,4) | 2611.38968 part (2,4) | 2609.30950 part (2,4) | 2608.23599 part (1,4) | 2603.08727 ARKV part (1: score from past attention, per layer, no optimizer) | 2612.18060 part (no damage score) | 2611.29497 part (1) | 2510.01290 part (1) | 2502.04420 different (static) | 2512.01953 different (static grid) | 2611.35589 different (weights) | 2208.11580 different (static DP) | 2610.15139 / NeurIPS-LCFM-173810 part (layer allocation "worth no more than dropping the state" at 32K) | 2612.29580 part (per-head fp32, no schedule) | 2610.29545 PACE different (when to round, not width) | 2612.07603 different | 2609.02029 different (KV length, not precision) | 2607.16892, 2603.10335, 2607.05316 part (step 2 only: length prediction, used for reservation or probes, not for widths) | 2609.07966 MetaKV part (one choice at admission) | 2610.25431, 2509.08315 different (eviction) | rStation/1 different | 2604.12374, 2606.15007 different.

Is the need real: yes. Long-CoT generation outgrows a fixed cap. PM-KVQ reports up to 8% higher reasoning accuracy at matched memory from progressive shrinking alone (note on file). Serving stacks today use one fixed KV dtype and a bf16/fp32 state. Research practice is either PM-KVQ-style shrinking (KV only) or a static joint grid. Two cautions:
- 2611.38968 finds the two memories "can be allocated almost independently". Their interaction, the reason for one joint search, may be small.
- 2610.15139 finds a learned state allocation worth little at 32K.

What a plan must beat: PM-KVQ's shrink-on-full plus block IP, extended to GDN heads. On the state side, use 2609.30950's decay-Gramian per-head widths. Add the best static point of the joint grid in 2611.38968 (KV4+S8). Score all at equal measured peak bytes on generated-answer accuracy.

Not opened in full: QBitDelta (listing only), and all on-file notes not named above.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [Joint KV+State](https://arxiv.org/html/2611.38968) · [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950) · [Geodesia-KV](https://arxiv.org/html/2608.23599) · [ARKV](https://arxiv.org/html/2603.08727v1) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [RDKV](https://arxiv.org/pdf/2605.08317) · [SuBitKV](https://arxiv.org/pdf/2612.15740) · [KV4-RL](https://arxiv.org/pdf/2610.14448) · [ARES](https://arxiv.org/html/2510.13668v1) · [HeadWiseKV](https://arxiv.org/pdf/2609.02029)
