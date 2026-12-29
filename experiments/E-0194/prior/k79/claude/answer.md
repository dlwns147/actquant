```
VERDICT: GO
Remaining open point: no published method sets per-head state and KV widths by a signed, label-free price, i.e. the change in next-token probabilities weighted by a probe's estimate of P(ends within the tokens memory still allows). How much the best rule today (GGA+PW cost + DP, or RTAQ-style termination protection + Fisher knapsack) loses at a fixed 2–8 bit cap is unmeasured. The first job is to measure that gap.

Closest works (full text opened unless marked):
- arXiv:2611.37751 RTAQ (2026-11), §3.2: "an expert is termination-aware if it is activated on at least a fraction τ of the closing positions"; the rest go to a "multiple-choice knapsack" with Fisher sensitivity. Shared: allocation aimed at ending the trace. Differs at the observe and decide steps: weights only (MoE), offline, protection by routing counts, no probe, no KV or state.
- arXiv:2612.29580 (2026-12), App. A: "retains 10% of heads in fp32, chosen by the share of fp32 decode updates bf16 would discard". Table 1 (9B): 88% [77,99] of excess budget hits removed; a random 10% removes −2%. Table 6 (4B): still −3.7 acc / +4.0 hits vs fp32. Shared: per-head state choice aimed at budget hits. Differs: 16-bit only; log p(</think>) is a diagnostic (App. D), not a criterion; no KV, no byte budget.
- arXiv:2611.38968 (2026-11), §2: "We therefore use uniform group quantization within each memory"; §7.2 "We leave a mixed-precision scheme to future work". Shared: joint KV and state on Qwen3.5-4B. Differs: one width per memory, picked from the frontier by hand.
- arXiv:2607.05316 (2026-07), §2.2: a linear probe regresses r_t=T−t. It is not P(end ≤ K), and no application is built. Shared: the probe step. Differs: no use for memory; non-thinking 7–8B models.

Ids from the files:
2612.29580 part (head choice for stopping; criterion and widths differ)
2611.37751 part (termination-aimed knapsack; weights only, offline)
2611.38968 part (joint KV+state; uniform)
2607.05316 part (probe only)
2603.10335 part (length probe; no quantization)
2611.12127 part (bf16 state lengthens traces; no allocation)
2605.02404 part (agreement metric; not used for allocation)
2609.24322 part (label-free gap allocation; retrieval)
2611.07552 / 2612.28739 part (per-head state rank by energy; no termination weight)
2609.07966 part (admission-time choice by predicted correctness; whole-prompt, uses labels)
2505.18610 different (whole-layer KV widths)
2606.15007, 2604.12374 different (SR at 16 bit)
2612.12635, 2610.19934, 2612.12491 different (force or steer stopping; no allocation)
2610.15709, 2611.01864, 2610.15139 different (codec mechanisms)
2610.14754, 2606.26472 different (eviction)
QBitDelta (rs-12098009) and 2610.05685: seen only in a listing; QBitDelta's page would not open.

Is the need real: yes. 2612.29580 shows that which 10% of heads is chosen decides 88% vs −2% of the budget-hit damage. 2611.38968 shows S6 RTN at 99.5% cap hits. People who meet it today use one width per memory, or 16-bit SR / fp32 on the slowest heads.

Strongest baselines to compare against: arm G (GGA+PW cost + DP). Add the 2612.29580 rule (slowest heads by discarded-update share, label-free) as a cheap ranking, and the RTAQ protect-then-Fisher-knapsack scheme ported to heads.

Settings:
- Head selection: 2612.29580 shows it matters (random vs discarded-share, 88 pts). Ours is new.
- State codec: 2611.38968 error feedback lifts S6 from .105 to .560. Left out of arm S because it costs bytes (inherited from our record).
- Generation cap: 2611.38968 uses 4,096, with 48.5% of bf16 traces hitting it; 2612.29580 uses 32K. Cap-hit rates depend on the cap, so our class lengths decide the result.
- Item selection (only items the original ends): no published work selects this way. It favours a termination-weighted price; a fresh locked set is still owed.
- Exact window: PM-KVQ also keeps the first token exact (inherited, from the record).
- Sampling at temperature 1: matches 2611.38968.
- Metric (natural end only), KV code and weights: no published work sets them otherwise.
```

Sources:
- [RTAQ](https://arxiv.org/html/2611.37751)
- [2612.29580](https://arxiv.org/html/2612.29580v1)
- [2611.38968](https://arxiv.org/html/2611.38968)
- [2607.05316](https://arxiv.org/html/2607.05316)
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
- [ReasonAlloc](https://arxiv.org/pdf/2606.11164)
- [Spend Bytes on Breadth](https://arxiv.org/html/2610.05685)
- [DualGate](https://arxiv.org/pdf/2612.41054)
- [RateQuant](https://arxiv.org/html/2605.06675v2)
