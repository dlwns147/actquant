```
VERDICT: GO — the open decision is whether a score built from the model's own replayed texts, and in particular one that counts probability moved onto tokens the top_k-20 / top_p-.95 sampler would never emit, ranks recurrent-state and KV cuts by natural-end accuracy at equal bytes better than GGA+PW or PM-KVQ's gradient sensitivity. Size unknown: nobody has measured it for state plus KV, so that is the first measurement.

Closest works
- LoopKV, arXiv:2611.04137 (2026-11), §3.1: each cell is profiled alone, "keep every other cell exact, and measure the KL on 16 of the model's own long generations"; d=KL(p_exact‖p_cut); an exact multiple-choice knapsack DP; App. D: "summing the profiled damages of a plan's cells predicts the plan's measured KL with a correlation of 0.98". It shares the replay of own text, full-distribution damage and additive ranking under bytes. It differs in having KV only (looped transformer, no recurrent state), a fixed plan instead of cuts applied as memory fills, and only forward KL.
- PM-KVQ, arXiv:2505.18610v2 (2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". Sensitivity is a first-order Taylor term on RedPajama (512 x 2048). It shares cutting only when memory fills. It differs in the score (gradient on corpus text, not replay) and has no state.
- Joint KV/State, arXiv:2611.38968 (2026-11), §4.5: "measuring ℒ on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier". Uniform widths; teacher-forced WikiText NLL. It shares the joint state/KV budget and differs at every scoring step.
- KL Lens, arXiv:2604.13440 (2026-04), Table 2: ranking agreement with ΔPPL is τ 0.79 for student→teacher KL ("penalizes probability mass that the student assigns to tokens the teacher considers unlikely") against −0.13 for teacher→student. It shares the comparison of the two emphases. It differs in covering weights only and judging by PPL, not accuracy.
- Displacement Is Not Direction, arXiv:2606.19558 (2026-06), §5: near-baseline "KLD ρ = +0.00 … collapse persists across 14 measurement variants", including the floored top-k (support) KL on on-policy continuations. This is a warning that KL-type scores may not rank close options.

Ids from the files
2611.04137 part (state, trigger) | 2505.18610 part (score) | 2611.38968 part (uniform, NLL) | 2610.39931 part (adjoint, not replay) | 2604.13440 part (weights) | 2606.19558/byteshape part (no allocation) | 2605.02404 part (EAR, weights) | 2610.18642 different (gradient L1) | 2502.04420 different | 2609.30950 different (Gramian) | 2609.38169 different | 2608.27513 different | 2612.18060 part (dynamic, KV only) | 2603.08727 part (cap-triggered, KV) | Ha1JYBbjAn different | 2611.28318 different | 2610.25431 different (eviction) | all other near.md ids different (no allocation score).

Need: it is real. Hybrid serving under a hard cap. Practice today is uniform state + KV widths (2611.38968), or GGA+PW for state beside PM-KVQ-style shrinking for KV.

Strongest baseline: GGA+PW at the bytes left beside a PM-KVQ shrink (arms G/N), plus a LoopKV-style forward-KL knapsack on own text as the ablation for the score.

Settings
- Exact window: PM-KVQ, IntactKV and KVSink keep the first or sink tokens exact. KVSink: up to 81% less key error. Inherited from the user's KIVICache, so the comparison could change.
- Sampling top_k/top_p: these define the "never emit" support, so the score depends on them directly. Inherited and still OPEN.
- PM-KVQ widths: the paper uses 16>8>4>2; ours is 4>3>2 (from the user). Its RedPajama calibration and positional calibration are dropped.
- 2611.38968: error feedback lifts 8-bit state GSM8K from 0.345 to 0.600. Left out here.
- Items chosen by the original's natural end: no published counterpart; this is selection bias of ours.
- Others: no published setting differs.

Marks: the LoopKV PDF would not open, so I read the HTML (first 100k characters). OnlineQAT, TempQuant and the on-policy PTQ paper I saw only in a search listing.
```

Sources: [LoopKV](https://arxiv.org/html/2611.04137v1) · [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [Joint KV/State](https://arxiv.org/html/2611.38968) · [KL Lens](https://arxiv.org/html/2604.13440) · [Displacement](https://arxiv.org/html/2606.19558) · [Low-Discrepancy Dither](https://arxiv.org/pdf/2609.39185) · [RateQuant](https://arxiv.org/pdf/2605.06675) · [TempQuant](https://arxiv.org/pdf/2611.22128) · [OnlineQAT](https://arxiv.org/pdf/2610.09346) · [On-policy PTQ](https://arxiv.org/pdf/2609.36828)
