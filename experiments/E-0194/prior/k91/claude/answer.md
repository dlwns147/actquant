```
VERDICT: GO
No published work predicts the damage of a precision schedule that changes during decode (per-plan damage
weighted by how long each plan is used), or picks schedules from a refitted posterior, for joint state+KV
in a hybrid. So the accuracy lost by PM-KVQ's memory-triggered 4>3>2 cut against a schedule chosen by
prediction has never been measured (size unknown). That gap is the first measurement: does the
duration-weighted prediction rank tested schedules on Qwen3.5-4B at W4?

Closest works (full text opened unless marked)
- PM-KVQ, arxiv.org/html/2505.18610v2 (v2 2026-07). §3.1: "Once the memory budget is fully utilized, we
  apply a bit-width shrinking strategy". §3.2: the block bits come from first-order Taylor sensitivity
  plus an integer program in CVXPY. Shares the progressive schedule and the gradient cost. Differs at
  steps 2-4: cut points follow memory occupancy, not predicted damage; no surrogate; no refit; no state.
- 2611.38968 (2026-11), §4.5: "reading off the Pareto frontier ... rather than by solving". Widths are
  fixed for the whole decode. §7.2: the per-layer damage predictor fails (Spearman -0.08 / +0.13).
  Shares the joint state+KV setting. Differs: no schedule, no predictor that works.
- GGA+PW, 2610.39931 (2026-10), §4.2.3: "Both stages are solved by global dynamic programming". Gradient
  adjoint cost, frozen table, no KV (App. B.5), no refit.
- BreadthKV, 2610.05685 (2026-10). Abstract: offline attention error "does not predict it reliably".
  §5.3: calibrated width gives only +0.4 pp over always-2-bit. A warning that the surrogate step may fail.
- MultiAlloc, 2610.18642 (2026-10). App. B: surrogates "are not intended to predict the absolute
  downstream accuracy". +0.4 to 1.4 over PM-KVQ, static policy.

Ids
2505.18610v2 part (schedule exists; its trigger and the predictor differ) | 2611.38968 part (joint, static) |
2610.39931 part (gradient cost, state only) | 2610.18642 part (gradient surrogate, static) |
2610.05685 part (byte trade, fixed width) | 2602.22268 AutoQRA part (GP + EI over weight bits) |
2509.12019 AMQ part (proxy search) | 2410.14649 EvoPress part (search) | 2610.25431 MOSAIC part (learned
surrogate, eviction) | 2609.07966 MetaKV part (predict, choose once) | OpenReview:34VlQmtqkM part (composed
predictor, static) | 2611.35589 part (Fisher knapsack) | 2603.08727 ARKV part (online demotion, no
predictor) | 2502.04420 KVTuner, 2612.22714 DEFECT, 2609.24298 KV-COBRA, 2512.01953 KV-Pareto: different
(static KV) | 2611.07552, 2612.28739: different (rank, not width) | 2105.08195: different (generic BO) |
2611.40077: different (forgetting) | SemKV 2608.28911, KVServe 2605.13734: different, listing only.

Is the need real: yes. Anyone serving long reasoning under a memory cap meets it. Today they use
PM-KVQ's occupancy-triggered cut, or one fixed joint plan read off a grid (2611.38968, BreadthKV).

Strongest comparison: PM-KVQ's progressive cut with Taylor+IP block bits, on top of GGA+PW state. Also
"always lowest width" (BreadthKV §5.3), which calibration barely beat.

Settings
- KV widths: PM-KVQ uses 16>8>4>2 (ours 4>3>2), inherited from the user. Effect at our widths unmeasured.
- Exact tokens: PM-KVQ keeps the first token exact; BreadthKV keeps an fp16 window of 128 and quantizes
  in 64-token blocks. Ours: 128 exact, no sink.
- Error feedback: 2611.38968 Table: 4B 6-bit state .105 -> .560 on GSM8K, with feedback. Left out here
  as over-budget (inherited).
- State calibration: GGA uses 32 x 2048 WikiText-2. Effect on 16K decode unknown.
- Others (AWQ W4, sampler, metric, item choice, ledger cap): no published work sets them otherwise.
```

A Bayesian-optimisation search turned up a Lund master's thesis (lup.lub.lu.se). I saw it only in the search listing and did not open it. The other near-file notes didn't match the method at any step.

The first fetch of each of the three main papers came back as unreadable PDF. I quoted them from the arXiv HTML versions instead.

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610v2)
- [2611.38968](https://arxiv.org/html/2611.38968)
- [GGA+PW](https://arxiv.org/html/2610.39931)
- [BreadthKV](https://arxiv.org/html/2610.05685)
- [MultiAlloc](https://arxiv.org/html/2610.18642)
- [SemKV](https://arxiv.org/html/2608.28911v1) (listing only)
- [KVServe](https://arxiv.org/pdf/2605.13734) (listing only)
- [Lund thesis](https://lup.lub.lu.se/student-papers/record/9244460/file/9244462.pdf) (listing only)
