# Round 11 — Claude (before reading R11_codex.md): search methods
## Position (with a falsification I ran in my head on existing numbers before writing)
A search method can raise benchmark results above the knapsack only if it lands somewhere J does not prefer: the knapsack's two wins (5.155, 5.762) have WORSE J than s0le, both on the 16 search documents AND at 16K on held-out gov_report (Codex R10: ln J_s0le - ln J_knap = -0.056 / -0.029). So no better optimizer of J, and no regularizer whose strength is tuned on held-out J (Goodhart / over-optimization, e.g. 2210.10760, 2506.19248), can reach those configs. I checked my own over-optimization idea against those numbers and dropped it: the benchmark-free "gold" (held-out 16K J) agrees with the proxy where the benchmark disagrees.
Therefore search-method proposals split cleanly:
(1) EFFICIENCY of reaching J's optimum (legit, measurable without benchmarks, never improves benchmarks by itself);
(2) EFFECTIVENESS, which requires the search to optimize a different objective. That objective must come from a metric that passes (S / TR / H3 / M / EVR, pending). So effectiveness is gated on the metric screen, and search design should be ready for a VECTOR objective.

## Proposal A (effectiveness; gated): vector-objective search with a certified Pareto set per budget
- Observation: the derived metrics are channel-specific by construction (EVR: score channel; H3: confident-margin erosion; S/TR: output error). R8 proved a scalar cannot be right for every task weighting.
- Gap: compression allocation searches return one scalar argmin per budget (AMQ 2509.12019, EvoPress 2410.14649). None return a certified set of non-dominated configs across error channels with a bound on what was missed.
- Hypothesis (math): with per-channel GP posteriors f_k, the expected hypervolume improvement is evaluated over the product space at each budget. A config outside the set is certified dominated when its upper confidence bounds are dominated by an observed point on every channel (the epsilon-PAL rule, Zuluaga et al. 2013; JMLR 2016). The search stops a budget when the epsilon-Pareto set is certified. The benchmark gain comes from the declared utility choosing inside a CERTIFIED set rather than from one channel.
- Falsification: on the fresh trial, the utility-chosen member of the certified set must beat both knapsack and grid at 5.155 and 5.762 (lower bounds > 0). Prediction: only if at least two channels pass their screens; otherwise do not run.
- PoC: CPU replay on the panel metric values once two channels exist; GPU only for the fresh trial.
## Proposal B (efficiency): certificate-driven stopping and allocation of the 50 x 200 budget across memory budgets
- Observation: stage 2 spends equal effort on every budget, though R9 / P1 show the decision matters only where near-optimal configs differ.
- Gap: no allocation search allocates evaluations across budgets by a bound on remaining regret.
- Hypothesis: with the block-SE GP on log J, the per-budget simple-regret bound from GP-UCB (Srinivas et al. 0912.3995; the finite-pool variant) gives a certificate (LCB of the best unevaluated config vs the best observed). Spending the next batch on the budget with the largest certified gap reaches every budget's certified optimum (gap < ln J noise ~0.02) in fewer J calls than uniform allocation.
- Falsification: blinded replay on the 10,520-config archive (labels revealed only when queried, same seeds). Paired J calls to reach each budget's frozen target. Prediction: >= 30 % fewer calls in total, with no budget worse than uniform by > 10 %.
- PoC: CPU only, zero GPU.
## Red team
- A is not runnable until channels pass. If none passes, A is empty and only B remains, which is efficiency only.
- B on a finite archive pool is easier than the real space (the pool already concentrates near the front), and the certificate depends on a well-specified GP (block-SE on log J may be miscalibrated at the front).
- B is close to "incremental" BO engineering. Its value is a measured call reduction, not a new idea.
