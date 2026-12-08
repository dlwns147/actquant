# Preregistration — E-new: Uniform feasible sample versus knapsack on a frozen fresh six-task panel

**In plain words.** We draw configurations uniformly at random from all compression allocations that fit under each of two memory budgets. We score them and the knapsack baseline on the same new items. Then we count how many match or beat the knapsack. If none do at either budget, the hypothesis that winners are common (at least 10%) is refuted for this panel. If several do, the hypothesis that the knapsack is an extreme outlier (at most 1%) is refuted. A bootstrap over item clusters tells us whether either conclusion would likely survive a different set of fresh items. This does not explain why the five historical calibration-selected configurations lost.

- Type: discriminative
- Target claims: C-0038 (at least 10% of feasible configurations are panel winners at each budget), C-0046 (at most 1% at each budget)
- Depends on: none
- Question: On a frozen fresh six-task panel, how many uniformly sampled memory-feasible configurations match or beat the knapsack at 5.155 and 5.762 GiB, and is that count robust to item resampling?

## Machine-readable predictions
```predictions
- claim: C-0038
  metric: panel_winners_max_over_budgets
  group: uniform_sample
  direction: above
  threshold: 0.5
  why: "Zero panel winners at both budgets (max below 0.5) would refute the at-least-10% hypothesis on this panel, an event of probability at most 0.9^(2n) under that hypothesis."
- claim: C-0046
  metric: c0046_exceedance_flag
  group: uniform_sample
  direction: below
  threshold: 0.5
  why: "The flag is 1 when either budget has at least k(n) panel winners (k = 2 for n = 15 or 20, k = 3 for n = 30), which has probability at most 3.34% if prevalence is at most 1% at each budget."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0038: at least 10% panel winners at each budget | At least one panel winner at each budget. The probability of zero at both is at most 0.9^(2n), e.g. 4.24% at n = 15. | Zero winners at both budgets becomes likely, e.g. 0.99^(2n) = 74% at n = 15 if the true prevalence is 1%. |
| C-0046: at most 1% panel winners at each budget | Fewer than k(n) winners at each budget, with probability at least 96.7%. | At least k(n) winners at some budget. At 10% prevalence this has probability 69.9% (n = 15), 84.7% (n = 20) or 83.1% (n = 30). |
| Measurement question: item noise leaves the ranking unresolved (applies to either claim) | The decision reached on the panel recurs in at least 80% of joint cluster-bootstrap resamples. | The decision recurs in fewer than 80% of resamples, and the fresh-item conclusion is inconclusive. |

## Design
- **Manipulated variable:** the configuration. Configurations are uniform draws without replacement from the feasible set at each budget, versus the unchanged knapsack.
- **Sampling frame (frozen before any scoring, in `frame.json`):**
  - *Legal choices.* Per-layer legal choices for weight bit-width, key/value-cache bit-width and ThinK key-channel pruning ratio, copied exactly from the stage-2 search's config schema.
  - *Canonical representation.* Choices that produce byte-identical deployed tensors map to one canonical value, so each distinct deployment is counted once.
  - *Feasibility.* memory ≤ b, using the same byte formula for every arm including the knapsack (C-0037). There is no lower memory band.
- **Sampler:** exact uniform sampling by counting.
  1. Integerize per-layer byte costs.
  2. Compute by dynamic programming over layers the number of feasible completions for every prefix and remaining budget. The total gives the population size N_b.
  3. Sample layer by layer with probability proportional to the completion counts.
  4. Reject and redraw a canonical duplicate (without replacement).
  5. Use one recorded seed per budget, with independent seeds across budgets. A separate seed is used for pilot draws, which are excluded from the counts.
- **Controlled variables:** model (Qwen3-8B), context length 16K (LONGBENCH_MAXLEN = 16384 where applicable), decoding settings, GPU type (A100-80GB only), panel items, and the scoring code.
- **Strongest simple baseline:** the knapsack (multiple-choice knapsack over FP16-referenced per-layer sensitivities), unchanged. Optional side comparator: s0le, added only if the cost ladder leaves room. Its historical reference must be recomputed with six-task weights, and it does not enter any decision.
- **Model / data:**
  - Clusters come from the verified fresh pools (json_kv 373, kilt_nq 792, kilt_triviaqa 756, kilt_hotpotqa 753, banking77 2375, clinic150 2392).
  - A frozen hash split keeps at least two-thirds of each task's fresh clusters reserved for the final verdict.
  - The panel takes m clusters per task, one item per cluster.
- **Seeds:** one sampling seed per budget for the main draw, plus one pilot seed. Scoring is deterministic. Robustness comes from n draws and B = 2000 bootstrap resamples.
- **Cost gate and locking:**
  1. *Smoke test.* Knapsack at 5.155 GiB on 1 item per task (directive).
  2. *Timing pilot.* The knapsack plus one pilot draw at each budget, on 10 clusters per task (4 runs). This measures c_load (GPU-hours per run for loading, setup and logit-capture overhead) and c_item (GPU-hours per item, including generation and logit capture).
  3. *Projection.* T(n, m) = spent_so_far + (2n + 2)·(c_load + 6m·c_item) + replay check.
  4. *Ladder.* Choose the first (n, m) in the order (30, 100), (20, 100), (15, 100), (15, 75), (15, 50) with T ≤ 56 GPU-hours. Add the s0le comparator only if T + 2 runs ≤ 56.
  5. *If nothing fits:* stop with outcome I-cost.
  6. *Lock.* Write n, m, the seeds, N_b and the panel cluster ids to `lock.json`, with its hash, before any main-sample scoring.
  7. *Actual-spend stop.* Track GPU-hours from the job wrapper's own records. Launch no new job once cumulative spend reaches 60. Any experiment incomplete at 64 is outcome I.
- **Capture for every scored configuration (all draws, knapsack, optional s0le):** item id, cluster id, task, per-item score, generated tokens, the top-20 logits at the first answer/decision token, and the configuration's memory in bytes.
- **Known-answer / sanity tests:**
  1. *Sampler uniformity.* On an enumerable toy space (e.g. 4 layers with unequal completion counts per first choice), 10⁵ draws must match the exact uniform distribution (chi-square p > 0.01). Each first-choice frequency must also match its completion-count share.
  2. *Self-comparison.* Scoring the knapsack output file against itself must give every task difference and every bootstrap difference exactly zero, and count as a match.
  3. *Archived replay.* The knapsack rescored on 20 archived items must match the stored tokens token for token.
  4. *Planted effect.* A +2-point shift planted in one synthetic configuration's per-cluster scores must be recovered inside its bootstrap interval.

  Any failure gives outcome I.

## Metrics
- **Primary:** W_b, the number of panel winners at each budget b. A panel winner has an equal-weighted mean of the six per-task paired differences from the knapsack of at least 0.
  - `panel_winners_max_over_budgets` = max(W_5.155, W_5.762).
  - `c0046_exceedance_flag` = 1 if any W_b ≥ k(n).
- **Item-precision gate:** per-cluster scores for all configurations are kept. Each of B = 2000 resamples draws clusters with replacement within each task, applies the same draw to every configuration and the knapsack, and recomputes every difference and every W_b.
  - A configuration is **near zero** if its 95% bootstrap interval for the mean paired difference covers 0.
  - For each claim, the **reproduction rate** is the fraction of resamples reaching the same decision as the observed panel. This uses the C-0038 zero-at-both event and the C-0046 exceedance event, both computed with the locked n and k.
  - A rate of at least 80% means the decision transfers to fresh items. Below 80%, the fresh-item conclusion is inconclusive.
- **Secondary:**
  - per-task and per-budget difference distributions, and the number of near-zero configurations;
  - exact finite-population upper and lower prevalence bounds using N_b: one-sided 95% per budget, and Bonferroni 97.5% for simultaneous statements;
  - each draw's memory relative to b (descriptive only);
  - optional s0le difference.
- **Token/logit qualification:** for every panel winner and the nearest miss at each budget, compute the share of the net item gain over the knapsack that comes from items where the knapsack's output is a format failure but the configuration's output is not. Format failures are empty output, hitting the max-token limit, a non-label answer on banking77/clinic150, or an invalid key format on json_kv. If that share is at least 50%, the winner is reported as "format-driven". It is still counted, but the score-based interpretation is flagged. On banking77 and clinic150, also report the decision-token logit margin (chosen label minus runner-up) on the items that are won and lost.

## Decision rule (outcome → next action)
The rules are checked in order, and each claim gets its own outcome. A sanity failure or a cost/spend stop gives outcome I for both claims, and no status changes. The item-precision gate takes precedence over the panel counts: a claim's status changes only if its decision's reproduction rate is at least 80%. Otherwise the panel counts are recorded as fixed-panel observations and the claim stays hypothesized.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| C-0038: W = 0 at both budgets, reproduction ≥ 80% | Winners are rarer than 10% at at least one budget, on this panel and robustly to item resampling. | C-0038 → refuted (evidence: this experiment). | S8. Charter §8 kill check: this counts as "no knapsack-beating config" only together with the mechanism condition. |
| C-0038: W = 0 at both budgets, reproduction < 80% | Zero on this panel, but not robust to items. | C-0038 stays hypothesized. Fixed-panel observation recorded. | S8. Next: new item panel for the same locked configurations. |
| C-0038: W ≥ 1 at either budget (any reproduction rate) | Not refuted. W ≥ 1 at both budgets shows panel matches exist without establishing 10% prevalence. | C-0038 stays hypothesized, with notes giving the per-budget prevalence intervals. It is supported only if the simultaneous 97.5% lower bounds reach 10% at both budgets with reproduction ≥ 80%. | S8. |
| C-0046: W_b ≥ k(n) at either budget, reproduction ≥ 80% | The knapsack is not in a ≤1% tail at that budget. | C-0046 → refuted. | S8. A thread for searching more widely becomes worth proposing. |
| C-0046: W_b ≥ k(n) at either budget, reproduction < 80% | Exceedance on this panel only. | C-0046 stays hypothesized. Fixed-panel observation recorded. | S8. |
| C-0046: W_b < k(n) at both budgets | Consistent with a far tail, but this cannot support C-0046 by itself, because the result is also likely at prevalence between 1% and 10%. | C-0046 stays hypothesized, with notes giving the upper bounds. | S8. |

Mixed counts (e.g. two winners at one budget and none at the other) are resolved by applying the C-0038 rows and the C-0046 rows independently. For example, W = (2, 0) at n = 15 leaves C-0038 hypothesized, because not both counts are zero. The same result refutes C-0046 if reproduction is at least 80%.

## Budget
- Max GPU-hours: 64 A100-80GB GPU-hours, including smoke test, timing pilot, replay check, main runs and optional s0le. The projection must be ≤ 56, no new launches happen at ≥ 60 actual, and 64 is a hard stop.
- Max wall-clock: 48 hours (parallel A100 jobs).

## Pseudocode
```
frame = freeze_frame(stage2_schema, canonicalize, byte_formula)          # frame.json
assert toy_uniformity_test(sampler) and self_compare_zero() and replay_20_items_match()
smoke(knapsack, b=5.155, items=1 per task)
c_load, c_item = timing_pilot(knapsack + pilot_draw(seed_pilot) per budget, m=10)
n, m = first_fit([(30,100),(20,100),(15,100),(15,75),(15,50)], T<=56) or stop("I-cost")
panel = hash_split(fresh_clusters, reserve>=2/3)[:m per task]; write lock.json
for b in (5.155, 5.762):
    N_b = dp_count(frame, b); configs_b = uniform_without_replacement(frame, b, n, seed_b)
    for cfg in configs_b + [knapsack]: run(cfg, panel) -> per-item score, tokens, top20 logits, cluster id
    D[cfg][task][cluster] = score(cfg) - score(knapsack)          # keep per-cluster, not scalars
    W_b = #{cfg : mean_task(mean_cluster(D[cfg][task])) >= 0}
for r in 1..2000: resample clusters within task (shared across cfgs) -> W_b^r, decisions^r
reproduction[claim] = mean(decision^r == decision_observed)
report per task/budget, bounds via hypergeometric(N_b), format-failure shares, logit margins
stop launching if spent >= 60
```
