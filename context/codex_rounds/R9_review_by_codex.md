**Keep J as the baseline. There is enough headroom to test a benchmark-independent challenger, but the evidence does not justify an open-ended metric search.** At 5.155 and 5.762 GiB, choosing a panel winner on half the verdict items and evaluating it on the other half yielded **+0.856 and +0.862 macro points** over s0le. Both point estimates clear the requested 0.51-point threshold. The strongest flaw in Claude’s decision is the inference from *a better configuration exists* to *a search metric can identify it*. Even the split-item selector gets verdict labels that a deployable metric cannot use.

### Numerical audit

I verified the 40 panel rows against `archs.csv`, with 8, 12, 9, and 11 distinct architectures within the four budgets. I reproduced J’s **16/19** against s0le and all four reported all-pair concordances using full-precision J and item scores. Claude’s ceiling column, however, uses a different denominator from its J column. [Panel rows](/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json) · [J and macro output](/login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out) · [Power calculation](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/panel_power.py)

| Budget (GiB) | J correct / eligible pairs | Published plug-in, all pairs | Recomputed plug-in, J-eligible pairs |
|---|---:|---:|---:|
| 4.548 | 15/25 = 0.60 | 0.92 over 28 | 0.954 |
| 5.155 | 12/39 = 0.31 | 0.88 over 66 | 0.958 |
| 5.357 | 15/17 = 0.88 | 0.84 over 36 | 0.973 |
| 5.762 | 10/22 = 0.45 | 0.83 over 55 | 0.950 |

The last column uses 2,000 paired, within-task item bootstraps and the same eligibility rule as J: finite J for both configurations and observed absolute macro difference above 0.5. The denominator difference explains how J appeared to beat the “ceiling” at 5.357. [Published power output](/login2-data/leesangjun/out/actquant/cpu/ppower_1686696.out)

- **The plug-in is a diagnostic.** The logged 18.4/19 follows from treating each observed difference as its true effect and estimating the probability that a noisy repeat preserves its sign. Filtering on large observed differences can inflate that estimate. The data do not establish the size of the bias. The reported SD of 0.7 also omits covariance among comparisons sharing items and the same s0le baseline. It cannot establish how surprising 16/19 is.
- **All-pair concordance is valid as a description of this selected panel.** The 12/39 at 5.155 says J ordered those eligible pairs poorly. The 39 comparisons share configurations and verdict items, and the configurations came from earlier selection procedures. Treating them as 39 independent trials would not establish below-chance performance on future candidates. Moreover, correcting the order of two losing configurations can improve concordance without changing the selected architecture.
- **The apparent gains reproduce.** Knapsack beats s0le by +1.282 and +1.068 on the full items, with the logged pairwise ratios of 2.47 and 2.31 SE. Those SEs describe fixed comparisons. Choosing the maximum over 12 or 11 arms and then quoting its individual SE overstates the evidence for the winner. The supplied records also do not establish the claimed count of 25 failed metrics or the projected A100-hour cost. [Power output](/login2-data/leesangjun/out/actquant/cpu/ppower_1686696.out)

### Benchmark targeting

**Yes.** Choosing attention-W, MLP-W, K, V, or keep because it explains J’s errors on verdict items uses benchmark outcomes to choose the metric’s direction. Freezing the resulting predictor and evaluating it on fresh configurations can measure transfer to those configurations. It cannot make the original feature choice benchmark-agnostic. The proposed 60% and 75% cutoffs also lack a derivation, and failure on those individual axes would leave other structural explanations open.

A compliant challenger needs a mechanism and predicted sign derived from the model, quantization error, or benchmark-independent calibration data. Freeze that rule before inspecting verdict performance. Measure every selected candidate on every search document. Use the same procedure across models and lengths, then judge it across all budgets and tasks, including generated tokens, logits, and measured search cost.

### Deciding test

**Observation.** The full-panel winners gain over one point at both budgets, but the same verdict items determined each winner and its reported gain.

**Gap.** How much of that advantage survives when winner selection and scoring use disjoint items?

**Hypothesis.** At each budget, a winner chosen on half the items retains more than 0.51 macro points over s0le on the complementary half.

**Falsification.** Under the requested point-estimate criterion, a held-out mean at or below 0.51 fails that budget. Both budgets passed. The threshold is a power benchmark. Clearing it does not establish a confidence bound above 0.51.

**Minimal PoC, run on CPU.** I used all panel arms, including s0le, and all 18 tasks. Scored item IDs matched across arms within every task. For each of 2,000 seed-0 splits per budget, I split sorted item IDs randomly within each task, used the same halves for every arm, and preserved the original equal-task-within-family and equal-family macro weights. I selected the highest-macro arm on one half, scored its paired gain over s0le on the other, reversed the halves, and averaged both directions. This is a retrospective verdict diagnostic. It selects no feature or deployed configuration. [Item loader and macro definition](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/verdict_len.py)

| Budget (GiB) | Full-item best gain | Mean held-out gain | Margin over 0.51 | Central 95% of split results |
|---|---:|---:|---:|---:|
| 5.155 | +1.282 | **+0.856** | +0.346 | −0.073 to +1.282 |
| 5.762 | +1.068 | **+0.862** | +0.352 | −0.043 to +1.068 |

The ranges show sensitivity to partitioning the existing items. Repeating those partitions creates no new independent verdict data. My decision is to use the result as grounds for **one frozen challenger test** when there is an independently derived candidate. Its deciding outcome should be the quality and cost of the configuration it actually selects across the full evaluation. The verdict panel has already answered the narrower question of whether measurable selection headroom exists at these two budgets.