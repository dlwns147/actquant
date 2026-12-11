# Preregistration — Size a locked comparison at the two target caps

Use measured paired score variability to estimate how many independent questions a future compression method comparison would need. The output supports experiment planning. It does not adjudicate search mechanisms.

- Type: diagnostic
- Target claims: C-0094 (what limits fixed-cost joint compression search).
- Code change: new
- Depends on: none
- Size: Reuse the audited baseline summary for 100 independent paired question clusters per task across six tasks, two caps and one greedy run per allocation. The draft reports paired task standard deviations ranging from 0 to 30.2 percentage points in that comparison. Plan for a true two-point lead over a comparator at each cap, and bracket uncertainty about transfer to a new method by using the measured variance and twice that variance. No new observations are collected.
- Inputs: `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/analysis/summary.json`, the verified path to the audited intact grid-versus-knapsack comparison summary.
- Start from: none
- One-item command: `python3 -c 'import json; p="/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/analysis/summary.json"; r=json.load(open(p))["tasks"][0]; assert r["n_pairs"]==100 and 0<=r["paired_sd"]<=2; print(json.dumps({k:r[k] for k in ("budget","task","n_pairs","paired_sd")}))'`
- Expected fields: `budget`, `task`, `n_pairs`, `paired_sd`. The standard deviation is in score units on the 0–1 scale. Convert to percentage points for planning.
- Question: Under the measured paired variance and a higher-variance scenario, how many paired clusters per task would a future trial need to reliably detect a true two-point lead at both caps against both intact baselines?

## Hypotheses and predictions

If future paired variability is comparable to the archived contrast, measured-variance sizing applies as a working estimate. If the future contrast has twice the variance, the same decision requires approximately twice as many question clusters. These are planning scenarios. The future method’s data must establish its actual variance.

## Design

- Manipulated variable: Hypothetical paired variance at each cap and equal cluster count per task.
- Controlled variables: Six equally weighted tasks, hard caps of 5.155 and 5.762 GiB, and a positive lower bound for each of the four method-versus-rival contrasts.
- Strongest simple baseline: Intact hard-cap grid and intact knapsack as planned rivals. Use only their archived paired variance as a planning reference.
- Model and data: Qwen3-8B at 16,384 tokens. Require six task entries per cap, 100 pairs per entry and finite standard deviations. Confirm that the summary records no shared questions across tasks. A future trial with shared questions needs cluster-aware sizing.
- Seeds and independent items: One archived greedy run per allocation. The planning units are question clusters. The estimates condition on locked allocations and do not cover variability across search runs.
- Known-answer check: Six independent tasks with a paired standard deviation of 24 points each and 96 clusters per task give a macro standard error of 1 point. Doubling all task variances doubles the required cluster count before rounding. Reject missing or duplicated task-cap entries.

## Metrics

For equal allocation of \(n\) clusters per task and paired variance \(s^2_{bt}\) in squared percentage points for task \(t\) at cap \(b\), use \(SE_b(n)=\sqrt{\sum_{t=1}^{6}s^2_{bt}/(36n)}\). Allocate a one-sided familywise error of 0.05 across four contrast bounds. Allocate a miss probability of 0.05 per contrast so that the union bound targets at least 80% joint power under the planning assumptions of a true two-point lead in every contrast and approximately normal estimates. Calculate the smallest integer \(n\) with \(2/SE_b(n)\ge z_{0.9875}+z_{0.95}\) under each variance scenario.

Report the per-task paired deviation, the implied cap-specific standard error at 100 clusters per task, and the largest recommended count across caps. For a prospective trial, use those counts only after checking independent-item availability and the new contrasts’ variance assumptions. Report all other caps as unestimated. The source experiment retains generated tokens and first-step logits. This diagnostic uses its aggregate variance summaries and makes no token-level attribution.

## Decision rule

| Outcome | Interpretation | Claim status change | Next action |
|---|---|---|---|
| Both variance scenarios produce counts that fit a future verified fresh-item manifest. | The four-contrast panel is feasible under the tested assumptions. | None. | Use the larger count for planning once a method and locked comparison exist. |
| The higher-variance count exceeds the verified supply. | The panel cannot support the chosen joint-power target under that scenario. | None. | Obtain more independent items or explicitly narrow the future trial’s decision. |
| Missing, inconsistent or invalid summary data. | The archive cannot support this calculation. | None. | Return an inconclusive planning result. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 10 CPU minutes after startup.

## Pseudocode

```text
read and validate the audited summary
run the planted variance checks
convert task standard deviations from score units to percentage points
for each cap and variance scenario:
    sum six task variances and calculate the minimum integer cluster count
publish the cap-by-task input table and the required counts
```
