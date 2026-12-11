I withdrew the grid runner-up trial. It could identify a better allocation among two fixed pairs, but it could not distinguish an unstable calibration ranking from a reproducibly misleading objective, and its planned precision made a two-point advantage difficult to rule out. The revised preregistration uses audited baseline scores to size a future method comparison without scoring new questions. The cause of the search limitation remains open. [OBS:draft.md] [OBS:review.md] [OBS:experiments/E-0023/audit.json] [INFER]

```response
- id: I1
  issue: "The draft is likely to return HOLD when both runner-ups have zero true advantage."
  decision: alternative
  reason: "The review identifies a real precision problem. The proposed 4.5-point equivalence margin could declare a tie while admitting the two-point advantage the original claim cares about, so the revised design keeps two points for planning and estimates the precision needed to decide."
  changed: "Removed the runner-up win, kill and HOLD rows and replaced them with a CPU-only sample-size diagnostic at a fixed two-point planning effect."
- id: I2
  issue: "The draft uses fresh questions and rescores grid winners with stored outputs."
  decision: alternative
  reason: "Reusing aligned historical outputs would reduce the cost of a historical comparison. Even that cheaper comparison would leave the main mechanisms unresolved, so the revised diagnostic uses existing baseline summaries and requires no inference."
  changed: "Removed the four inference arms, fresh-cluster manifest and overlap checks. The prereg Inputs field now contains only the audited baseline summary."
- id: I3
  issue: "A rank-two comparison supplies neither a mechanism test nor a search metric or method."
  decision: alternative
  reason: "A paired standard error measures uncertainty about calibration divergence and cannot predict that downstream differences are zero. I withdrew the runner-up claim and used the registered diagnostic to size a future comparison against measured baselines."
  changed: "Withdrew proposed claim C-0095 and the rank-two preregistration. The shortlist leaves proposal coverage with the running uniform-sampling experiment and calibration repeatability with its existing thread."
- id: I4
  issue: "The allocation inventory and answer-failure counts are supporting tasks, and a first-character match is weak evidence of an initially correct answer."
  decision: accept
  reason: "Both entries already have supporting-task status. Allocation compatibility requires checking cache group sizes, while answer-prefix counts require task-specific payload definitions."
  changed: "Retained C-0089 and C-0090 as context with their existing supporting-task roles."
```

## Analysis

### C-0094 — What limits fixed-cost joint compression search?

The draft’s useful result is a bound. For an evaluated feasible set \(S\), a grid winner \(g\), a runner-up \(r\), and expected downstream score \(V\), the loss from selecting \(g\) is at least \(V(r)-V(g)\). One clear runner-up win would establish a local selection loss. A small difference would leave the other evaluated configurations and the unvisited space unresolved. *Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice* uses the related concept of top-\(k\) decision regret to evaluate proxy rankings for training-data recipes. The compression comparison would be a two-pair application of that idea. [INFER] [FACT:arXiv:2512.24503] [Paper](https://arxiv.org/html/2512.24503v2)

The three explanations imply different measurements. A practical tie is the mundane outcome to check in any fixed-pair comparison. [INFER]

| Explanation | Discriminating observation | Cheapest relevant next action |
|---|---|---|
| Candidate generation misses useful allocations. | Changing the proposal distribution improves downstream quality with the same selection rule and number of complete calibration evaluations. | Read E-0022, the running uniform feasible-allocation experiment, when audited. It tests access to competitive configurations. Attributing any advantage to the proposal distribution would require an equal-cost comparison that holds selection fixed. [OBS:PROMPT.md] [OBS:draft.md] [INFER] |
| The calibration draw changes the choice. | Disjoint sets of complete documents change the selected allocation, and the choices differ materially downstream. | Use the work on C-0032, the existing calibration-draw instability hypothesis. A rank change alone establishes sensitivity to the draw. [OBS:knowledge/INDEX.md] [INFER] |
| A reproducible calibration preference misorders downstream quality. | The same preference recurs on disjoint calibration draws, while an adequately precise downstream comparison favors the other allocation. | Require both observations on the same locked pair. Use the baseline archive to size a future comparison before spending fresh items. [INFER] |
| The compared allocations are practically tied. | A simultaneous interval lies entirely inside a prespecified range of negligible effects. | Choose the practically relevant margin before sizing. A wide interval spanning zero leaves a tie unresolved. [INFER] |

The ordered grid pairs are rows 328 versus 344 at 5.155 GiB and 494 versus 89 at 5.762 GiB, from one archived Qwen3-8B search at 16,384 tokens. The runner-up uses 46,661,632 fewer bytes and 16,850,848 fewer bytes, respectively. Those byte counts remove overspending as an explanation for a runner-up win. They supply no downstream evidence for either pair. [OBS:experiments/E-0021/results/grid_rows.json] [INFER]

The draft’s planning standard error was about 1.1 percentage points for a different pair of allocations. With its proposed simultaneous interval, ordinary sampling error near a true zero could leave the upper bound above +2 points. The reviewer’s alternative would make a decision more reachable by widening the equivalence margin to ±4.5 points, which changes the scientific question. Likewise, uncertainty in the mean paired Jensen–Shannon divergence across 16 calibration documents gives no bound on downstream disagreement. A large downstream difference for a calibration near-tie is compatible with both an unstable comparison and a calibration objective that barely responds to a consequential difference. [OBS:draft.md] [OBS:review.md] [INFER]

The nearest project attempts were G-0106, the closed uncertainty-band tiebreak, and G-0133, the held-out calibration winner’s-curse check. Their revival conditions require a new mechanism with a distinguishing prediction. Neither runner-up rank nor a standardized calibration gap supplies one. [OBS:knowledge/graveyard.jsonl] [INFER]

### C-0089 — Inventory upgrade-compatible allocation pairs

The draft identified one scored cross-cap pair, grid rows 344 and 89. The higher-cap allocation preserves or raises all bit widths and does not increase pruning, but its key-cache quantization groups grow in seven layers and its value-cache groups grow in one layer. Under the stated componentwise definition, that makes the pair incompatible. Coverage of other independent pairs remains unknown. [OBS:draft.md] [OBS:experiments/E-0023/results/prep]

### C-0090 — Classify stored answer failures

The archived grid comparisons contain zero wrong lookup answers among 100 questions per cap in one greedy run per allocation, so these arms provide no examples for estimating the share of lookup failures that occur after a correct prefix. For classification, a matching first character of a numeric label can occur even when the prediction is a different class. Any later recount should preserve the full matching-prefix length, the gold payload length and the parsed class identity. [OBS:experiments/E-0023/results/runs] [OBS:draft.md] [INFER]

## Open questions

- We do not know which limitation dominates. The uniform-sampling result can establish whether the sampled distribution reaches competitive allocations. A controlled change in proposal distribution would still be needed to compare search procedures at equal evaluation cost. [OBS:draft.md] [INFER]
- We do not know how variable the paired scores of a future method and its rivals will be. The audited grid-versus-knapsack panel supplies a planning reference. Its item variability need not transfer to a different pair, and its greedy runs supply no estimate of search-seed variability. [OBS:experiments/E-0023/results/analysis/summary.json] [INFER]

## Ranked shortlist

1. **Size a future locked method comparison from the archived baseline variance.** This CPU diagnostic gives a sample-size range and reports how sensitive it is to larger paired variance. [INFER]
2. **Use the running uniform-sampling experiment as evidence about coverage.** Its audit can establish whether competitive configurations appear in the sampled feasible region. [OBS:PROMPT.md] [INFER]
3. **Defer pair-specific tests of calibration misordering.** Revisit when a prospective method yields a material downstream contrast worth explaining, or when a test can distinguish repeatability from objective mismatch. [INFER]

## Knowledge updates

No claim status changes. The draft’s C-0095 proposal, a two-point grid runner-up advantage, is withdrawn before entry into the ledger. [OBS:draft.md] [INFER]

```refs-jsonl
{"id":"arXiv:2512.24503","title":"Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2512.24503","where":"arXiv","purpose":"Verify the title and setting of the review's closest precedent for proxy decision regret.","found":[{"id":"arXiv:2512.24503","title":"Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice","relevance":"partial","note":"The study evaluates how small proxy models rank data recipes for larger target models."}],"conclusion":"The paper is a precedent for proxy evaluation in data curation."}
{"query":"regret","where":"arXiv","purpose":"Locate the exact decision-regret definition in the full text at https://arxiv.org/html/2512.24503v2.","found":[{"id":"arXiv:2512.24503","title":"Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice","relevance":"partial","note":"The paper compares the best target-scale result in the proxy's top-k shortlist with the global best target-scale result."}],"conclusion":"The draft's two-pair comparison is a lower-bound witness for a related selection loss and leaves the best result across the full evaluated grid unknown."}
```

~~~prereg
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
~~~

~~~brief
**What changed.** We withdrew the comparison of two grid runner-ups and replaced it with a sample-size calculation for a future method trial.

**Question.** Does joint compression search miss promising allocations, choose differently when calibration documents change, or consistently prefer allocations that perform worse downstream?

**Result.** We do not know yet. Comparing runner-ups against grid winners could show that the grid overlooked a better allocation. It would take a separate calibration comparison to explain the reversal, and the proposed benchmark panel would often leave a two-percentage-point gain unresolved.

**Why we think so.** E-0023 (the audited comparison of the intact grid and knapsack baselines) used 100 paired question clusters per task across six tasks and one greedy run per allocation. It provides measured question variability. Its precision is a planning reference for other comparisons.

**What would prove it wrong.** Reliable measurements of new method-versus-baseline pairs could show that their scores are substantially less variable than the archived baseline differences.

**Disagreements.** The review proposed a cheaper historical trial and a wider tie margin. We retained the two-point planning effect because a wider margin would answer a different question.

**Next.** Estimate how many paired questions a future method comparison needs at both caps. The calculation costs zero graphics processing unit hours and up to ten minutes of central processing unit time.
~~~

~~~research-md
# Where fixed-cost joint compression search loses downstream quality

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a long-context model loses downstream quality because the search misses useful allocations, because changing calibration documents changes its choice, or because a reproducible calibration preference favors a worse allocation. The search jointly chooses weight precision, key and value cache precision and grouping, and channel pruning. The project seeks a procedure that beats both intact baselines under the same hard memory cap.

## What is established

E-0021 (audited hard-cap grid replay) identifies the winners of a single 520-configuration Qwen3-8B grid at 16,384 tokens. Its runner-ups consume 46,661,632 fewer bytes than the winner at 5.155 gibibytes and 16,850,848 fewer bytes at 5.762 gibibytes. Their downstream scores remain unknown.

E-0023 (audited intact-baseline comparison) supports C-0088 (unresolved grid-versus-knapsack ordering). On 100 paired question clusters per task across six tasks and one greedy run per allocation, grid minus knapsack averaged −0.33 percentage points at 5.155 gibibytes and +0.50 percentage points at 5.762 gibibytes. Both intervals included zero. The experiment supplies a reference for paired question variability.

## Current hypotheses

The three explanations for the search limitation remain open. A controlled proposal comparison would change candidate generation while holding the selection rule and the number of complete calibration evaluations fixed. Calibration instability would require different picks on disjoint full-document draws, with a downstream difference large enough to matter. A misleading objective would require a reproducible calibration preference for a choice that scores materially worse downstream.

C-0032 (calibration draw changes paired advantage) is a hypothesized explanation owned by an existing thread. E-0022 (running uniform feasible-allocation trial) tests whether its sampling distribution reaches competitive allocations. We do not know yet whether it does. The cheapest check is to read the audited result when available.

## Tried and dropped

The project previously closed an uncertainty-band tiebreak and a held-out calibration winner’s-curse test. The draft runner-up trial was withdrawn because it would test only two pairs and could not identify the cause of any reversal. An archive inventory of cross-cap allocation compatibility and a count of stored answer failure types remain supporting tasks.

## Open questions and next step

The next diagnostic uses archived paired variance to estimate how many questions a future locked method trial needs to show a positive lower bound at both caps against both baselines. It also sizes the trial under a higher-variance scenario. This costs no graphics processing unit time and preserves the fresh verdict questions for a method comparison.
~~~

The registered diagnostic can run from a verified audited input and requires no new scoring. The next analysis should report its planning estimates and leave the status of the search mechanisms open. [OBS:experiments/E-0023/results/analysis/summary.json] [INFER]

```vote
next: A
focus: [C-0094]
reason: "Analyze the zero-GPU sample-size diagnostic for the fixed-cost joint compression search problem before committing fresh questions to a prospective method comparison."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```