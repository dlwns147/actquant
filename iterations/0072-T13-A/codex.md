E-0024 (sample-size planning for a locked compression comparison) reproduced the audited result. To detect a true two-percentage-point lead over both baselines at both caps, the preregistered design needs 423 independent question clusters per task at measured variance or 846 at twice that variance. The earlier inventory falls short even at measured variance, and the current eligible supply remains unverified. The result leaves C-0094 (what limits fixed-cost joint compression search) open. [OBS:results_inbox/E-0024/results/sizing.json] [OBS:process/directives.md] [INFER]

## Analysis

### Locked rule and engine verdict

The preregistration predicted that doubling the paired variance would double the required count before rounding. For Qwen3-8B at 16,384 tokens, it specified an equally weighted six-task average and four one-sided contrasts, comparing a future method with intact grid and knapsack at 5.155 and 5.762 gibibytes (GiB). The rule allocates 5% familywise error across four lower bounds and 5% miss probability to each contrast. Under the normal approximation and a true two-point lead in every contrast, the union bound gives at least 80% joint power without assuming independence among the four contrasts. [OBS:results_inbox/E-0024/prereg.md] [INFER]

Both counts fitting a verified fresh-item manifest would establish conditional feasibility. A verified supply below the doubled-variance requirement would trigger more item collection or a narrower trial decision. Invalid source summaries would make the calculation inconclusive. The engine returned `none` because the locked rule contains no win or kill rows. The arithmetic passes and the feasibility decision remains open pending a current verified manifest. This agrees with the engine and the audit. [OBS:results_inbox/E-0024/prereg.md] [OBS:results_inbox/E-0024/verdict.json] [OBS:results_inbox/E-0024/audit_codex.md]

### Independent recomputation

E-0023 (audited intact grid-versus-knapsack comparison) supplied 100 paired question clusters per task at each cap and one greedy run per allocation. I recomputed from its source summary and matched its SHA-256 fingerprint to the production job record. The means below are grid minus knapsack. The standard deviations describe paired question-level score differences within that single run per allocation. Between-run spread is unestimated. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/analysis/summary.json] [OBS:results_inbox/E-0024/results/jobs.jsonl]

| Task | 5.155 GiB mean ± paired SD (percentage points) | 5.762 GiB mean ± paired SD (percentage points) |
|---|---:|---:|
| `json_kv` | +1.00 ± 10.00 | 0.00 ± 0.00 |
| `kilt_nq` | 0.00 ± 28.43 | 0.00 ± 28.43 |
| `kilt_triviaqa` | −2.00 ± 24.54 | +3.00 ± 22.27 |
| `kilt_hotpotqa` | +1.00 ± 30.13 | −1.00 ± 17.38 |
| `icl_banking77` | −2.00 ± 28.36 | +2.00 ± 20.00 |
| `icl_clinic150` | 0.00 ± 28.43 | −1.00 ± 10.00 |

The six-task means were −0.33 and +0.50 percentage points, respectively. The task variances summed to 4,030.30 and 2,106.06 squared percentage points. Dividing each sum by \(36n\) gives the variance of the six-task mean for \(n\) clusters per task under the preregistered assumptions. The standard-error ceiling is \(2/(2.241403+1.644854)=0.514634\) percentage points. Each reported integer count meets the ceiling, and one fewer cluster per task exceeds it. [OBS:results_inbox/E-0024/results/per_task_sd.csv] [OBS:results_inbox/E-0024/results/sizing.json] [INFER]

| Cap | Standard error at 100 clusters/task, measured / doubled (percentage points) | Minimum clusters/task, measured / doubled |
|---|---:|---:|
| 5.155 GiB | 1.058 / 1.496 | 423 / 846 |
| 5.762 GiB | 0.765 / 1.082 | 221 / 442 |

The planted case independently gives exactly one percentage point of standard error from six task standard deviations of 24 percentage points and 96 clusters per task. The saved checks also passed for exact doubling before rounding and rejection of duplicate or missing task-cap rows. The source summary records zero shared queries across tasks. The calculation used aggregate summaries. Generated outputs and first-step logits remain in the source experiment and were outside this diagnostic. The other eight charter caps and the historical eight-family panel remain unestimated. [OBS:results_inbox/E-0024/results/sizing.json] [OBS:results_inbox/E-0024/prereg.md]

### Deviations and alternative explanations

- The executor’s sizing numbers agree with the raw inputs. Its zero-GPU description applies to production. The smoke test reserved one L40S GPU for one second, about 0.000278 GPU-hours, under the engine default. A wrapper timeout led to an identical deterministic CPU rerun. The adopted first CPU job accounts for 0.184733 GPU-hours of the recorded 0.185011. The submission and audit identify that charge as an accounting error. The original smoke-test and first-run logs are absent from the copied inbox. [OBS:results_inbox/E-0024/exec_report.md] [OBS:results_inbox/E-0024/results/jobs.jsonl] [OBS:results_inbox/E-0024/audit_codex.md]
- The preregistration’s descriptive maximum was 30.2 percentage points. The source maximum was 30.134, and the calculation used that value. The validator skips covariance checks for a missing cap and fails on a cap with six zero variances. The fingerprinted input contains both covariance entries and positive total variance at both caps, so neither edge case explains the result. [OBS:results_inbox/E-0024/prereg.md] [OBS:results_inbox/E-0024/results/sizing.json] [OBS:results_inbox/E-0024/audit_codex.md]
- Variance transfer is the main uncertainty. Each scenario applies one archived baseline-pair variance to both future method-versus-baseline contrasts at a cap. An observed zero `json_kv` variance at 5.762 GiB gives no assurance of zero variance for a new method. Correlated questions or variability across search runs could also change the effective sample size. [OBS:results_inbox/E-0024/prereg.md] [OBS:results_inbox/E-0024/results/per_task_sd.csv] [INFER]

## Open questions

The earlier fresh-key inventory contains 373 `json_kv`, 792 `kilt_nq`, 756 `kilt_triviaqa`, 753 `kilt_hotpotqa`, 2,375 `icl_banking77`, and 2,392 `icl_clinic150` keys. Even before removing later uses, `json_kv` is 50 short of 423, and all four `json_kv` and KILT tasks fall below 846. The earlier split records a reserved subset, while E-0023’s preparation manifest points to the separate six-task, 100-items-per-task panel. Reconcile the reserved keys against subsequent exposures and count eligible independent clusters before assigning a feasibility outcome. Once a method is locked, assess whether its paired variability against each rival fits the planning assumptions. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/fresh/fresh_keys.json] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/panel/split.json] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/prep/manifest.json] [INFER]

## Ranked shortlist

1. **Reconcile the fresh-item manifest.** Start with `json_kv`, the only earlier inventory below the measured-variance requirement. This can resolve the immediate feasibility question without model scoring. [INFER]
2. **Use verified supply to design the prospective comparison.** If equal counts still cannot fit, obtain fresh clusters or explicitly preregister a revised design before scoring. Keep the locked requirement to beat both baselines at both caps visible in that decision. [INFER]

## Knowledge updates

Record the conditional sizing as an observation. Keep the search limitation open. This thread has no queued or pending experiment to cancel. E-0022 (the running uniform feasible-allocation trial) addresses candidate reach and is unaffected. [OBS:results_inbox/E-0024/verdict.json] [OBS:research/T13.md]

```claims-jsonl
{"op":"add","id":"C-0095","kind":"observation","title":"Archived variance sets conditional trial size","statement":"For a locked Qwen3-8B comparison at 16,384 tokens using six equally weighted tasks, archived grid-versus-knapsack paired variances imply minimum equal counts of 423 and 221 independent question clusters per task at 5.155 and 5.762 GiB, respectively, or 846 and 442 at twice those variances, for the preregistered four-contrast test of a true two-percentage-point lead.","status":"observed","evidence":[{"type":"experiment","ref":"E-0024"}],"parents":["C-0094"],"predictions":["Recomputing from the audited baseline summary gives a macro standard error of at most 0.514634 percentage points at each reported scenario minimum, and a larger standard error with one fewer question cluster per task."],"falsified_by":"An independent calculation using all twelve fingerprinted task-cap variances and the locked one-sided normal quantiles yields a different minimum integer count in any of the four cap-by-variance scenarios.","source":"A"}
```

~~~brief
**What changed.** An audited calculation sized the future comparison and identified `json_kv` as the first task to check for enough fresh questions.

**Question.** How many independent questions per task would give a future method at least 80% planned joint power to show an advantage over grid and knapsack at both memory caps, assuming a true lead of two percentage points in all four comparisons?

**Result.** E-0024 (sample-size planning for a locked comparison) found that the stricter cap, 5.155 gibibytes, needs 423 clusters per task at the measured variance or 846 at twice that variance. The earlier `json_kv` inventory contains only 373 clusters, even before later uses are removed.

**Why we think so.** The audited calculation reused 100 paired clusters per task across six tasks and one greedy run per baseline. Independent recomputation matched the audit.

**What would prove it wrong.** Different minimum counts from the same archived variances and decision rule would overturn the calculation. A future method with different paired variability would need its own sizing.

**Disagreements.** None identified in this solo analysis.

**Next.** We do not know yet how many clusters remain eligible. Reconcile the reserved item list with later uses, starting with `json_kv`. The check requires zero graphics processing unit hours.
~~~

~~~research-md
# Fixed-cost joint compression search

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether the search misses useful allocations, whether changing calibration documents changes its choice, or whether a reproducible calibration preference favors an allocation that scores worse on fresh tasks. The search jointly chooses weight precision, key and value cache precision and grouping, and channel pruning. The goal is to beat intact grid and knapsack under the same hard memory cap.

## What is established

E-0021 (audited hard-cap grid replay) identified the winners of one 520-configuration Qwen3-8B grid at 16,384 tokens. The runner-ups use 46,661,632 fewer bytes at 5.155 gibibytes and 16,850,848 fewer bytes at 5.762 gibibytes than their respective winners. Their downstream scores remain unknown.

E-0023 (audited intact-baseline comparison) supports C-0088 (unresolved grid-versus-knapsack ordering). On 100 paired question clusters per task across six tasks and one greedy run per allocation, grid minus knapsack averaged −0.33 percentage points at 5.155 gibibytes and +0.50 percentage points at 5.762 gibibytes. Both intervals included zero.

E-0024 (audited sample-size planning) supports C-0095 (conditional trial size from archived variance). Using the paired variability from E-0023, the planned comparison needs 423 and 221 independent clusters per task at the two caps, respectively, to detect a true two-percentage-point lead over both baselines with at least 80% planned joint power. Doubling the paired variance raises those counts to 846 and 442. Each calculation conditions on fixed allocations and assumes a normal approximation for the six-task average.

## Current hypotheses

The three explanations remain open. A proposal-coverage test would vary candidate generation while holding the selection rule and number of complete calibration evaluations fixed. Calibration instability would require disjoint calibration draws to change the selected allocation with a meaningful downstream difference. An objective failure would require a reproducible calibration preference for a choice that scores materially worse on fresh tasks.

C-0032 (calibration draw changes paired advantage) is hypothesized and belongs to another thread. E-0022 (running uniform feasible-allocation trial) tests whether its sampling distribution reaches competitive allocations. We do not know yet whether it does. The cheapest check is its audited result when available.

## Tried and dropped

Earlier work closed uncertainty-band tiebreaking and a held-out calibration winner’s-curse test. A draft runner-up trial was withdrawn because two pairs could show a reversal but could not identify its cause. The archive inventory of cross-cap compatibility and the counts of stored answer failure types remain supporting tasks.

## Open questions and next step

We do not know yet how many independent clusters remain eligible for a new comparison. The earlier `json_kv` inventory had 373 clusters, below the stricter cap’s measured-variance requirement of 423 per task. Check the reserved item list against all later uses before locking the trial. Then verify whether the variance of the future method against each rival fits either planning scenario. The other caps and the historical panel still require their own comparison evidence.
~~~

```threads
threads:
  - problem: C-0094
    key_hypothesis: null
    key_solution: null
    why: "The sizing diagnostic establishes how to plan a future test while leaving proposal coverage, calibration repeatability and objective quality open."
```

P can turn the archived sizing into a feasible prospective design by checking independent-item supply first. The audited calculation succeeded, so redesigning or rerunning E-0024 would add little information. [INFER]

```vote
next: P
focus: [C-0094]
reason: "For C-0094, the question of what limits fixed-cost joint compression search, verify the fresh question supply and use it to design a locked comparison that can distinguish a search limitation."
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