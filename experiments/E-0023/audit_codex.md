E-0023 (paired scoring of the hard-cap grid against the intact knapsack) passes audit. I recomputed the score differences from the raw paired rows and verified the published interval endpoints against the saved bootstrap draws. Both intervals include zero, so the preregistered decision is to carry both comparator orderings into prospective planning at both caps. [OBS:experiment/results/runs/] [OBS:experiment/results/analysis/bootstrap_draws.npz] [OBS:experiment/prereg.md]

| Repository memory cap | Grid minus knapsack | Two-sided 97.5% interval |
|---|---:|---:|
| 5.155 GiB | −0.33 percentage points | [−2.67, +2.00] percentage points |
| 5.762 GiB | +0.50 percentage points | [−1.17, +2.33] percentage points |

Each estimate weights six tasks equally, with 100 paired question clusters per task and one greedy decoding run per configuration at seed 0. The intervals measure uncertainty from resampling questions under that setup. [OBS:experiment/results/analysis/task_table.csv] [OBS:experiment/results/metrics.json]

### Audit checks

- The preparation log confirms the locked architecture rows, all four repository memory totals within their caps, and exclusion of the reserved clusters. The four raw files have identical task, cluster and prompt-hash records. Successful scheduler logs show one A100-80GB run per arm with the same model, quantization procedure, decoding settings and scorer. The two adopted jobs at 5.762 GiB have commands and hardware in their original logs. [OBS:experiment/results/prep/manifest.json] [OBS:experiment/results/jobs.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/jobs/]
- The scorer uses evaluation mode and disables gradients during generation. It applies each task’s native metric to the generated text and its reference answer. The prep log reports zero shared queries across tasks, so task-stratified cluster resampling preserves the pairing required here. All nine first-token discrepancies are exact ties at the maximum saved logit and can be retained. The report assigns one of those ties to the wrong budget. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_score2.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/evaluator.py] [OBS:experiment/results/analysis/first_token_ties.json]
- The one-question smoke test passed with the expected 5,533,326,336-byte architecture. The first synthetic-test job failed while serializing a Boolean. The successful retry and the later analysis log each record all three known-answer checks passing. [OBS:experiment/results/smoke/smoke_check.json] [OBS:experiment/audit_feedback.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/jobs/]
- Both figures match the task means and paired differences. The difference plot uses a zero reference line in each panel and the native-score bars start at zero. The executor reports zero source changes outside the experiment, and the visible scorer’s hash matches the preparation manifest. That hash check covers the scorer, while the broader scope statement comes from the executor. [OBS:experiment/results/figures.yaml] [OBS:experiment/code/analyze.py] [OBS:experiment/exec_report.md]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The compute table at experiment/exec_report.md:96–110 lists approximately 4.99 GPU-hours, while experiment/results/jobs.jsonl totals approximately 5.39 GPU-hours when the adopted first smoke submission is included. Its original job log is absent and the executor reports cancellation before allocation, so the adopted elapsed-time entry does not establish GPU use. Reconcile the two totals in the report. Both are below the 8 GPU-hour limit."
  - "The adopted grid89 and knap13 records at experiment/results/jobs.jsonl:9–10 omit structured job-time fingerprints. The original scheduler logs identify the commands, hardware and completed arms, and the raw rows match the registered panel and expected memory totals. Record the structured provenance gap alongside the result."
  - "The breakdown at experiment/exec_report.md:59 reports four first-token ties at 5.155 GiB and five at 5.762 GiB. The row-level file experiment/results/analysis/first_token_ties.json records five and four, respectively. Correct the breakdown. All nine generated tokens had a maximum logit, so no score changes."
  - "The synthetic one-score increment check at experiment/code/analyze.py:49–52 calculates the macro inline instead of calling the production macro function. The independent raw-row calculation reproduces both production point estimates. A future sanity test should call the production function directly."
prereg_deviations:
  - "The automatic one-item launch tried to execute prose from experiment/prereg.md and exited with code 127. The actual preregistered one-item command subsequently passed before the four full runs."
  - "The executor reports cancelling the first pending smoke submission and resubmitting it through the detached driver. The ledger retains an adopted record for the first submission, as described in the compute finding."
  - "All 600 items per arm were rescored. The 60 pilot rows per knapsack arm were used as a reproduction check."
  - "The first known-answer job failed on Boolean serialization. The corrected test passed before the full runs and was repeated in the final analysis."
  - "The analysis produced two-sided marginal 97.5% percentile intervals per cap, as specified in the metrics section, and interpreted the pair under the Bonferroni convention for 95% joint coverage."
  - "The report omits the historical-output inventory described in the design and marked optional in the input list. Historical replay feasibility remains unverified, and the omission does not affect either six-task comparison."
  - "The analysis exported an additional macro point-estimate metric and per-cluster records. The tie check and one sanity invocation were performed locally, and the known-answer test also has a successful scheduled run."
```