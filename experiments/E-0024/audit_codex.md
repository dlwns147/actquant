E-0024 (sample-size planning for a locked compression comparison) passes for its conditional sizing result. I checked the calculation against E-0023 (the audited comparison of intact grid search and knapsack), verified the known-answer test in the job logs, and reconciled the report, metrics, and figure. A future trial’s feasibility remains open until a fresh-item manifest verifies the supply of independent question clusters. [OBS:experiment/prereg.md] [OBS:experiment/results/sizing.json] [OBS:experiment/results/jobs.jsonl]

## Numerical audit

The source summary records six tasks at each cap, with 100 paired questions per task, one greedy run per baseline, and zero shared queries across tasks. Its SHA-256 fingerprint matches the one recorded for the production rerun. I summed the task variances and divided by \(36n\) to recover the variance of the equally weighted task average. The preregistered normal approximation gives a standard-error ceiling of 0.514634 percentage points for a true two-percentage-point lead in all four contrasts, with a one-sided familywise error rate of 5% and at least 80% joint power under the planning assumptions. Each reported count meets the ceiling, and one fewer cluster per task exceeds it. [OBS:experiment/prereg.md] [OBS:experiment/results/per_task_sd.csv] [OBS:experiment/results/sizing.json] [OBS:experiment/results/jobs.jsonl] [INFER]

| Memory cap | Standard error at 100 clusters per task, measured / doubled (percentage points) | Minimum clusters per task, measured / doubled |
|---|---:|---:|
| 5.155 GiB | 1.058 / 1.496 | 423 / 846 |
| 5.762 GiB | 0.765 / 1.082 | 221 / 442 |

The known-answer case gives exactly one percentage point of standard error because \(6 \times 24^2 /(36 \times 96)=1\). Both production logs record a pass for the planted checks and report identical counts. All three jobs have matching records and logs in the original experiment directory. The figure uses the same task deviations and counts as the metrics, with zero-based bar axes and the archived 100-cluster reference line. The sizing run reused a single audited input and performed no model fitting, tuning, or new scoring. The executor disclosed the dated pointer added to the project log. [OBS:experiment/code/size.py] [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/metrics.json] [OBS:experiment/results/figures/sizing.png] [OBS:experiment/exec_report.md]

The earlier inventory lists 373 fresh clusters for `json_kv`, below even the 423-cluster requirement at 5.155 GiB under measured variance. That inventory is a concrete reason to check `json_kv` first against a current manifest. Variance for a future method against either baseline also remains unknown. The two scenarios quantify how the required count changes under the preregistered assumptions. [OBS:process/directives.md] [OBS:experiment/prereg.md] [INFER]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The smoke-test and production logs are present in the original experiment directory and missing from the audit snapshot. Include the logs in future snapshots so the audit can be reproduced from the copied artifacts. [OBS:experiment/results/jobs.jsonl]"
  - "The initial production job was adopted after a wrapper timeout and was charged 0.184733 GPU-hours despite its CPU-only submission. Both production logs report identical results. Correct the adopted job's budget entry. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/jobs/20261204-073811_4740c3_cpu_job.sbatch]"
  - "The validation code skips the variance consistency check for a cap absent from the covariance table and divides by zero if all six task variances at a cap are zero. The fingerprinted input contains both covariance entries and positive variance totals at both caps. Require covariance entries for every expected task and cap, and handle zero total variance explicitly before reusing the script. [OBS:experiment/code/size.py:21] [OBS:experiment/code/size.py:58] [OBS:experiment/results/sizing.json]"
prereg_deviations:
  - "The one-item check reserved an NVIDIA L40S GPU for one second under the engine's default submission, even though the check only read JSON and the preregistration specified zero GPU-hours. The production rerun used zero GPUs. Submit future CPU-only smoke tests without a GPU reservation. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/prereg.md:43]"
  - "The executor resubmitted the deterministic CPU calculation after the first wrapper timed out. The recorded rerun took 447 seconds including wrapper time and reproduced all reported sizing values. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/exec_report.md]"
  - "The preregistration's planning description gave 30.2 percentage points as the maximum paired standard deviation. The archived maximum is 30.134 percentage points, and the calculation used the archived value. [OBS:experiment/prereg.md:9] [OBS:experiment/results/per_task_sd.csv]"
  - "The report leaves the preregistered fresh-item feasibility decision open because the run supplied no current verified manifest. Compare the required count with eligible independent clusters in each task before assigning a feasibility outcome. [OBS:experiment/prereg.md:33] [OBS:experiment/exec_report.md]"
```