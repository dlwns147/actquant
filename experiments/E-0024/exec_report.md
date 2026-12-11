# E-0024 — exec report (size a locked comparison at the two target caps)

The CPU-only calculation ran, with no GPU and no new model outputs. It took the per-task paired score variability measured in E-0023 (intact hard-cap grid vs intact knapsack on Qwen3-8B, 16,384 tokens, six fresh tasks, 100 paired questions per task, one greedy run per arm). From that variability it computed how many independent question clusters per task a future four-contrast comparison would need to detect a true 2-percentage-point lead. Both checks passed: the known-answer test and the source-summary validation. The answer is 423 clusters per task at 5.155 GiB and 221 at 5.762 GiB under the measured variance. With doubled variance it is 846 and 442.

## Question
Under the measured paired variance and a doubled-variance scenario, how many paired clusters per task would a future trial need to detect a true 2 pp lead at both caps (5.155 and 5.762 GiB) against both intact baselines (grid and knapsack)? That makes four one-sided contrasts.

## What was run
- `code/size.py` reads `E-0023/results/analysis/summary.json`. That file is the audited grid-vs-knapsack paired comparison, with 12 task-cap rows and `paired_sd` in 0–1 score units. The script validates the file, runs the planted known-answer checks and converts SDs to percentage points (pp). It then computes
  SE_b(n) = sqrt(sum_t s_bt^2 / (36 n)) and the smallest integer n with 2 / SE_b(n) >= z_0.9875 + z_0.95 (= 2.2414 + 1.6449). That condition is SE <= 0.5146 pp. Familywise one-sided alpha is 0.05, split over 4 contrasts, with miss probability 0.05 per contrast (union bound: at least 80% joint power).
- Variance scenarios: the measured s^2 and 2·s^2. The archived grid-vs-knapsack variance at each cap is the planning reference for all four future contrasts (method vs grid and method vs knapsack at each cap).
- Command, from the repository root:
  `/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0024 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0024/code/size.py"`
- Environment: SLURM CPU partition cpu-max10, python3 standard library (`statistics.NormalDist`) and matplotlib for the figure. GPU-hours: 0.

## Checks
- One-item prerun: rc 0. The first row was budget 5.155, json_kv, n_pairs 100, paired_sd 0.1 (`results/jobs/20261204-073433_405f0f_one_item.log`).
- Known-answer test (`results/sizing.json` → `known_answer`): passed. It confirmed four things: 6 tasks × SD 24 pp × 96 clusters gives SE = 1 pp; doubling the variances doubles the exact n; a duplicated task-cap entry is rejected; a missing one is rejected.
- Validation (`results/sizing.json` → `validation`): passed. It found 12 rows, all six tasks at both caps with no duplicates, n_pairs = 100 everywhere and finite non-negative SDs. paired_sd² matches `covariance.task_paired_var` exactly. Rejected pairs are empty. The E-0023 known-answer test had passed. The bootstrap scheme records "0 shared queries across tasks", so clusters are independent across tasks.

## Results
Per-task paired SD in pp, 100 pairs, one greedy run per arm (`results/per_task_sd.csv`):

| task | 5.155 GiB | 5.762 GiB |
|---|---|---|
| json_kv | 10.00 | 0.00 |
| kilt_nq | 28.43 | 28.43 |
| kilt_triviaqa | 24.54 | 22.27 |
| kilt_hotpotqa | 30.13 | 17.38 |
| icl_banking77 | 28.36 | 20.00 |
| icl_clinic150 | 28.43 | 10.00 |

Sizing (`results/sizing.json` → `per_cap`; also `results/metrics.json`):

| cap | sum of variances (pp²) | macro SE at 100/task, measured (pp) | macro SE at 100/task, doubled (pp) | required n/task, measured | required n/task, doubled |
|---|---|---|---|---|---|
| 5.155 GiB | 4030.3 | 1.058 | 1.496 | 423 (exact 422.71) | 846 (exact 845.41) |
| 5.762 GiB | 2106.1 | 0.765 | 1.082 | 221 (exact 220.89) | 442 (exact 441.78) |

Largest recommended count across caps: 423 clusters per task (measured) and 846 (doubled), both set by 5.155 GiB. The prereg made no numeric prediction; it says the doubled-variance count is about twice the measured one, and the exact ratio is 2.00. All other caps (4.548, 4.750, 4.953, 5.357, 5.559/5.560, 5.964, 6.165/6.166, 6.368) and the historical eight-family panel are unestimated.

Figure: `results/figures/sizing.png` (listed in `results/figures.yaml`).

## Deviations
- The first submission (SLURM job 1715579, log `results/jobs/20261204-073811_4740c3_cpu_job.log`) finished and wrote its outputs. However, my tool call timed out while the job wrapper was still waiting, so at first that run had no row in `results/jobs.jsonl`. The engine later adopted it (row `20261204-073811_4740c3_cpu_job`, rc 0). That row books 0.185 GPU-h because it assumes 1 GPU, but the job ran on a CPU-only partition (`--gpus 0`), so no GPU was actually used. I reran the same deterministic command once in the foreground (`results/jobs/20261204-074023_*`, recorded in `jobs.jsonl`). The current result files come from that rerun and have the same values.
- The prereg's Size line says SDs range "from 0 to 30.2 pp". The measured maximum is 30.13 pp (kilt_hotpotqa, 5.155 GiB).
- This report does not check the counts against supply, because the prereg names no fresh-item manifest as an input.

## Changed files outside the experiment
- `/login2-data/leesangjun/SJ/actquant/search/PROJECT.md`: one dated pointer line, as the standing operations directive requires.
