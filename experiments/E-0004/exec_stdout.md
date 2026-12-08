I fixed the one blocking issue: the six scheduler logs were on disk all along. The audit just never received them. No experiment was rerun and no reported number changed.

**Cause.** The six `*.log` files named in `results/jobs.jsonl` (the job register) exist in `experiments/E-0004/results/jobs/`. Slurm wrote each one through the `#SBATCH --output=` line in its submission script. When the engine copies an experiment into the audit package, it skips every `*.log` file (`rloop/loop.py:228`, `copy_any`, `ignore_patterns("*.log", ...)`). So only the six `.sbatch` submission scripts reached the auditor [OBS:rloop/loop.py] [OBS:experiments/E-0004/results/jobs/].

**Fix.** I added `code/e0004_verify_job_logs.py`, a CPU-only bookkeeping script that runs in seconds. I ran it once directly, not through the job command, because it is not an analysis and a job run would create a seventh `.log` that the package also drops. It does two things:
- **Audit-visible copies.** It writes `results/jobs/<name>.log.txt` for each register entry. These match the originals exactly, because no line contained `HF_TOKEN`.
- **Register check.** It writes `results/jobs/log_register_check.json`, which records each log's sha256 and checks that:
  - each script's `--output=` path is the register's log file;
  - each script's command matches the register's `cmd`;
  - each log repeats that command;
  - each log's container name contains the register's Slurm job ID, at both the start and the end of the log;
  - each log's timing markers (`__RLOOP_T1 − __RLOOP_T0`) equal the register's seconds;
  - each output directory exists.
  
  For the four fix-round runs it also checks that the manifest printed in the log matches the output path, the results `log.txt` and `run_manifest.json`.

All six entries pass. The register's Slurm job IDs 1700943, 1701004, 1701121, 1701206, 1701280 and 1701430 match the IDs in the logs, and every elapsed time matches the register [OBS:experiments/E-0004/results/jobs/log_register_check.json].

`slurm_job_id` is null in `run_manifest.json` because the analysis runs inside a docker container started by `cpu_job.sh`, and Slurm's job ID is not passed into it. The scheduler log is what links them: it holds both the job ID and the identical manifest line [OBS:experiments/E-0004/results/jobs/20261203-034046_e8bda6_cpu_job.log].

**Non-blocking findings.** I fixed these in `exec_report.md` without rerunning anything:
- **Missing diagnostics.** The registered per-family table and per-task interval-width ratios were never produced. I listed this as deviation 7.
- **Ten-budget inventory precision.** It actually used 1 seed × 2,000 draws, not the registered schedule, and a code comment wrongly says 10,000. I labelled it as deviation 8.
- **Outside-file and deviation lists.** The previous machine-readable report claimed no deviations and no outside changes. It now lists the deviations and names the one outside file: `search/tests/rloop/e0004_cluster_boot.py`, which I created where the prereg directs new analysis code. Its executed version matches `code/e0004_cluster_boot.py`; an earlier version ran only in the `fix1_smoke` test run.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0004/results
sanity_test_passed: true
deviations:
  - "No gold-answer log-probability audit, because stored logits do not cover the discordant knapsack/s0le pairs; the prereg allows verified scored pairs to stand without logits."
  - "Eight HELMET tasks rely on the E-0001 prompt-hash question map, because their rows store no source id or gold field to cross-check it."
  - "Bootstrap draws are shared across the four budgets, and within-task prompt clustering is represented by the archive's deduplicated prompt rows; the exact archive replay is reported separately and matches."
  - "Per-family diagnostic table and per-task interval-width ratios were not produced; diagnostics are task-level only."
  - "The ten-budget per-task inventory uses one seed and 2,000 row-bootstrap draws, not the registered 3 x 10,000 schedule; it is auxiliary and not used for any decision."
  - "An extra separate-benchmark-frame sensitivity and a redundant final CPU run were added."
  - "The job-log verification script was run locally, not through the job command, because it is bookkeeping and a job log would again be dropped from the audit package."
changed_files_outside_experiment:
  - "SJ/actquant/search/tests/rloop/e0004_cluster_boot.py (created at the prereg-designated location; executed version identical to experiments/E-0004/code/e0004_cluster_boot.py)"
summary: "Audit fix: all six job logs named in jobs.jsonl exist on disk but were dropped from the audit package by the engine's *.log copy filter; .log.txt copies and a per-entry register check (all six pass) were added; no results changed."
```

~~~brief
**What changed.** The six job logs for E-0004 (resampling repeated evaluation questions together in the archived knapsack-versus-s0le comparison) were never actually missing. The audit package drops every file ending in `.log`, so the auditor could not see them. Each log now also has an audit-visible text copy, and all six match their job-register entries.

**What was run.** No experiment was rerun. A short CPU-only bookkeeping script copied each log to a `.log.txt` file and checked each register entry against its log and submission script. It checked the command, the output path, the Slurm job ID, the elapsed seconds, and, for the four later runs, the script fingerprint and output manifest.

**Result.** All six entries pass (Slurm jobs 1700943, 1701004, 1701121, 1701206, 1701280 and 1701430). The results are unchanged. At 5.155 GiB of memory, the 95% interval's lower end is +0.054 macro-score points with questions resampled together. At 5.762 GiB it is +0.392 points (3 bootstrap seeds × 10,000 draws). The prereg predicted that the 5.155 GiB interval would include zero.

**Checks.** The known-answer tests and the exact replay of the archived intervals passed in the earlier run and were not affected. The report now also lists every departure from the prereg. These include the missing per-family diagnostic table and the lower-precision ten-budget per-task intervals (one seed, 2,000 draws). It also names the one analysis script created outside the experiment folder, where the prereg asked for it.

**Caveats.** The verification script was run directly, not through the measured job command, because it is bookkeeping rather than analysis. The engine's habit of dropping `.log` files from audit packages will hit every other experiment too; fixing it is an engine change outside this experiment. The 5.155 GiB lower end is small (about +0.05 points, with a simulation error of about ±0.01).
~~~