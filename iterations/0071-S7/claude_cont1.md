I ran E-0024, a CPU-only sizing calculation with no GPU work. It works out how many paired questions per task a future four-contrast comparison would need to detect a true 2-percentage-point lead. It needs **423 per task at the 5.155 GiB cap and 221 at the 5.762 GiB cap**, and 846 and 442 if the variance doubles. The known-answer test, the input validation and the engine's file precheck all passed.

The full report is in `experiments/E-0024/exec_report.md`. In this follow-up call I only checked the job records, ran the precheck, and corrected one deviation note in the report.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0024/results
sanity_test_passed: true
infeasible: false
deviations:
  - "The first CPU job (SLURM 1715579) timed out on the wrapper side. It was rerun once in the foreground through the job command (SLURM 1715583, rc 0), and the result files come from that rerun with the same values. The engine later adopted the first job and booked 0.185 GPU-h because it assumes 1 GPU, but both jobs ran on the CPU-only partition."
  - "The prereg says per-task SDs go up to 30.2 pp. The measured maximum is 30.13 pp (kilt_hotpotqa at 5.155 GiB)."
  - "The counts are not checked against the supply of fresh questions, because the prereg names no manifest for it."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Using the per-task paired SDs from E-0023, a 2 pp lead with a familywise one-sided alpha of 0.05 over 4 contrasts and at least 80% joint power needs 423 clusters/task at 5.155 GiB and 221 at 5.762 GiB (measured variance), or 846 and 442 (doubled variance). Known-answer test and precheck passed."
```

~~~brief
**What changed.** We now have a planned sample size. Detecting a true 2-percentage-point lead at both memory caps needs 423 independent questions per task at 5.155 GiB and 221 at 5.762 GiB, using the measured variance. If the variance is twice as large, it needs 846 and 442.

**What was run.** A CPU-only calculation with no new model outputs. It took the per-task paired score spread from E-0023 (intact hard-cap grid against intact knapsack, Qwen3-8B, 16,384-token context, six tasks, 100 paired questions per task, one greedy run per arm). It then computed how many questions per task a future comparison needs. That comparison has four one-sided contrasts: the new method against both baselines at both caps. The settings were a familywise error rate of 5% and at least 80% joint power.

**Result.** At 100 questions per task, the macro-average standard error is 1.058 percentage points at 5.155 GiB and 0.765 at 5.762 GiB. The target is 0.515 or less. The required counts are 423 and 221 questions per task under the measured variance, and 846 and 442 under doubled variance. The 5.155 GiB cap sets the overall requirement. The prereg made no numeric prediction. It expected the doubled-variance count to be about twice the measured one, and the observed ratio is exactly 2.00.

**Checks.** The known-answer test passed: a planted case gives a standard error of 1 point, doubling the variance doubles the count, and duplicate or missing task-cap entries are rejected. Input validation passed: 12 rows, 100 pairs each, consistent with E-0023's variances. The engine's file precheck passed. Deviations: one job was resubmitted after a wrapper timeout and gave identical values; the job record books 0.185 GPU-hours for that first job, but it ran on a CPU-only partition.

**Caveats.** The variance comes from a single greedy run per arm on 100 questions per task, and it compares the two baselines with each other rather than the new method. Other caps and the older eight-family panel are not estimated. Whether enough fresh questions exist for these counts was not checked.
~~~