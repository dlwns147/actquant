I ran E-0024, a CPU-only sizing calculation (no new model outputs), and both checks passed. A future comparison would need 423 independent questions per task at 5.155 GiB and 221 at 5.762 GiB under the measured variance, or 846 and 442 if the variance doubles.

One process problem: the first SLURM submission finished, but my tool call timed out while waiting, so it never got a compute record. I reran the same deterministic script once and it was recorded. The engine's file check passes. Full details are in `experiments/E-0024/exec_report.md`; results are in `results/sizing.json`, `results/per_task_sd.csv`, `results/metrics.json` and `results/figures/sizing.png`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0024/results
sanity_test_passed: true
infeasible: false
deviations: ["First SLURM submission (job 1715579) finished but its wrapper was killed by a tool timeout, so it has no jobs.jsonl row; reran the same deterministic command once in the foreground (recorded) and the outputs come from the rerun", "Prereg Size line says max SD 30.2 pp; measured max is 30.13 pp (kilt_hotpotqa, 5.155 GiB)", "Counts not checked against item supply because the prereg names no fresh-item manifest as an input"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line, per standing directive)"]
summary: "Using E-0023 paired SDs (6 tasks x 100 pairs, one greedy run per arm), a 2-pp lead across 4 one-sided contrasts (familywise alpha 0.05, 80% joint power) needs 423/221 clusters per task at 5.155/5.762 GiB with measured variance and 846/442 with doubled variance; macro SE at 100 per task is 1.058/0.765 pp; known-answer and validation checks passed."
```

~~~brief
**What changed.** We now have planning numbers: a future comparison needs 423 independent questions per task at the 5.155 GiB cap and 221 at the 5.762 GiB cap, or 846 and 442 if the variance is twice what was measured.
**What was run.** A calculation on the CPU only, with no new model runs. It used the per-task variability of the paired score differences from E-0023 (intact grid search versus intact knapsack on Qwen3-8B at 16,384 tokens, six fresh tasks, 100 paired questions per task, one greedy run per method). From that it computed the smallest equal number of questions per task so that four one-sided comparisons (new method versus grid and versus knapsack, at each of the two caps) detect a true 2-percentage-point lead. The settings were an overall false-positive rate of 5% and at least 80% chance that all four comparisons succeed.
**Result.** Per-task standard deviations ranged from 0 to 30.13 percentage points. The standard error of the six-task average at 100 questions per task was 1.058 points at 5.155 GiB and 0.765 at 5.762 GiB; the plan needs it at or below 0.515. Required questions per task: 423 and 221 with measured variance, 846 and 442 with doubled variance. The largest count overall is 423 (measured) or 846 (doubled), both set by the 5.155 GiB cap. The preregistration expected doubled variance to need about twice as many questions; the ratio is exactly 2.00. All other caps are not estimated.
**Checks.** The known-answer test passed: six tasks with a standard deviation of 24 points and 96 questions each give a standard error of exactly 1 point, and duplicate or missing task-cap entries are rejected. The source file passed validation: 12 rows, 100 pairs each, values match the stored variances, and no questions are shared across tasks. The first job finished but lost its compute record because my tool call timed out, so I reran the same deterministic job once and it was recorded. The preregistration's stated maximum standard deviation was 30.2 points; the measured maximum is 30.13.
**Caveats.** The variance comes from one grid-versus-knapsack contrast with one greedy run per method. A new method's contrasts may vary differently, and differences between search runs are not included. The calculation assumes the estimates are roughly normal. I did not compare the counts with how many fresh questions exist, because the preregistration names no such inventory as an input.
~~~