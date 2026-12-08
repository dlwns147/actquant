I reused the clean smoke run from the interrupted attempt as the sanity test, and the full E-0014 run has started detached and is still running. No results yet.

- **Why the full run had to be redone:** the earlier attempt's 10,000-replicate run had finished computing, but the engine restarted before it recorded the job. Without that record its results can't be reused, so I started it again through the job command.
- **What was reused:** the 200-replicate smoke run from the earlier attempt. It finished cleanly (exit code 0, complete log), and all its known-answer checks passed (KA1, KA2, KA3 and KA5). KA4 can't be checked because no second FP16 run on the same hardware exists. I copied its record to `results/reused_from_attempt1/`.
- **The full run:** job `20261203-185804_ddabea_cpu_job` (SLURM 1711283), CPU only, writing to `results/full_r1/`. The same run took about 55 minutes last time.
- **Report:** `exec_report.md` holds the interim report.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0014/results
sanity_test_passed: true
infeasible: false
deviations:
  - "No FP16 HELMET-200 run exists; the primary frame uses HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run plus complete LongBench-16K."
  - "Added a HELMET-50 sensitivity frame (complete triples of all three arms, A100), reported separately and not used for metrics.json."
  - "KA4 (second same-hardware FP16 pass) unassessed; only cross-hardware comparison possible."
  - "Rule 6a: 200-replicate smoke run results/smoke_r1 reused from attempts/attempt-1 (job 20261203-062232_35d2ac, rc 0, complete log); full run rerun because its job had no jobs.jsonl record."
changed_files_outside_experiment: []
summary: "Sanity/known-answer checks pass (reused clean smoke run); 10,000-replicate full run started detached as SLURM 1711283 (CPU only)."
```

~~~brief
**What changed.** Nothing new is known yet. The full run of E-0014 (which splits the knapsack's exclusive wins over the s0le allocation by whether the full-precision FP16 model answered the item correctly) has been restarted. The previous attempt was interrupted by an engine restart.
**What was run.** The 200-draw trial run from the interrupted attempt is reused as the check run, because it finished cleanly. It is the corrected version that fixes the four problems the audit raised: answer-level alignment, scoring from raw predictions, job logging, and listing which stored full-label scores exist. The 10,000-draw full run compares the knapsack with s0le at 5.155 and 5.762 GiB, separately for FP16-correct and FP16-wrong items. It is now running on CPU, with no GPUs.
**Result.** None yet. The run took about 55 minutes last time.
**Checks.** Every known-answer test with a defined check passed in the reused trial run. These are the four-item fixtures scored from predictions by the official scorer, the decomposition summing to the official score difference, TREC coarse totals matching after independent rescoring, and the synthetic margin fixture. The same-hardware repeat check could not be run, because no second FP16 run on the same GPU type exists.
**Caveats.** As before, there is no FP16 run on the 200-item HELMET panel. Most HELMET tasks in the main analysis therefore have few or no aligned questions. A separately labelled 50-item HELMET analysis is added as a deviation from the preregistration.
~~~