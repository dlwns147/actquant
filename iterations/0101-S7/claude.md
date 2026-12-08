The one-item check for E-0032 is queued on SLURM and hasn't run yet, so there are no measurements. The experiment is not done.

The engine's earlier pre-run failed because `tests/rloop/t17_passage_order.py` didn't exist. I wrote it as a new file in `search/tests/rloop/`. It has never been executed, so its first run is the one-item check.

I started that check detached through the job command as job 1718776, pending behind other jobs. It uses arm s0le, budget 5.155 and seed 95. A foreground submission, job 1718490, had its wrapper killed by the tool timeout, so I cancelled it.

The sanity test, the 32-bundle readability gate and the full run have not started. Once the one-item check finishes, the next step is to check its output against the expected fields.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0032/results
sanity_test_passed: false
infeasible: false
deviations: []
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Wrote the missing t17_passage_order.py entry point and queued the one-item check as SLURM job 1718776; no measurements yet."
```

~~~brief
**What changed.** Nothing new is known about the research question yet. The missing entry-point script was written and the one-item check was submitted.
**What was run.** No experiment has run yet. The one-item check (s0le configuration at the 5.155 budget, seed 95, one document bundle at both lengths, both orders and both label maps) is waiting in the SLURM queue.
**Result.** None yet. All prereg predictions are unmeasured.
**Checks.** The sanity test has not run. The script has never been executed, so it may still fail on its first run.
**Caveats.** The queue is long. The engine's earlier pre-run failed only because the script file did not exist. A cancelled foreground job, 1718490, produced no results.
~~~