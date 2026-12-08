E-0013 is running again: the pilot chain is relaunched and detached, and the engine will call me back when it finishes. Nothing has been scored on the fresh panel yet. What the engine restart killed was a CPU-only panel-prep step. The GPU checks finished before the restart and their results are reused.

- **What's reused:** the archived-replay check (20 of 20 items matched token for token in attempt 2), the frozen sampling frame and fresh cluster keys from attempt 1, and the earlier jobs' records (1.19 GPU-hours measured), which go into the spend tracking.
- **What I changed:** panel prep now runs as six per-task CPU jobs plus a merge step, instead of one job of more than 4 hours. I haven't confirmed that the merged panel is identical to a single all-task run, because that run never finished. I also cancelled a leftover prep job from attempt 2 (SLURM 1711637) that was writing to the same folder.
- **What's next:** the chain runs the per-task prep and pilot draws (SLURM jobs 1712103–1712109, all started), then the merge, a one-item-per-task smoke test, and a timing pilot with four configurations at 10 items per task. After the timing pilot I'll choose the panel size, write `lock.json` and start the main runs.

The full report is in `experiments/E-0013/exec_report.md`.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0013/results
sanity_test_passed: false
infeasible: false
deviations:
  - "Reused finished results from earlier attempts: results/frame and results/fresh (attempt 1, jobs 1701990 and 1701973, rc 0) and results/replay_awq (attempt 2, job 1711331, rc 0, sanity test 3 passed 20/20); prior job records copied to results/prior_attempts_jobs.jsonl (1.19 GPU-h) for spend tracking."
  - "Panel prep split into six per-task CPU jobs (new --tasks option in e0013_prep.py, per-task logic unchanged) plus e0013_prep_merge.py, instead of one job taking more than 4 h; intended output is the same as a single all-task run but has not been checked by comparison."
  - "All arms scored with online AWQ (e0013_score2.py --w_method awq --seed 0), the archive's weight path, as established by attempt 2's passing replay."
  - "Carried over from attempt 1: floor-DP superset sampler with exact-byte rejection (same uniform target) and identity canonical map."
changed_files_outside_experiment:
  - "search/tests/rloop/e0013_prep.py (added --tasks option)"
  - "search/tests/rloop/e0013_prep_merge.py (new)"
summary: "Attempt 3: relaunched the pilot chain after the engine restart (six parallel per-task panel-prep CPU jobs plus pilot draws, then merge, smoke test and 4-run A100 timing pilot); sanity tests 1 and 3 passed in earlier attempts; no main-sample scoring yet."
```

~~~brief
**What changed.** There are no new measurements. An engine restart had killed E-0013's preparation step, the CPU-only step that builds the fresh item panel and comes before any GPU scoring of the experiment's configurations. That step has now been restarted. E-0013 compares uniformly random memory-feasible compression configurations of Qwen3-8B against the knapsack baseline.
**What was run.** The panel is now prepared as six CPU jobs, one per task, instead of one job of more than 4 hours. Alongside them, one random "pilot" configuration is drawn per memory budget; pilot draws are not counted. After that, a chain of jobs runs automatically. It first runs a one-item-per-task smoke test of the knapsack on one A100 GPU. Then it runs a timing pilot: four configurations (the knapsack and one pilot draw at each of 5.155 and 5.762 GiB) on 10 items per task. The pilot timings decide how many configurations and items the main run can afford within the 56 GPU-hour projection cap.
**Result.** None yet for either preregistered measurement: the largest number of random configurations matching or beating the knapsack at either budget, and whether that number reaches the "more than 1% winners" threshold.
**Checks.** Two sanity tests passed in earlier attempts, and their outputs are reused rather than rerun. One is the sampler uniformity test on a toy space. The other is the token-for-token replay of the archived knapsack run on 20 items, which matched on all 20. Total compute so far is 1.19 GPU-hours, all from earlier attempts. Two other tests (self-comparison and a planted effect) belong to the analysis stage and have not run yet.
**Caveats.** Splitting panel preparation into per-task jobs should give exactly the same panel as a single run, but this has not been checked by comparison. A leftover preparation job from the earlier attempt was cancelled so that it could not overwrite the new panel files.
~~~