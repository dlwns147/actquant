Sanity test 3 now passes. When the knapsack configuration at 5.155 GiB is replayed through the online-AWQ (activation-aware weight quantization) build, all 20 archived items match the stored run token for token. That online-AWQ build is the path that originally wrote the archive. That check made attempt 1 stop. The next steps are now running as a detached chain:

1. Panel prep (CPU job 1711637, running).
2. One pilot draw per budget, seed 9001.
3. Smoke test.
4. 4-run timing pilot on A100s.

No main-sample scoring has happened yet, and `lock.json` has not been written.

- **Replay result:** prompt hash, token count and output text match on all 20 items. Mean score is 0.750. Logs are in `results/replay_awq/` and `results/jobs/20261203-190214_92e80f_cpu_job.log`.
- **Cost:** 0.61 GPU-hours measured in this attempt, about 1.66 including attempt 1. The cap is 64.
- **Next call:** compute the cost projection, choose (n, m) from the ladder, write `lock.json`, and launch the main runs.

```exec-report
status: running
gpu_h_used: 0.61
results_dir: experiments/E-0013/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Reused attempt-1 results/frame (job 1701990, rc 0) and results/fresh (job 1701973, rc 0) instead of rerunning them."
  - "All arms are scored with e0013_score2.py --w_method awq --seed 0 (online AWQ per configuration, the path correlation.py used to write the archive) instead of the AWQ-table path; with it the 20-item token-for-token replay passed."
  - "Carried over from attempt 1: the sampler is a floor-DP superset sampler with exact-byte rejection (same uniform target), and the canonical map is the identity."
  - "Pilot draws use pilot seed 9001 at both budgets (one draw each), excluded from counts."
changed_files_outside_experiment:
  - "search/tests/rloop/e0013_score2.py (new file)"
  - "search/tests/rloop/e0013_mkcfgs.py (new file, builds config lists from knapsack rows and draw files)"
summary: "Sanity test 3 passed (20/20 archived items token-identical via online AWQ, SLURM 1711331, 0.61 GPU-h); panel prep, pilot draws, smoke test and 4-run timing pilot launched as a detached chain; no main-sample scoring or lock yet."
```

~~~brief
**What changed.** The check that stopped E-0013 last time now passes. E-0013 compares uniformly random compression configurations with the knapsack baseline on fresh items. The check replays the knapsack configuration at 5.155 GiB on 20 archived items. When the model is built by running AWQ (activation-aware weight quantization) fresh for that configuration, which is how the archive was produced, all 20 items match the stored outputs. Prompt, number of generated tokens and output text are all identical.
**What was run.** One A100 job rebuilt the knapsack model at 5.155 GiB with fresh AWQ and generated answers for 20 archived items across the six tasks: 4 json_kv, 4 kilt_nq, and 3 each of kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150. It then compared each output with the stored run token by token. These steps were then started and are still running:
- building the frozen panel of fresh items;
- one pilot random configuration per budget;
- the 1-item-per-task smoke test;
- a 4-run timing pilot (the knapsack and one pilot draw at each budget, 10 items per task).
**Result.** The replay matched on 20 of 20 items, and the mean score was 0.750. Neither preregistered measurement exists yet. The first is the largest number of random configurations matching or beating the knapsack at either budget. The second is whether that number reaches the threshold set against the "at most 1% winners" hypothesis.
**Checks.** Three known-answer tests have now passed: sampler uniformity and the memory formula (both from the earlier attempt), and the token-for-token replay (now). The self-comparison and planted-effect tests on real data come after the main runs. One deviation: every configuration is now built with fresh AWQ rather than the precomputed AWQ table, so that the weights match the archive.
**Caveats.** Fresh AWQ adds about 10 minutes of build time per configuration, which the timing pilot will measure. Measured compute so far is 0.61 GPU-hours in this attempt and about 1.66 including the first attempt, against a 64 GPU-hour cap.
~~~