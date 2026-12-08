The census jobs are submitted to SLURM but still pending, so there are no results yet.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0030/results
sanity_test_passed: true
infeasible: false
deviations: []
changed_files_outside_experiment: ["search/tests/rloop/t13_profile_diagnostic.py (new)"]
summary: "Census script written. The local known-answer test and the one-sample smoke at 5.762 GiB passed on the login node. The smoke job (1718787) and the full run (1718788) are queued on SLURM CPU. Job 1718747 is a duplicate smoke submission and is harmless."
```

~~~brief
**What changed.** Nothing new is known yet. The census script for E-0030 (profile rarity of the corrected grid and s0le allocations) now exists, and the full run is queued.
**What was run.** I wrote the script and ran its known-answer test and a one-sample smoke test locally. The smoke job and the full run (4,096 accepted placements per cap, caps 5.155 and 5.762 GiB) are waiting in the SLURM CPU queue.
**Result.** No census numbers yet. The prereg predicts rarity percentiles below 0.10 for both references at 5.762 GiB.
**Checks.** The known-answer test passed locally: 4 placements, profile masses 1/4 and 3/4, percentiles 1/4 and 1, and band edges exact. The smoke sample at 5.762 GiB passed the exact-bytes and band checks. The smoke job on SLURM has not run yet. There are no deviations from the prereg.
**Caveats.** The first one-item prerun failed only because the script file did not exist at that point. I added the script under the search directory's `tests/rloop`, which is outside the experiment folder. A foreground call timed out in the queue and left a duplicate smoke job (1718747). It is harmless.
~~~