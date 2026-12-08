I made no new code changes in this round. The crash in the log was already fixed before the real analysis ran, so there was nothing to rerun.

- **What crashed:** my first known-answer job (`20261204-043815_8f182d_known_answer`, exit code 1). It wrote numpy booleans into `known_answer.json`, which gave `TypeError: Object of type bool is not JSON serializable`. It crashed before any results existed.
- **Fix:** the booleans are now wrapped in `bool(...)` (`code/analyze.py` lines 49–57). I had already made this change earlier.
- **Rerun and status:** the known-answer test passed through the job command (`..._known_answer2`, exit code 0), and the real analysis ran after it (`..._analyze`, exit code 0). The precheck also passes. The results are unchanged: the 97.5% intervals for grid minus knapsack still include zero at both caps (5.155 GiB: −0.33 pp; 5.762 GiB: +0.50 pp).
- **Report:** I added a note about the crashed job row and its fix to `exec_report.md`.

```exec-report
status: done
gpu_h_used: 4.99
results_dir: experiments/E-0023/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Engine one-item prerun failed (rc 127, it ran the prose description as a command); the prereg's one-item command was then run as written and passed."
  - "A first foreground smoke submission (SLURM 1714993) was cancelled while still pending, before it used compute; it was resubmitted through the detached driver."
  - "E-0013 pilot rows were not reused; all 600 items were rescored for all four arms, and the pilot rows served as a reproducibility check (60/60 exact matches per knapsack arm)."
  - "Intervals: two-sided marginal 97.5% percentile intervals per budget (Bonferroni-simultaneous 95% across the two budgets)."
  - "The 9 first-token/argmax mismatches were investigated and are all exact bf16 logit ties (results/analysis/first_token_ties.json); the rows were kept."
  - "The first known-answer job crashed (numpy bool not JSON serializable, rc 1); fixed with bool() wrappers before the real analysis and rerun (rc 0). No results were affected and nothing else was rerun."
changed_files_outside_experiment: []
summary: "Crash (numpy bool in JSON) was in the first known-answer job and was already fixed before the real analysis; the known-answer rerun and the analysis both exited 0, the precheck passes, and results are unchanged: 5.155 GiB -0.33 pp [-2.67, +2.00], 5.762 GiB +0.50 pp [-1.17, +2.33]."
```

~~~brief
**What changed.** Nothing in the results. The crash named in the feedback was a bug in the first known-answer test of the analysis code. It had already been fixed and rerun before any results were computed.
**What was run.** Nothing new this round. I checked that the fix is in the code, that the known-answer rerun and the real analysis both finished successfully, and that the engine's file check passes. I added a note about the crashed job to the report.
**Result.** Unchanged from the completed run of E-0023 (paired scoring of the hard-cap grid against the knapsack). Grid minus knapsack was −0.33 percentage points at the 5.155 gibibyte cap (97.5% interval −2.67 to +2.00) and +0.50 at the 5.762 gibibyte cap (−1.17 to +2.33). Both intervals include zero, so neither configuration leads. Each configuration was decoded once, with seed 0, over 600 questions.
**Checks.** The known-answer tests pass: identical arms give zero in every resample, one changed score moves the average by exactly one-sixth of a percentage point, and a changed prompt rejects its pair. The one-question smoke test and the engine's file check also pass. The only deviation added this round is the crashed first job.
**Caveats.** The failed job record (exit code 1) stays in the job log, because I did not delete it. The earlier caveats still apply: a single seed and one decoding run per configuration, so the intervals reflect question sampling only.
~~~