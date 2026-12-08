The four full scoring runs are submitted and queued, so there are no comparison numbers yet. Everything that had to pass first did pass.

- **One-item test:** the engine's automatic run failed because it tried to execute the prereg's description sentence as a shell command. I ran the actual command on A100. It produced every expected field, including memory of 5,533,326,336 bytes and finite first-token logits.
- **Configuration and panel checks:** 39 of 39 passed. All four configurations fit under their memory caps. Each task has 100 unique question clusters, and none of them is in the reserved split.
- **Analysis-code tests:** all three known-answer tests passed.
- **Cancelled job:** my first smoke-test submission outlasted my tool's time limit. I cancelled that job (1714993) while it was still pending, before it used any compute, and resubmitted it through a background script.

The report is at `experiments/E-0023/exec_report.md`.

```exec-report
status: running
gpu_h_used: 0.154
results_dir: experiments/E-0023/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Engine one-item prerun failed (rc 127, it ran the prose description as a command); the prereg's actual one-item command was run instead (job 20261204-043652_ca0e03_smoke, rc 0)."
  - "A first foreground smoke submission (SLURM 1714993) was cancelled while still pending after the tool timeout, before it used compute; it was resubmitted through the detached driver."
  - "E-0013 pilot rows are not reused; all 600 items are rescored for all four arms, and the pilot rows are used only as a reproducibility check."
  - "Intervals: two-sided marginal 97.5% percentile intervals per budget (Bonferroni-simultaneous 95% across the two budgets), as the prereg's Metrics section specifies."
changed_files_outside_experiment: []
summary: "Prep integrity 39/39 passed, known-answer tests 3/3 passed, one-item A100 smoke passed (all expected fields, memory 5,533,326,336 B); four full 600-item runs (grid344, knap7, grid89, knap13) submitted and queued; no comparison numbers yet."
```

~~~brief
**What changed.** E-0023 (paired scoring of the hard-cap grid against the knapsack) passed all its setup checks, and its four full scoring runs are now queued. There are no score numbers yet.
**What was run.** The four configurations were locked: grid row 344 and knapsack row 7 at the 5.155 GiB cap, and grid row 89 and knapsack row 13 at the 5.762 GiB cap. Their architecture hashes and memory sizes match the E-0021 (grid cap replay) record, and all four fit under their caps. The 600-question panel (six tasks, 100 question clusters each) was checked against the reserved split. One question was scored on an A100 GPU with grid row 344 as a smoke test. Each configuration is now queued to score all 600 questions on A100-80GB, with seed 0 and greedy decoding.
**Result.** None yet. The prereg's four readouts are the lower and upper ends of a 97.5% interval for grid minus knapsack at each cap. They will be filled in once the runs finish.
**Checks.** All 39 configuration and panel checks passed. All three known-answer tests of the analysis code passed: identical arms give zero in every resample, one changed score moves the six-task average by exactly one-sixth of a percentage point, and a changed prompt rejects its pair. The one-question smoke test produced every required field, including a memory size of 5,533,326,336 bytes and finite first-token logits, and its prompt matched the earlier knapsack pilot on the same question. Deviations: the engine's automatic one-question run failed because it tried to run the prereg's description sentence as a command, so the real command was run instead. The earlier pilot rows are used only to check reproducibility; all 600 questions are rescored for all four configurations.
**Caveats.** There is one decoding run per configuration and a single seed. The interval reflects only the sampling of questions.
~~~