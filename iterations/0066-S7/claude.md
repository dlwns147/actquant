E-0023 finished. At both memory caps neither configuration leads: the 97.5% interval for grid minus knapsack includes zero, so neither the "grid leads" nor the "knapsack leads" readout was met.

| Memory cap | Grid minus knapsack | 97.5% interval |
|---|---|---|
| 5.155 GiB (grid row 344 vs knapsack row 7) | −0.33 percentage points | −2.67 to +2.00 |
| 5.762 GiB (grid row 89 vs knapsack row 13) | +0.50 percentage points | −1.17 to +2.33 |

- **Checks:** all passed (integrity, prompt hashes, logits, known-answer tests).
  - Nine of the 2,400 outputs started with a token other than the top-scoring one. In every case the two top scores were exactly tied, so I kept those rows.
  - The earlier pilot rows came out identical when rerun (60 of 60 for each knapsack configuration).
- **Compute:** about 4.99 GPU-hours as recorded by the job wrapper, under the 8-hour cap. The two 5.762 GiB jobs are each logged at about 1.78 GPU-hours, roughly three times their own timing. That record probably includes time spent waiting for the cluster.
- **Not done:** the directives ask for a dated pointer in `search/PROJECT.md`, but the run rules only let me write inside the experiment folder. I didn't add it, so that still needs doing.

The full report is `experiments/E-0023/exec_report.md`, with tables in `results/analysis/` and two figures in `results/figures/`. The engine's precheck passes.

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
  - "The tie check (and one copy of the known-answer test) ran on the login node as trivial file reads; the known-answer test was also run through the job command."
changed_files_outside_experiment: []
summary: "Grid minus knapsack, six-task macro over 100 clusters/task, seed 0: 5.155 GiB −0.33 pp [−2.67, +2.00]; 5.762 GiB +0.50 pp [−1.17, +2.33]; both intervals include zero; all integrity, provenance and known-answer checks passed."
```

~~~brief
**What changed.** E-0023 (paired scoring of the hard-cap grid against the knapsack) ran. At both main memory caps, grid and knapsack scores were within about half a percentage point of each other, and neither configuration led.
**What was run.** At each cap (5.155 and 5.762 gibibytes), one configuration from the memory-feasible grid search was compared with the knapsack configuration. All four configurations scored the same 600 questions: 100 question clusters in each of six tasks (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, icl_banking77, icl_clinic150). The runs used Qwen3-8B, a 16,384-token context, greedy decoding and one seed, on A100-80GB GPUs. Each configuration was decoded once.
**Result.** At 5.155 gibibytes, grid minus knapsack was −0.33 percentage points, with a 97.5% interval from −2.67 to +2.00. At 5.762 gibibytes it was +0.50 percentage points, from −1.17 to +2.33. The prereg defined two decisive outcomes: an interval entirely above zero (grid leads) or entirely below zero (knapsack leads). Neither occurred at either cap. Per-task differences ranged from −2 to +3 points. The spread of paired differences within a task was 0.26 at 5.155 and 0.19 at 5.762 gibibytes (on a 0–1 score scale), below the 0.33 the prereg named.
**Checks.** All passed:
- All four configurations fit under their memory caps and match the locked records.
- No panel question is in the reserved split, and every question had identical prompts in all four runs.
- The known-answer tests of the analysis code and the one-question smoke test passed.
- The earlier pilot outputs reproduced exactly (60 of 60 for each knapsack configuration).
- Nine outputs started with a token other than the top-scoring one; in every case the top scores were exactly tied.

Deviations: the engine's automatic one-question run failed because it tried to run the prereg's description sentence as a command, so the real command was run instead. The pilot rows were rescored, not reused.
**Caveats.** There is one decoding run per configuration and a single seed. The interval covers only the sampling of questions, from one 600-question panel. The json_kv task is near 100% for every configuration, so it adds almost no contrast. Total compute was about 5.0 GPU-hours; the two 5.762-gibibyte jobs are recorded at about three times their own timing, probably because the record includes time waiting for the cluster. The pointer line for `PROJECT.md` that the directives ask for was not written, because the run rules only allow writing inside the experiment folder.
~~~