I did not run E-0016. Its own preregistered gate cancelled it, so no GPU job was submitted and 0 GPU-hours were used.

**Why it was cancelled.** The prereg says E-0016 is "cancelled unrun if E-0012's locked rule falsifies C-0042". C-0042 is the hypothesis that a compressed configuration's benchmark ranking follows how stable its answers are when demonstrations or documents are reshuffled. E-0012, the synthetic shuffle-agreement probe, has passed audit (2 rounds). Its locked falsifier is met: the agreement order between the knapsack and `s0le` is opposite to the archived benchmark winner at 3 of 4 budgets (4.548, 5.155 and 5.357 GiB), and the rule needs only two. At 5.762 GiB the sign matches, but its interval spans zero. No arm exceeds 0.98 agreement; the highest is 0.902. I took all of these numbers from E-0012's stored results.

**What I wrote, all inside `experiments/E-0016/`:**
- `exec_report.md`: the gate check, the E-0012 table, the steps that were not done, and the three prereg predictions marked "not measured".
- `results/gate_check.json`: the per-budget values, E-0012's audit record and the falsifier test.
- `results/metrics.json`: the prereg metrics with empty value lists.
- `results/figures.yaml`: an empty list.

The directives also ask for a dated pointer line in `search/PROJECT.md`, but I did not add it. The exec-phase rules limit writes to the experiment directory, and nothing was run.

```exec-report
status: blocked
gpu_h_used: 0.0
results_dir: experiments/E-0016/results
sanity_test_passed: false
deviations: []
changed_files_outside_experiment: []
summary: "Cancelled unrun by the prereg gate: audited E-0012 met C-0042's locked falsifier (agreement sign opposite to the archived winner at 3 of 4 budgets: 4.548, 5.155, 5.357 GiB); no jobs, 0 GPU-h; no C-0053 prediction measured."
```

~~~brief
**What changed.** E-0016 (a rerun of archived benchmark items under shuffling, testing claim C-0053 that the knapsack is more stable than the search pick on the same items) was cancelled before any run. Its own preregistered gate applied: the audited E-0012 result already meets the locked falsification rule for C-0042, the "shuffle stability explains benchmark wins" hypothesis.

**What was run.** Nothing on GPU. We only read E-0012's stored, audited results and checked them against the gate. E-0012 decoded 201 synthetic prompts in 4 orders each, with the knapsack baseline and the s0le search pick, at four memory budgets.

**Result.** The rule says C-0042 is falsified if stability ranks the two configurations opposite to the archived benchmark winner at 2 or more of the 4 budgets. That happened at 3: 4.548 GiB (agreement 0.823 vs 0.763), 5.155 GiB (0.814 vs 0.898) and 5.357 GiB (0.902 vs 0.767). At 5.762 GiB the order matched, but the difference was only +0.003 and its 95% interval included zero. Each arm had one deterministic run. The three predictions of E-0016 (a positive knapsack-minus-s0le stability difference within the both-wrong and both-correct item groups) were not measured.

**Checks.** No sanity or reproduction test applied, because nothing ran. There were no deviations from the preregistration, since cancelling is the preregistration's own gate. Compute used: 0 GPU-hours.

**Caveats.** This cancellation rests entirely on E-0012, which is audited but uses synthetic prompts, not the benchmark items themselves. Whether C-0042 is formally recorded as refuted is decided in the interpretation stage, not here.
~~~