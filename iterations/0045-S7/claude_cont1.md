E-0019 finished. All five sanity tests passed, and at both target budgets (5.155 and 5.762 GiB) the knapsack has more error along the competitor directions than `s0le` (the J-search pick), not less. Its total error is also higher. This holds on both 16-document sets, so the analysis script picks the "A resolved above 0" row of the preregistered decision table (`KILL`). Interpretation is left to S8.

- **Runs:** both full runs (held-out and selection documents) exited with code 0, about 285 s each on L40S. Total measured GPU time is 0.30 GPU-hours, including the three smoke attempts.
- **Sanity tests:**
  - FP16 against a repeat pass gave zero difference on both sets.
  - The random-noise check was within 0.81 standard errors of the expected value, and error inside the span gave a ratio of 1.
  - 0 gaps out of tolerance across every arm and document.
  - J at 5.155 GiB matched the archive within 0.7%.
  - The decision-table test inputs gave every intended outcome.
- **Main result (held-out documents, knapsack minus `s0le`, 95% bootstrap interval over 16 documents):**
  - Projected error A was +0.53 [+0.27, +0.77] at 5.155 GiB and +0.50 [+0.23, +0.85] at 5.762 GiB.
  - Total error T was +117 [+70, +171] and +38 [+17, +61].
  - The selection documents have the same signs.

The details, raw outputs and figures are in `experiments/E-0019/exec_report.md`, `results/analysis.json` and `results/figures/`.

```exec-report
status: done
gpu_h_used: 0.30
results_dir: experiments/E-0019/results
sanity_test_passed: true
infeasible: false
deviations:
  - "FP16 and all eight arms run in one job per document set (two jobs) instead of nine separate jobs; each arm is still its own evaluator pass."
  - "J is recorded two ways: J_eval (evaluator JSD vs the dense HF FP16 teacher, the search-archive definition) and J_ref (JSD vs the FP16 reference pass through the same cache path, the ctxfid-archive definition); sanity 4 compares each arm with the archive of matching definition."
  - "Two smoke attempts failed on probe code bugs (tensor .numpy() with grad; undefined variable) before the third passed; their GPU time is in jobs.jsonl."
  - "CPU analysis and figure scripts (~2 min, no GPU) ran on the head node, not through the job command."
  - "The permitted-pool retrospective upper bound (PROMOTE branch only) was not computed."
changed_files_outside_experiment:
  - search/tests/rloop/e0019_probe.py
summary: "All 5 sanity tests passed; held-out knapsack-minus-s0le projected error A = +0.53 [+0.27,+0.77] at 5.155 GiB and +0.50 [+0.23,+0.85] at 5.762 GiB, total error T = +117 [+70,+171] and +38 [+17,+61]; same signs on selection documents; first matching decision-table row is 'A resolved above 0' (KILL) on both sets."
```

~~~brief
**What changed.** E-0019 (does the knapsack's error avoid each position's answer-versus-competitor directions on prose?) has finished. At both target budgets the knapsack has more error along those directions than `s0le`, the configuration picked by the J search (J = divergence from the 16-bit model on prose). It also has more total error.
**What was run.** The unchanged J evaluator ran on 4,096-token gov_report documents. A hook recorded the hidden state that feeds the output layer at the 512 positions J scores in each document. This was done for the 16-bit model and for the knapsack and `s0le` at 4.548, 5.155, 5.357 and 5.762 gibibytes (GiB). For each position we measured the error energy projected onto the five directions that separate the 16-bit model's top answer from its next five candidates. We also measured the total error energy. Knapsack and `s0le` were compared document by document on the 16 held-out documents (primary) and J's 16 selection documents (secondary).
**Result.** On the held-out documents, the knapsack's projected error minus `s0le`'s was +0.53 at 5.155 GiB (95% bootstrap interval +0.27 to +0.77) and +0.50 at 5.762 GiB (+0.23 to +0.85). The prediction was that the upper end of each interval would fall below 0. The total-error difference was +117 (+70 to +171) and +38 (+17 to +61), matching the prediction that the lower end would be above 0. The selection documents show the same signs at every budget. The first matching row of the preregistered decision table is "projected-error interval resolved above zero", the refutation row for C-0039 (the claim that the knapsack protects the decision directions).
**Checks.** All five preregistered sanity tests passed:
- Two runs of the 16-bit model gave identical states.
- The random-noise ratio was within 0.81 standard errors of 5/4096.
- 0 logit gaps rebuilt from the recorded states fell outside the tolerance fixed before the run.
- J at 5.155 GiB was within 0.7% of the archive.
- The decision-table test inputs gave every intended outcome.

Deviations:
- One job per document set instead of nine separate jobs.
- J recorded in both of its archived forms.
- Two early smoke attempts failed on code bugs and were fixed before the third.
- The CPU analysis ran outside the job command.

**Caveats.** The test uses 16 documents per set, one fixed pair of configurations, and one calibration draw. The intervals cover document sampling only. Total GPU use was 0.30 GPU-hours against a 5 GPU-hour estimate.
~~~