E-0018 can't run as registered: the inputs it needs don't exist, and its budget allows 0 extra GPU-hours. I submitted no jobs and used no compute.

- **What's missing.** The prereg needs archived Qwen3-8B prose head-input states, with several prefixes per document, for FP16, the knapsack and `s0le` at 5.155 and 5.762 GiB. The only archived head-input states are E-0011's. Those come from synthetic prompts, with one decision position per prompt order and no grouping by document, so no same-document donor prefixes exist. The other archives I checked (the gov_report `H1q` jsonl and E-0010's npz files) hold only scalar values, not hidden states.
- **Already in the ledger.** The iteration-34 notes on C-0057 say E-0018 cannot run as registered, for this reason.
- **Files written.**
  - `experiments/E-0018/exec_report.md`: the full report.
  - `results/input_inventory.json`: what each archive contains.
  - `results/metrics.json`: empty lists for both metrics.
  - `results/figures.yaml`: empty.

```exec-report
status: failed
gpu_h_used: 0.0
results_dir: experiments/E-0018/results
sanity_test_passed: false
infeasible: true
deviations:
  - "Not executed: no archived prose head-input states grouped by document exist (E-0011 holds only synthetic single-position states), and the prereg budget is 0 additional GPU-hours."
  - "Known-answer fixtures not run because no analysable input exists."
changed_files_outside_experiment: []
summary: "Infeasible as registered: 0 eligible prose documents/recipients/donors; E-0011 archive is synthetic with one decision position per prompt order; no jobs run, 0 GPU-h."
```

~~~brief
**What changed.** E-0018 (does the knapsack's advantage depend on each prefix's own competitor tokens?) could not be run. The archived data it needs does not exist, so both registered measurements have no data.
**What was run.** Nothing was computed. The executor checked every archive for Qwen3-8B prose hidden states (several text positions per document, for full precision, the knapsack allocation and the `s0le` allocation at 5.155 and 5.762 GiB). The only stored hidden states are from E-0011 (answer-direction error on synthetic prompts). Those cover 201 synthetic classification and retrieval prompts, each with a single answer position and no grouping by document. Without that grouping there are no "donor" positions from the same document to borrow competitors from. The prose files behind C-0065 (top-two logit gap error on 16 gov_report documents) store only summary numbers, not hidden states.
**Result.** Predicted: the own-minus-donor contrast is below zero at both 5.155 and 5.762 GiB. Observed: no data (0 eligible documents, 0 recipients, 0 donors). No GPU time was used.
**Checks.** The known-answer tests were not run, because there was nothing to analyse. The deviation is that the experiment was not executed at all. The ledger had already noted at iteration 34 that E-0018 cannot run as registered.
**Caveats.** The condition this experiment depends on, the knapsack showing lower answer-direction error but higher total error than `s0le` on prose, has never been measured. On synthetic prompts (E-0011, audited) the pattern held at 0 of 2 budgets. Running E-0018 would need a redesign with GPU budget that first saves prose hidden states and first tests that condition. The executor guesses this would take about 1 GPU-hour, but that is an estimate, not a measurement.
~~~