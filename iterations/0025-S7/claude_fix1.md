I fixed both blocking issues from audit round 0, and none of the experiment's statistics changed. The analysis was re-run as one CPU job (Slurm 1702855, 0 GPU-h, rc = 0). Its outputs `summary.json`, `metrics.json` and `per_prompt.csv` came out byte-identical to the earlier versions.

## 1. Job logs reported missing
All ten logs named in `results/jobs.jsonl` were already in `experiments/E-0012/results/jobs/`. My best guess is that the auditor's copy of the folder left out `.log` files, but I haven't confirmed that. I made two changes so the logs can be checked directly:
- **Plain-text copies:** each log is now also saved as `results/job_logs_txt/<name>.txt`. None of them contained an HF_TOKEN line.
- **Reconciliation check:** a new script, `code/e0012_reconcile_logs.py`, writes `results/job_log_reconciliation.json`. For every job it compares the ledger entry with:
  - the log: Slurm id, exit status, traceback, and the "done N prompts" line;
  - the `archs.csv` row the log says it loaded: the index matches the expected one (1/7/9/13 for the knapsack, 0/3/4/6 for `s0le`), the printed row equals the CSV row, and the budget matches, with `s0le` memory at or under the budget;
  - the raw output file: row count, the `arm` field, and 201 unique prompts with 5 orders each.

All 10 jobs are consistent. The first smoke run has rc = 1 with the "falcon is 2 tokens" AssertionError and wrote no output. The second smoke run decoded 2 prompts, and each of the 8 production arms decoded 201 prompts, all with rc = 0.

## 2. Truncated bar axes
`code/e0012_analyze_fix1.py` differs from the original analysis script only in setting both y-axes to 0–1. I regenerated the figure from the existing raw files, checked it visually, and added the full-axis note to its caption in `figures.yaml`.

## Changes outside the experiment directory
- Two new scripts in `search/tests/rloop/`: `e0012_analyze_fix1.py` and `e0012_reconcile_logs.py`. The existing scripts were not edited.
- One dated pointer line added to `search/PROJECT.md`, as the directives require.

`exec_report.md` has a new "Fix round 1" section with a per-job reconciliation table.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0012/results
sanity_test_passed: true
deviations:
  - "Fix round 1: all bar-chart y-axes set to 0-1 (analysis script copied to e0012_analyze_fix1.py; statistics code unchanged, outputs byte-identical)."
  - "Fix round 1: job logs additionally copied as plain text to results/job_logs_txt/ and reconciled in results/job_log_reconciliation.json; no rerun of any GPU arm."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0012_analyze_fix1.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0012_reconcile_logs.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line appended)
summary: "Audit fixes: all 10 job logs present and reconciled (arch rows, prompt counts, exit status all consistent); figure redrawn with 0-1 axes; statistics byte-identical (registered metric still 1 of 4 budgets)."
```

~~~brief
**What changed.** Both problems the audit raised for E-0012 (the shuffle-agreement test of claim C-0042: does a configuration's ranking follow how often its answers stay the same when the order of examples is changed?) are fixed, and no result changed. The registered metric is still 1 of 4 budgets, against a prediction of 4.

**What was run.** One CPU-only job (no GPU, 50 seconds) did two things. It rechecked each of the ten earlier GPU job logs against the job ledger, the archived configuration row each job loaded, and the raw output it wrote. It then re-ran the unchanged analysis with a fixed figure.

**Result.**
- **Logs:** all ten logs were in the results folder all along, and all ten are consistent with the ledger.
  - The first smoke test failed as recorded: one answer word, "falcon", splits into two tokens. It stopped before decoding anything and wrote no output.
  - The second smoke test decoded 2 prompts.
  - Each of the 8 production runs (the knapsack configuration and the s0le configuration at 4.548, 5.155, 5.357 and 5.762 GiB) loaded the intended configuration within its memory budget and decoded all 201 prompts.
- **Figure:** it now starts at 0, so bar heights are proportional to the values. For example, at 5.357 GiB the agreement bars are 0.902 (knapsack) and 0.767 (s0le).
- **Statistics:** summary, metrics and per-prompt tables are byte-identical to the earlier versions.

**Checks.**
- The reconciliation check passed for all 10 jobs, and the original known-answer tests are unchanged.
- There is no deviation from the preregistration beyond the axis fix and the added log copies and check.

**Caveats.**
- My best guess is that the auditor's copy of the folder left out .log files, but this is not confirmed. Plain-text copies were added so the logs can be checked either way.
- Some logs end with a harmless docker cleanup message ("rw layer snapshot not found"), printed after the run had finished.
~~~