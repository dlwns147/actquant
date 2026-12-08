The crash in the feedback was already fixed before this call, so I made no code or file changes and reran nothing.

The crash was a `FileNotFoundError` in job 1711283 (rc 1, 952 s). The engine restart had moved the frozen provenance snapshots (`helmet_HEAD_b6866a6.py` and `longbench_HEAD_b6866a6.py`) into `attempts/attempt-1/`. They were copied back into `results/provenance/`. I confirmed `helmet_HEAD_b6866a6.py` is byte-identical to `git show b6866a6:search/utils/helmet.py`. I did not re-check the `longbench` snapshot.

The same command then ran again as SLURM job 1711520 (rc 0, 3,410 s, CPU only). The sanity checks passed, and `results/metrics.json` is identical to `results/full_r1/metrics.json`. The numbers match the interrupted attempt-1 run. `exec_report.md` already documents this under "Job history in this attempt" and in deviation 5.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0014/results
sanity_test_passed: true
infeasible: false
deviations:
  - "No FP16 HELMET-200 run exists; the primary frame uses HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run plus complete LongBench-16K."
  - "Added a HELMET-50 sensitivity frame, reported separately and not used for metrics.json."
  - "KA4 (second same-hardware FP16 pass) unassessed; only cross-hardware comparison possible."
  - "Rule 6a: 200-replicate smoke run reused from attempts/attempt-1 (rc 0, complete log); full run rerun because it had no job record."
  - "The crash reported in audit_feedback.md (SLURM 1711283, missing provenance snapshots after the engine restart) was fixed before this call by copying the snapshots back from attempts/attempt-1; the full run then completed as SLURM 1711520 (rc 0). Nothing was rerun in this call."
  - "c41_n_families_not_fraction_excluded counts families with an unresolved fraction interval as not excluded; the strict count (1, Few-shot) is reported alongside."
  - "Both C-0048 metrics are null in metrics.json because no margin cell met the >=20-items-per-stratum eligibility rule."
changed_files_outside_experiment: []
summary: "The reported crash (missing provenance snapshots, SLURM 1711283) was already fixed and the full 10,000-replicate run completed (SLURM 1711520, rc 0); no further change or rerun was needed."
```

~~~brief
**What changed.** Nothing new. The crash reported for E-0014 (the experiment asking whether the knapsack allocation's exclusive wins over the s0le allocation come from questions the uncompressed FP16 model got wrong) was already fixed before this call. The full run had already finished.
**What was run.** No new computation. I checked the earlier fix. The crash happened because the engine restart had moved three frozen input files into the previous attempt's folder. They were copied back, and the full 10,000-resample bootstrap run then completed in 57 minutes on CPU only. I confirmed the Helmet snapshot is byte-identical to the git commit.
**Result.** Unchanged from the earlier report. No task family met the support rules for "compression corrects FP16 errors" (C-0041) or for "preservation explains the advantage" (C-0047). The symmetric near-tie flipping test (C-0048) is undefined because no data cell had enough items.
**Checks.** The known-answer tests that can be run all passed. The same-GPU FP16 repeat check could not be run because no second run exists. The metrics file is identical to the one from the interrupted earlier attempt.
**Caveats.** There is no FP16 run on the 200-question HELMET set. As a result the intervals are very wide. Each arm has a single archived run.
~~~