E-0014 is finished. The 10,000-replicate full run (SLURM 1711520) exited cleanly after 3,410 s on CPU only and used no GPU-hours. Its metrics and every interval match the interrupted attempt-1 run exactly. No family met any of the support rules registered in the prereg. Both C-0048 metrics are undefined because no margin cell had enough items.

- **Outputs:** the prereg metrics are in `results/metrics.json`, the raw outputs in `results/full_r1/`, and one figure in `results/figures/contributions.png` (listed in `results/figures.yaml`).
- **Report:** `exec_report.md` now has the commands, the job history, a results table with the predicted value next to the observed one, and seven deviations.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0014/results
sanity_test_passed: true
infeasible: false
deviations:
  - "No FP16 HELMET-200 run exists; the primary frame uses HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run plus complete LongBench-16K."
  - "Added a HELMET-50 sensitivity frame (complete triples of all three arms, A100), reported separately and not used for metrics.json."
  - "KA4 (second same-hardware FP16 pass) unassessed; only cross-hardware comparison possible."
  - "Rule 6a: 200-replicate smoke run results/smoke_r1 reused from attempts/attempt-1 (job 20261203-062232_35d2ac, rc 0, complete log); full run rerun because its job had no jobs.jsonl record."
  - "First full rerun (SLURM 1711283) failed with FileNotFoundError because the frozen provenance inputs had been moved to attempts/attempt-1/results/provenance; they were copied back (verified byte-identical to git b6866a6) and the full run completed unchanged as SLURM 1711520."
  - "c41_n_families_not_fraction_excluded counts families with an unresolved fraction interval as not excluded; the strict count (1, Few-shot) is reported alongside."
  - "Both C-0048 metrics are null in metrics.json because no margin cell met the >=20-items-per-stratum eligibility rule (only TREC coarse has FP16 full-label scores, and not on A100)."
changed_files_outside_experiment: []
summary: "Full 10,000-replicate run finished (rc 0, 3,410 s CPU); all defined known-answer checks pass; C-0041 support count 0, not-fraction-excluded count 4 (strict 1), C-0047 support count 0, C-0048 metrics undefined (0 eligible cells); results identical to attempt-1 run."
```

~~~brief
**What changed.** E-0014 (do the knapsack allocation's exclusive wins over the s0le allocation come mostly from questions the uncompressed FP16 model got wrong?) has finished. No task family met the preregistered support rule for "compression corrects FP16 errors" (C-0041) or for "preservation of FP16-correct answers explains the advantage" (C-0047). The test of symmetric near-tie flipping (C-0048) could not be run because no data cell had enough items.
**What was run.** No model was run. The analysis re-scored archived per-question outputs of three arms: FP16, knapsack and s0le. It split the knapsack-minus-s0le score difference into a part on FP16-wrong questions and a part on FP16-correct questions. It then put simultaneous 95% bootstrap bounds (10,000 resamples) on that split for each task family at the 5.155 and 5.762 GiB memory budgets. The families were recall, RAG and in-context learning from HELMET, and few-shot TREC from LongBench. The job ran for 57 minutes on CPU only.
**Result.** The number of families with all three lower bounds above zero at both budgets was 0, against more than 0.5 predicted if compression corrects FP16 errors. The number of families not excluded by the fraction test was 4, against more than 0.5 predicted. All four have undefined or unbounded fraction intervals, and only one (few-shot TREC) passes the stricter count. The number of families where preservation explains the advantage was 0, against more than 0.5 predicted. The largest single effect was the RAG correction part at 5.762 GiB: −3.6 percentage points, with bounds from −17.9 to 0. Every interval touches or crosses zero. Each arm has a single archived run. The numbers are identical to the earlier, interrupted run.
**Checks.** All four known-answer tests that can be run passed: scorer fixtures, the split adding up to the official difference, stored totals matching recomputed totals, and a synthetic margin fixture. The same-GPU FP16 repeat check could not be run because no second run exists. A first rerun failed because the engine restart had moved three input files. They were restored, checked byte for byte against the git commit, and the run completed.
**Caveats.** There is no FP16 run on the 200-question HELMET set. As a result, the main analysis has only 2 to 14 usable questions per task for most HELMET tasks, so the intervals are very wide. A sensitivity version on the 50-question HELMET set also found no family meeting the support rules. The symmetric-flipping question remains open. The cheapest way to test it is to compute FP16 full-label scores on A100 for a few hundred classification questions.
~~~