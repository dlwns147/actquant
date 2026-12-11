E-0035 (skipped-position calibration test) is halfway through. The calibration phase finished and both allocation picks are locked. The four dense-phase jobs are queued on A100-80GB GPUs. There are no dense results yet, so none of the prediction rows can be checked.

- **Calibration:** all four jobs exited cleanly. Each scored the same 64 queries on two of the eight allocations, with and without the gap, and the raw rows are in `results/raw/cal_*.jsonl`.
- **Lock:** `code/lock.py` wrote `results/raw/lock.json`. Before writing, it checked that calibration was complete, that every worker used the same software and settings, and that prompts were identical across layouts.
  - **Ordinary pick:** pool index 3. Four allocations tied at 100% exact match; the tie-break by hash chose this one.
  - **Skipped pick:** pool index 5, at 96.9%.

  The two picks differ.
- **Dense phase:** SLURM jobs 1719154–1719157 score 128 new long-prompt queries on all eight allocations. They are pending in the queue.
- **Compute:** about 1.97 GPU-hours used so far, from the measured job records.

```exec-report
status: running
gpu_h_used: 1.97
results_dir: experiments/E-0035/results
sanity_test_passed: true
infeasible: false
deviations: ["Exact match uses a value parser (first run of >=6 lowercase hex chars after deleting record keys) instead of the smoke's whole-reply string equality, which scored a correct sentence-form reply as wrong; the literal comparison is still stored as smoke_text_match.", "Answer-boundary gold logit is read at the decode step that emits the parsed value's first character (step 0 when nothing parses); teacher-forced gold log-probability is computed after the model's own generated prefix up to that step.", "Two-phase execution: calibration jobs, then a CPU lock step (code/lock.py, run directly, not through the job wrapper), then dense jobs, so picks are locked before dense items are generated."]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py (new)"]
summary: "Calibration done (4 jobs rc=0, 8 allocs x 64 queries x 2 layouts); lock.json written (ordinary pick pool idx 3, skipped pick pool idx 5); 4 dense jobs (8 allocs x 128 queries) submitted to A100-80GB, pending."
```

~~~brief
**What changed.** The calibration phase of E-0035 (testing whether calibrating with a gap in the position numbers picks a better compression setting) finished, and both choices are now locked. Ordinary calibration chose a different allocation than gap calibration.
**What was run.** 64 short calibration questions were scored on all eight frozen allocations, once with ordinary positions and once with an 8,192-position gap. Each method's ranking and top choice were then locked. Four jobs on A100-80GB graphics cards are now queued to score 128 new long-prompt questions on all eight allocations.
**Result.** Calibration exact-match rates over 64 questions: with ordinary positions, four allocations scored 100% and one scored 0%. With the gap, the best scored 96.9%, and the same allocation still scored 0%. Ordinary positions chose pool allocation 3, through a four-way tie broken by hash. The gap chose pool allocation 5. There are no long-prompt results yet, so none of the predictions can be checked.
**Checks.** The lock step confirmed that calibration was complete, that every worker used the same software and settings, and that prompts were identical across layouts. Earlier position, cache and no-gap repeat checks had passed. Deviation: answers are scored by pulling the value out of the model's sentence.
**Caveats.** The ordinary choice comes from a four-way tie at 100%, decided by a fixed hash rule. About 1.97 of the 24 budgeted GPU-hours have been used so far.
~~~