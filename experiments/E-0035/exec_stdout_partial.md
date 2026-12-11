E-0035 still has no dense results. The engine restart had cut off the first four dense jobs while they were still queued, so I resubmitted them, and they are now queued on A100-80GB GPUs.

- **Lost jobs:** the four jobs submitted at 14:50 never ran. They left no log, no compute record in `results/jobs.jsonl` and no output files. The engine restart killed the processes that tracked them.
- **My mistake, now fixed:** my first queue check missed those four jobs because `squeue` cuts off long job names. I resubmitted while they were in fact still pending, which left two copies of each dense job writing to the same files. I cancelled the four old jobs (SLURM 1719154–1719157), since their compute would no longer have been recorded. The new tracked jobs, 1719976–1719979, are the only ones left.
- **Locked picks:** `results/raw/lock.json` is unchanged, and no dense questions have been scored yet.
- `exec_report.md` now records the resubmission and the cancellation.

```exec-report
status: running
gpu_h_used: 1.97
results_dir: experiments/E-0035/results
sanity_test_passed: true
infeasible: false
deviations: ["Exact match uses a value parser (first run of >=6 lowercase hex chars after deleting record keys) instead of the smoke's whole-reply string equality, which scored a correct sentence-form reply as wrong; the literal comparison is still stored as smoke_text_match.", "Answer-boundary gold logit is read at the decode step that emits the parsed value's first character (step 0 when nothing parses); teacher-forced gold log-probability is computed after the model's own generated prefix up to that step.", "Two-phase execution: calibration jobs, then a CPU lock step (code/lock.py, run directly, not through the job wrapper), then dense jobs, so picks are locked before dense items are generated.", "Dense jobs were resubmitted (SLURM 1719976-1719979) after the engine restart orphaned the never-started first submission (1719154-1719157), which was then cancelled; lock.json unchanged."]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py (new)"]
summary: "Calibration done and locked (ordinary pick pool idx 3, skipped pick pool idx 5); dense phase (8 allocs x 128 queries) resubmitted as 4 tracked A100-80GB jobs after the engine restart orphaned the first, never-started submission."
```

~~~brief
**What changed.** Nothing new is known yet. The long-prompt scoring jobs for E-0035 (testing whether calibrating with a gap in the position numbers picks a better compression setting) were lost to an engine restart before they started, and have been resubmitted.
**What was run.** The four long-prompt jobs were resubmitted to A100-80GB graphics cards. They score 128 new long-prompt questions on all eight frozen allocations. The orphaned copies from the first submission were cancelled, so no question is scored twice and all compute is recorded.
**Result.** There are no long-prompt results yet. The locked calibration choices are unchanged. Ordinary calibration chose pool allocation 3, through a four-way tie at 100% exact match broken by hash. Gap calibration chose pool allocation 5, at 96.9% exact match. Both rates are over 64 questions.
**Checks.** All earlier checks still stand: position and cache checks, the repeat run with no gap, and the lock-step checks for completeness and identical settings. The only new deviation is the resubmission itself.
**Caveats.** Queue time is adding delay. About 1.97 of the 24 budgeted GPU-hours have been used.
~~~