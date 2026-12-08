I fixed the splice counter and the known-answer test passes again, but there are no new counts yet. The full recount is running as a detached CPU job (Slurm 1717738).

- **What was wrong:** the counter treated one record appearing twice (for example in the context and again in a demonstration) as two different records. Such answers were marked ambiguous and left out, even when they were real splices.
- **The fix:** matches are now grouped by the record's key and value. If every match is the same record, it counts as a single record. The same rule now also applies to the check that the correct record's first 8 characters appear only once.
- **New test case:** the known-answer test now includes a fake splice whose other record appears twice. It was caught, and it pointed to the right record (`ctx:17`).
- **Sanity rerun:** Slurm job 1717715 passed. All 5 fake splices and all 5 fake early-correct cap hits were caught, and none of the 5 clean controls was flagged.

The first-round outputs are kept in `results/round0_pre_fix/` so the two counts can be compared. The script `search/tests/rloop/e0029_census.py` is the only file I changed outside the experiment folder.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0029/results
sanity_test_passed: true
infeasible: false
deviations: ["Round-0 sanity job's jobs.jsonl row was adopted by the engine with default gpus=1, gpu_h=0.26 although it requested no GPU (CPU partition cpu-max10, QOS nogpu).", "Fix round 1: splice and marker matches are deduplicated by record identity (key, value) per audit; round-0 outputs moved to results/round0_pre_fix/."]
changed_files_outside_experiment: ["search/tests/rloop/e0029_census.py (new; edited in fix round 1)"]
summary: "Audit fix applied (identity-deduplicated record matching + repeated-record regression case); sanity rerun passed incl. regression case; census rerun started detached as Slurm 1717738."
```

~~~brief
**What changed.** The audit found a bug in the E-0029 splice counter (E-0029 counts stored lookup answers that join two records). It was fixed, and the known-answer test passed again with a new test case for the bug. The recount of all stored outputs is running, so there are no new numbers yet.
**What was run.**
- **The bug:** when the same key-value record appeared twice in a prompt, for example once in the context and once in an example, the counter treated it as two different records. It then marked those answers as ambiguous and left them out of the count.
- **The fix:** the counter now treats copies with the same key and value as one record.
- **The rerun:** the known-answer test was rerun with an added fake splice whose other record appears twice. The full count over the 42 stored E-0022 files was restarted.
**Result.** None yet. The first-round count (126 splices, 0 early-correct answers that hit the cap) is kept separately for comparison. The splice count can only stay the same or go up, because the fix only affects answers that were left out as ambiguous.
**Checks.** The known-answer test passed. All 5 fake splices, the new repeated-record case and all 5 fake early-correct cap hits were found, each splice with the right other record. None of the 5 clean controls was flagged.
**Caveats.** The engine's compute log still shows 0.26 GPU-hours for the first-round sanity job, although that job ran on the CPU partition and requested no GPU.
~~~