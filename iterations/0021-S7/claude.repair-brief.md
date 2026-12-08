~~~brief
**What changed.** Nothing new beyond the earlier E-0003 execution report: a filesystem-wide search for the replay script hit its time limit and was stopped, which left the report and its results unchanged.
**What was run.** No new compute was run (0.0 GPU-h). The E-0003 run and its comparison are as recorded in the earlier report, with results in experiments/E-0003/results. The replay script is at search/tests/rloop/e0003_replay.py.
**Result.** Unchanged from the earlier E-0003 report. This answer produced no new numbers, so it gives no new comparison against the prereg prediction or baseline.
**Checks.** Sanity test passed. No deviations from the prereg, and no files outside the experiment were changed.
**Caveats.** The search that timed out was only a lookup for a file that had already been found another way. It did not touch the results.
~~~