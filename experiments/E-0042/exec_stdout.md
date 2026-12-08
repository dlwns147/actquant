I fixed the blocking audit issue: I traced the real s0le lineage, and the count of per-head value screens is still 0. The engine precheck passes.

The trace now follows s0le back to its source: `tests/analysis/repick_le.py`, then the bo3 archive, then the rescored key/value pool, then the stage-1 key/value search. Each step scores whole-model loss or works on per-layer settings, and none has a per-head term. The new script `code/trace_bo3.py` read the three archives. None of their entries (0 of 10520, 5196 and 9767) has a per-head bits key. Every value-cache setting is a list of 36 per-layer entries. The one per-head term in the code, `route_fisher`, was empty or absent in all three runs.

One caveat: the bo3 run was on 11-14, but the oldest copies of `tests/elite_search.py` are from 11-22 and later. So I can't read the exact code that ran, and I relied on its recorded settings and archive contents instead.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0042/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "PROJECT.md pointer line not appended", registered: "append dated pointer before the anchor", ran: "skipped", affects_decision: false}
  - {what: "second_search_new.py traced by grep only", registered: "read the search code", ran: "grep; it is not the s0le source", affects_decision: false}
  - {what: "bo3 run traced against later code", registered: "trace the code that produced s0le", ran: "current elite_search.py (11-30) plus recorded args and archives of the 11-14 run; no exact-version copy exists", affects_decision: false}
  - {what: "trace script not run through job_command", registered: "experiment commands via job command", ran: "CPU-only JSON read run directly", affects_decision: false}
changed_files_outside_experiment: []
summary: "Fix round 1: traced the s0le lineage (repick_le -> bo3 -> rescored KV pool -> stage-1 search); 0 per-head value screens, 0 archive entries with per-head bits, route_fisher inactive"
```

~~~brief
**What changed.** The trace now follows how the s0le configurations were actually chosen. That path also has no per-head value-cache screen: the count is 0, the same as before.
**What was run.** A read-only trace of how s0le was chosen. The selection script picks from the bo3 search archive. That archive draws its key/value settings as whole units from a re-scored pool, which came from a first-stage key/value search. A small script read all three archives and counted any per-head settings.
**Result.** No per-head value screens were found, as predicted if C-0142 (no per-head value screen is active) is true. None of the entries in the three archives (10520, 5196 and 9767) has per-head precision. Every value setting is per layer (36 entries). The per-head routing term was switched off in all three runs. There were no seeds, because this is a diagnostic. The baseline does not apply.
**Checks.** The sanity check passed: the layer-wise knapsack measurement was located in the code. The engine's file check passed. Deviations: the project-notes pointer was not added, one script was searched rather than read in full, and the small trace script was not run through the job command.
**Caveats.** The bo3 run (14 November) was checked against newer copies of its code, because the exact version that ran was not kept. The recorded run settings and archive contents were used instead. Per-head precision code exists but was added on 30 November, after these runs.
~~~