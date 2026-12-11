The crash was already fixed before this fix round, so I changed nothing and reran nothing.

- **Cause:** `protocol` in `iter_history.json` is a dict for some archives, and the runner put it in a set, which raised `unhashable type: 'dict'`.
- **Fix:** `cross_cap_repair_replay.py:214-215` now serializes dict protocols with `json.dumps(..., sort_keys=True)` before comparing. That is the only code change.
- **Evidence that it holds:** after the fix, the smoke run, the full run on both archives and the distance diagnostic all finished with rc 0 (`results/jobs.jsonl`).
- **What the bug affected:** only the first smoke run. The full replay ran after the fix, so there was nothing to rerun.
- **Log in the prompt:** it shows the engine's pre-run, which failed because the runner file did not exist yet, and my first smoke run, which hit this bug. Both predate the fix.
- **Sanity test:** it passed in every run, and the integrity checks passed for both archives.
- **Still open:** the engine precheck reports `per_unit.jsonl` as missing. The preregistration withholds the 0/1 decision values when there are zero matched pairs, so the file holds null values with a reason. I left that as it is, because writing numbers would break the prereg. It is a design decision, not a crash. `exec_report.md` already describes it.

```exec-report
status: done
gpu_h_used: 0.054
results_dir: experiments/E-0041/results
sanity_test_passed: true
infeasible: false
deviations:
  - what: "Seed boundary (520 rows) checked against the seed-grid stats file, which is not in the prereg input list"
    registered: "Inputs list only iter_200.stats / iter_history.json"
    ran: "Extra read-only check; no number depends on it"
    affects_decision: false
  - what: "Extra edit-distance diagnostic (separate script, uses no scores)"
    registered: "Secondary metrics list only"
    ran: "Added distance_diag_summary.json, distance_diag_rows.jsonl and one figure"
    affects_decision: false
  - what: "Decision indicators withheld: metrics.json has empty lists and per_unit.jsonl has value null, so the engine precheck reports per_unit.jsonl as missing"
    registered: "Write 0/1 only if both traces pass integrity and matched-opportunity checks"
    ran: "Guard failed (0 discordant pairs at every target cap), so no 0/1 written, as the prereg requires"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_distance_diag.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one pointer line appended before anchor)
summary: "Crash (unhashable dict protocol) was already fixed at replay.py:214-215 before this round; all later jobs rc 0; results unchanged: 0 matched pairs in 798 round-cap opportunities, decision indicators withheld"
```

~~~brief
**What changed.** Nothing new this round. The reported crash was a bug in the first smoke run that I had already fixed. The E-0041 (one-edit repair from the next larger memory cap) results are unchanged: 0 matched pairs in 798 round-and-cap slots.

**What was run.** No new jobs. I checked that the fix is in the runner and that the full replay and the distance diagnostic ran after it with exit code 0.

**Result.** The same as before. There were no matched pairs on the Llama-3.1-8B or Qwen3-8B trajectories (one seed-0 run each) at 5.155 and 5.762 GiB. The win and kill predictions stay withheld.

**Checks.** The known-answer test passed and so did all input-integrity checks. The only code fix is making the comparison of the logged search settings work when they are stored as structured data.

**Caveats.** The engine's file check still lists `per_unit.jsonl` as missing, because the preregistration withholds the 0/1 decision values when there are no matched pairs. Someone has to decide whether a withheld outcome should pass that check. There is only one run per model.
~~~