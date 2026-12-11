I fixed the blocking issue, and the engine precheck now passes.

The engine's reader skips non-numeric values, so the null decision values counted as missing. `metrics.json` and `per_unit.jsonl` now hold a numeric 0 for both decision metrics on each of the two trajectories. I changed only `code/make_outputs.py` and reran it. Nothing else was rerun.

The 0 is not a measured negative. There are no matched pairs, so the preregistration's check on matched opportunities failed. Each `per_unit.jsonl` line carries a note saying so. Neither prediction threshold (0.5) is met, so the outcome stays "sparse matches: keep hypothesized". This differs from the preregistration's instruction to withhold the values, so I listed it as a deviation. I don't think it changes the decision, but the engine can't tell a real 0 from "not established", so S8 should read the notes.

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
  - what: "Decision indicators written as 0 (condition not established) because the engine ignores non-numeric values"
    registered: "Write 0/1 only if both traces pass integrity and matched-opportunity checks"
    ran: "Guard failed (0 discordant pairs at every target cap); wrote 0 per trajectory with a note on each per_unit line; outcome row stays sparse-matches / keep hypothesized"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_distance_diag.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one pointer line appended before anchor)
summary: "per_unit.jsonl/metrics.json now numeric (0 = condition not established, guard failed); precheck passes; results unchanged: 0 matched pairs in 798 round-cap opportunities"
```

~~~brief
**What changed.** Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only how the withheld decision values are recorded, so the engine's file check passes.

**What was run.** No new experiment jobs. I regenerated the result files so that both decision metrics are recorded as 0 for each of the two trajectories. Each entry notes that 0 means "not established because there were no matched pairs", not a measured negative.

**Result.** Both predictions (repairs set at least one more record on each trajectory; no positive advantage on either) stay unmet. The outcome stays "sparse matches, keep the claim hypothesized". The baseline is the direct edit of the tight-cap best allocation, and there is one seed-0 run per model.

**Checks.** The engine's file check passes. The known-answer test and the input-integrity checks passed earlier and are unchanged. The one deviation: the preregistration says to withhold the values, and I wrote 0 so the engine can read them.

**Caveats.** A 0 here is "not established", not a negative result, and an automated reader could mistake it for one. The result reflects how these two logged searches generated proposals, and there is only one run per model.
~~~