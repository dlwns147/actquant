I wrote the missing runner and replayed both logged search trajectories at the two main memory caps (5.155 and 5.762 GiB). It found no usable pairs: 0 in all 798 round-and-cap slots on the Llama and Qwen3 trajectories. So the experiment can't say whether repairing the larger-cap best allocation beats editing the tight-cap one. The sanity test and all input checks passed.

The engine's precheck still fails on one point. The preregistration says the two 0/1 decision values may only be written when both trajectories have at least one pair where the two arms disagree on setting a record. Neither does, so I left those values empty in `metrics.json` and as null in `per_unit.jsonl`, each with a reason. The precheck wants numbers and still reports "per_unit.jsonl is missing". The engine may send the run back over this, and someone needs to decide whether a withheld outcome should pass.

Why there are no pairs: no round on either trajectory produced a proposal within the tight cap that differs from either best allocation in exactly one setting. The closest proposals were 11–24 settings away on Llama and 2 on Qwen3. Only three Qwen3 proposals were one setting from the larger-cap best allocation, and all three were over the tight cap. I ran a separate distance check to confirm this is how the logged searches behaved, not an encoding bug.

Files I created or changed outside the experiment folder:
- `search/tests/rloop/cross_cap_repair_replay.py` (the runner)
- `search/tests/rloop/cross_cap_repair_distance_diag.py` (the distance check)
- one pointer line added to `search/PROJECT.md`, as the directives require

The full report with exact commands is in `experiments/E-0041/exec_report.md`.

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
summary: "0 matched pairs in 798 round-cap opportunities (Llama 199 rounds, Qwen3 200 rounds, caps 5.155 and 5.762 GiB): no within-cap child is one edit from either incumbent; sanity and integrity checks pass; decision indicators withheld (sparse-match outcome)"
```

~~~brief
**What changed.** E-0041 (one-edit repair from the next larger memory cap) ran and found no usable comparisons. In 798 round-and-cap slots across the two logged search runs, no proposal was a single setting change from the best allocation at either cap. The record comparison is therefore empty and the decision is withheld.

**What was run.** The run replayed the stored Llama-3.1-8B search (199 rounds) and the stored Qwen3-8B search (200 rounds) at 5.155 and 5.762 GiB. In each round it looked for two proposals with exactly the same byte count. One had to be a single setting change from the best allocation at the next larger cap that brings it under the tight cap. The other had to be a single setting change from the best allocation at the tight cap. The plan was to compare how often each set a new best calibration score.

**Result.**
- Matched pairs: 0 on both trajectories (one seed-0 run per model).
- Net record difference: 0, including after removing any single round.
- No round had a within-cap proposal one setting away from either best allocation. The closest proposals were 11 to 24 settings away for Llama and 2 for Qwen3.
- Only 3 Qwen3 proposals were one setting from the larger-cap best allocation, and all three exceeded the tight cap.
- Both predictions (win: repairs set at least one more record on each trajectory; kill: no positive advantage on either trajectory) are withheld, because the preregistration requires at least one pair with differing record outcomes at each cap.

**Checks.**
- The known-answer test passed. A planted pair matched, a child one byte over the cap or with a second changed setting was discarded, and swapping the scores kept the same pair and reversed the difference.
- All input checks passed, including reproducing the memory of the 10 reference allocations.
- Deviations: an extra read-only check of the 520 seed rows against the seed file, and an extra edit-distance diagnostic.
- The engine's file check reports the per-item results as missing, because the preregistration forbids writing 0/1 decision values here.

**Caveats.**
- The empty result describes how these two logged searches generated proposals: they almost never made single-setting edits of the best allocations. It says nothing about whether repair would help in a search that does make such edits.
- There is only one run per model.
~~~