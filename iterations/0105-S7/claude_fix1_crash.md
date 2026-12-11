The precheck still fails, and I didn't fix it. The blocker is a mismatch with the prereg's Size line, not a defect in the run. The prereg's own text allows reporting a deviation as the alternative, and I did that.

- **The flag:** each of the three decision indicators has 1 unit, and the check expects 520.
- **Why 1 is the registered size:** the prereg defines one search trace with one pooled value per indicator. The 520 counts the seed evaluations, which the sanity check `seed_rows_520` confirms. I couldn't reach 520 units without making them up, so I didn't.
- **What I changed:** I added a "Fix round 1" section to `exec_report.md` with this explanation. The results and `metrics.json` are unchanged, and I didn't rerun any jobs.
- **Where the finer detail is:** `results/per_unit.jsonl` holds 39 overall and 13 late deletion rows, plus the per-policy pooled recoveries.

The engine will probably keep flagging this unless it accepts the reported deviation. The design owner could also change the Size line to say one unit per indicator.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0034/results
sanity_test_passed: true
infeasible: false
deviations: ["Smoke-test wrapper was stopped by a 10-min shell timeout during cpu_job.sh cleanup (the Python run had finished in 6.6 s); the engine adopted the job as gpus 1 / 0.243 gpu_h, but it ran on the CPU partition with no GPU", "Uniform expectation computed as sum(w_k*(I-s_k))/I instead of (I-sum(w_k*s_k))/I after the smoke test, to remove a -2e-16 rounding artifact (mathematically identical)", "Precheck flags 1 unit per indicator vs 520 from the Size line; the prereg defines a single search trace with single pooled indicators (520 = seed evaluations), so no artificial units were added and the run was not repeated"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py (new)"]
summary: "No rerun: results unchanged (allocation_cover trails score_rank by -35.4 pp overall and -76.8 pp late; overall_no_advantage=1, both margin indicators=0). The unit-count flag is reported as a deviation because the registered design has one trace and one value per indicator."
```

~~~brief
**What changed.** Nothing in the results. The engine's file check flagged that each decision indicator has 1 unit where the prereg's Size line says 520. I explained this in the report and did not rerun anything.
**What was run.** The same CPU-only replay of one logged Qwen3-8B compression search as before: five policies each pick 25 of 50 proposals per batch, over 200 batches and ten memory caps.
**Result.** Unchanged. Allocation coverage recovered 35.0% of the available gain overall and 9.1% in late rounds. The score ranker, the best simpler policy, recovered 70.3% and 86.0%. The prereg predicted at least +10 percentage points of advantage. Observed: −35.4 points overall and −76.8 points late. The largest overall advantage under any single-round deletion was −18.7 points, which meets the kill condition. This is one search trace, with no seeds to repeat.
**Checks.** All 22 sanity checks passed. The unit-count flag remains open and is reported as a deviation.
**Caveats.** The prereg defines one trace and one pooled value per indicator, so 520 units cannot be produced honestly. The 520 is the number of seed evaluations, which were checked. Variation between searches is unknown. The smoke-test job is recorded as using one GPU, but it ran on the CPU partition and used none.
~~~