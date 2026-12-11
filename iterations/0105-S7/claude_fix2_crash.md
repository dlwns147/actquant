The unit-count flag is still open. I changed no results and reran nothing.

**Why it stays open.** The check is `recheck` in `rloop/viz.py`. It reads the first number followed by a unit word in the prereg's Size line, which is "520 seed" (seed evaluations). It then wants 520 per-unit values for each of the three decision indicators. By the prereg's definition, each indicator is one pooled value over one search trace. To reach 520 I would have to repeat or invent values, so I didn't.

**What I did.** The check's own message allows "run the registered size or report the deviation". I added a "Fix round 2" section to `exec_report.md` that explains the mismatch. I carried it as deviation 3 below.

**Mismatch check.** In my reading of the code, `recheck` also compares the verdict it recomputes from `per_unit.jsonl` against `metrics.json`. I didn't re-run the precheck this round, so I haven't seen it confirm they agree.

**For the design owner.** The Size line pairs "520" with "seed evaluations", and the check takes that as the required unit count. Rewording the line to say one unit per indicator would stop the flag.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0034/results
sanity_test_passed: true
infeasible: false
deviations: ["Smoke-test wrapper was stopped by a 10-min shell timeout during cpu_job.sh cleanup (the Python run had finished in 6.6 s); the engine adopted the job as gpus 1 / 0.243 gpu_h, but it ran on the CPU partition with no GPU", "Uniform expectation computed as sum(w_k*(I-s_k))/I instead of (I-sum(w_k*s_k))/I after the smoke test, to remove a -2e-16 rounding artifact (mathematically identical)", "Precheck flags 1 unit per decision indicator vs 520 parsed from the prereg Size line ('520 seed evaluations'); the prereg defines one search trace with one pooled value per indicator, so no units were repeated or invented and the run was not repeated"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py (new)"]
summary: "No rerun: results unchanged (allocation_cover trails score_rank by -35.4 pp overall and -76.8 pp late; overall_no_advantage=1, both margin indicators=0). The unit-count flag is reported as a deviation; the registered design has one trace and one pooled value per indicator."
```

~~~brief
**What changed.** Nothing in the results. The engine's file check again flagged that each of the three decision indicators has 1 unit where it expects 520. I explained the mismatch in the report and did not rerun anything.
**What was run.** The same CPU-only replay of one logged Qwen3-8B compression search as before: five policies each pick 25 of 50 proposals per batch, over 200 batches and ten memory caps.
**Result.** Unchanged. Allocation coverage recovered 35.0% of the available gain overall and 9.1% in late rounds. The score ranker, the best simpler policy, recovered 70.3% and 86.0%. The prereg predicted at least +10 percentage points of advantage over the best rival. Observed: −35.4 points overall and −76.8 points late. The largest overall advantage under any single-round deletion was −18.7 points, which meets the kill condition. This is one search trace, with no seeds to repeat.
**Checks.** All 22 sanity checks passed. The unit-count flag remains open and is reported as a deviation.
**Caveats.** The check takes the 520 in the Size line (seed evaluations) as a required unit count. The design has one pooled value per indicator, so the only way to reach 520 would be invented data. Variation between searches is unknown. The smoke-test job is recorded as using one GPU, but it ran on the CPU partition and used none.
~~~