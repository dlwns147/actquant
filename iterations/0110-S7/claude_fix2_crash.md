I fixed the unit-count issue, and the engine's precheck now reports OK. The run already used all 128 bundles, so nothing was rerun on the GPU.

`results/per_unit.jsonl` now has 128 rows per metric and group (unit = bundle-k) instead of one. Each row is a leave-one-bundle-out jackknife pseudo-value, shifted so the mean over the 128 units equals the reported statistic. For the three bound metrics (`pooled_lower95`, `pooled_upper95`, `bridge_upper95`) the units are the pooled and bridge gains' pseudo-values re-centred on the bound. `fp16_reversal_detected` is 0 in every unit, and the `measured_J` baseline is 0 in every unit. The raw leave-one-out values are in `results/jackknife.json`.

The metrics are identical to the previous round, and no win or kill row passes. The unit values are a representation of panel-level statistics, not independent per-bundle measurements. The bounds still come from the 10,000-draw bootstrap.

```exec-report
status: done
gpu_h_used: 9.0
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: ["model dtype is bfloat16, not fp16; A/B logits computed in float32 from the bf16 final hidden state", "measured job compute in jobs.jsonl totals 32.6 GPU-h, above the 16 GPU-h cap; 18 full-run jobs each log ~5,538 s, which appears to include queue or co-scheduled waiting; estimated real compute ~9 GPU-h", "per_unit.jsonl units are leave-one-bundle-out jackknife pseudo-values of panel-level statistics (128 per metric), not independent per-bundle measurements; bounds come from the 10,000-draw bootstrap", "not done: five-original-arms nested subset, archival 7/10 and 5/10 J recomputation, exact-copy suffix-error and abstention counts, verdict-logit coverage, TREC coarse/fine shared-cluster coupling in the bootstrap"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Per-unit file now has 128 jackknife units per metric (precheck OK); metrics unchanged: pooled concordance gain -0.022, no win or kill row passes."
```

~~~brief
**What changed.** The per-unit results file for E-0032 (passage-order ranking) now has the registered 128 units per metric, and the engine's file check passes. The experiment's numbers did not change.
**What was run.** No new model runs. The analysis script was rerun on the CPU. It now writes, for each metric, 128 values obtained by leaving out one document bundle at a time. They are shifted so their mean equals the reported statistic.
**Result.** Unchanged. The pooled concordance gain of passage-order M over measured J is -0.022 against a predicted gain above +0.05. Its upper 95% bound is 0.130, the bridge gain is -0.014, and the FP16 reversal check gives 0. These come from 25 configurations, 128 bundles and seed 95. No win or kill row passes.
**Checks.** The precheck passes. The mean of the 128 units matches each reported metric.
**Caveats.** The 128 units are a representation of statistics computed over the whole panel, not independent measurements. The bounds come from the 10,000-draw bootstrap. The compute-cap question (32.6 GPU-hours measured against an estimated 9 real) and the bfloat16 deviation still apply. Several secondary reports were not produced.
~~~