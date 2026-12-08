I wrote the two missing files, but I kept `sanity_test_passed: false` because the fp16 accuracy sanity check really did fail. That means the first blocking issue (the report must say the sanity test passed) is not fixed.

- **Files written:** `results/metrics.json` and `results/per_unit.jsonl`.
- **What they hold:** exact match per condition for fp16 over 400 items, and for W_lean and KVq_lean at rung A over the 30 pilot items only.
- **Contrast scalars:** computed on the 30-item rung A pilot, saved in `results/pilot_rungA_contrast.json`.

  | scalar | value |
  |---|---|
  | `reversal_resolved` | 0 |
  | `interaction_dist_lo` | 0.117 |
  | `interaction_abs_hi` | 0.367 |

  These are not the registered 400-item contrast, because the gate stopped the run. In this pilot KVq_lean scores 0.0, so they must not be read as a promote or kill. The decision stays outcome I.
- **Precheck:** after the fix it lists only a size deviation. The contrast has 1 unit and 30 items, against the registered size. I've recorded that in `exec_report.md`.
- **Sanity flag:** fp16 exact match was 0.350, 0.370 and 0.3075, against the required 0.90. Checks (b) to (f) passed. I did not set the flag to true to satisfy the engine check. If you want the flag to track only the pipeline's own known-answer tests, say so and I'll change it.
- **Where I ran things:** the contrast and file-writing step ran directly on the login node, not through the job command.

```exec-report
status: done
gpu_h_used: 6.0
results_dir: experiments/E-0027/results
sanity_test_passed: false
infeasible: false
deviations: ["Outcome I per decision rule: gate G0 failed and G1/G2 failed; lean arms not extended beyond 30 items", "metrics.json contrast scalars come from the 30-item rung A pilot, not the registered 400 items; precheck lists the size shortfall", "Analysis and file writing ran on the login node, not through the job command", "Sanity (a) failed: fp16 exact 0.35/0.37/0.3075 vs 0.90 required, so sanity_test_passed is false"]
changed_files_outside_experiment: ["search/tests/rloop/t14_redund.py", "search/tests/rloop/t14_analyze.py (new)"]
summary: "metrics.json and per_unit.jsonl written from fp16 (400 items) and 30-item pilots; contrast is pilot-only (reversal 0, dist_lo 0.117, abs_hi 0.367); outcome I stands, sanity (a) failed"
```

~~~brief
**What changed.** E-0027 (second-gold-copy test) now has its metrics files, built from the pilot data. The outcome is still inconclusive.
**What was run.** No new model runs. I wrote the result files from existing rows. fp16 exact match covers 400 items. The two compressed arms at the first memory budget cover 30 pilot items.
**Result.** fp16 exact match was 0.350, 0.370 and 0.3075 across the three conditions, against the required 0.90. The pilot gap between the cache-lean and weight-lean arms was −0.300 for one copy and −0.533 for two copies (30 items, one seed). The cache-lean arm scored 0.0 throughout. The sign did not reverse, so `reversal_resolved` is 0.
**Checks.** Pipeline checks passed. The fp16 accuracy check and the pilot gates failed, so the sanity flag stays false.
**Caveats.** The contrast values come from only 30 pilot items at a budget where the cache-lean arm is at its floor, and from a gate-failed setting. They must not be read as a verdict. The precheck still reports the size shortfall against the registered 400 items.
~~~