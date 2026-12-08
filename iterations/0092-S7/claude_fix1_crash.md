No new fix was needed this round. The crash log is from the first one-item pre-run (job `20261204-095701_349639_one_item`, rc 2). There the unmodified probe rejected `--rung` and `--plan-out`.

I fixed that earlier in this experiment by adding `--rung`, `--plan-only` and `--plan-out` to `t14_redund.py`. The one-item smoke run (`results/jobs/*smoke.log`) and the later full runs have used those flags since. All eight later jobs ended with rc 0 in `results/jobs.jsonl`, so I reran nothing. The results and the outcome I verdict are unchanged.

```exec-report
status: done
gpu_h_used: 6.0
results_dir: experiments/E-0027/results
sanity_test_passed: false
infeasible: false
deviations: ["Outcome I per decision rule: gate G0 failed (fp16 pilot 14/16/12 of 30) and G1/G2 failed (KVq_lean mean single-copy exact 0.0 at both rungs); lean arms not extended beyond 30 items; contrast, metrics.json and figures not produced", "Analysis self-test was run directly on the login node, not through the job command", "Crash fix round: the reported crash (unrecognized --rung/--plan-out) was already fixed before the full runs; nothing rerun"]
changed_files_outside_experiment: ["search/tests/rloop/t14_redund.py", "search/tests/rloop/t14_analyze.py (new)"]
summary: "Reported crash was the pre-fix one-item prerun; fixed earlier, all later jobs rc 0; results unchanged: fp16 exact 0.35/0.37/0.3075 over 400 items (needed 0.90), outcome I"
```

~~~brief
**What changed.** Nothing new. The crash reported for E-0027 (second-gold-copy test) was the first one-item pre-run. It failed because the probe did not yet accept the new rung and plan-output flags.
**What was run.** No new runs. I added those flags earlier, and the smoke run and all five full-run jobs have run with them since, each ending with return code 0.
**Result.** Unchanged from the previous report. fp16 exact match over 400 items was 0.350, 0.370 and 0.3075 (required 0.90), and the lean arms failed the pilot accuracy band. This is outcome I, a single seed.
**Checks.** The memory plan check and the repeated-item log-probability check passed. The fp16 accuracy check and the pilot gates failed.
**Caveats.** The strict answer parser likely drives the fp16 failure, as described in the earlier report. The analysis self-test was run directly on the login node, not through the job command.
~~~