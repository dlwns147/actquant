The readability gate is running: four detached jobs started. Nothing about the research question is measured yet.

The manifest is frozen at 25 eligible configurations, 5, 8, 5 and 7 at cap indices 0, 3, 4 and 6, as the prereg lists. `rashR1` (cap indices 3 and 4) and `jctlsel` (cap index 6) were dropped for having no finite positive J. Knapsack, grid and knapJ rows were excluded by rule. No duplicate allocations were found. The manifest is in `results/manifest.json`.

I added `--dir` and `--idx` options to `t17_passage_order.py` so it can score any archived row, and its output names now carry the bundle range.

The gate scores the first 32 bundles on FP16 and on `s0le` at 4.548, 5.155 and 5.762 GB. The launch script is `code/launch_gate.sh`. The outputs will land in `search/experiments/E-0032/results/gate/` and need copying here.

When the jobs finish, I check FP16 long-arm M against the 0.55–0.97 window. If it passes, I run the 25 configurations on 128 bundles, reusing gate bundles 0–31 for the `s0le` arms. Then I write the verdict-join and bootstrap analysis.

```exec-report
status: running
gpu_h_used: 0.4
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: ["model dtype is bfloat16, not the fp16 reference precision the prereg asks for; A/B logits are computed in float32 from the bf16 final hidden state", "job 1718490 (0.179 GPU-h) came from a foreground submission whose wrapper was killed by the tool timeout; its output is not used"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Manifest frozen (25 eligible configurations); readability gate (FP16 and s0le, 32 bundles) started as 4 detached jobs; full run and analysis not started."
```

~~~brief
**What changed.** E-0032 (passage-order ranking) moved from a one-bundle check to the registered pipeline. The 25-configuration panel is frozen, and the 32-bundle readability gate has been submitted.
**What was run.** No scoring results yet. The panel was built from the archived rows. The gate runs FP16 and the s0le configuration at 4.548, 5.155 and 5.762 GB on 32 document bundles (seed 95).
**Result.** Nothing is measured yet, so all prereg predictions remain open. The panel has 25 configurations: 5, 8, 5 and 7 at the four budgets.
**Checks.** The one-item check and its sanity controls passed earlier. The gate outcome is pending: the run stops as HOLD if FP16 long-arm M falls outside 0.55–0.97.
**Caveats.** The model runs in bfloat16 instead of fp16, with float32 answer logits. The full run, the verdict join and the bootstrap code are still to be done, and the 16 GPU-h cap has not been tested against a full run.
~~~