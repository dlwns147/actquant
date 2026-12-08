I fixed every blocking issue the audit raised. The experiment still stops at the sensitivity gate: even with the corrected, as-registered analysis, no planted cutoff effect up to 40 percentage points reaches 80 % power. No configuration was scored on the task, so C-0040 is still untested.

**Fixes**
- **Predictor:** discovery, fitting and prediction now use the registered predictor: the largest shortfall below the cutoff across the selected modules, with one coefficient that cannot go negative. A new known-answer case shows it gives a different answer from a sum. On noiseless data the max model has zero held-out error, while a sum model fitted to the same data has about 1.0.
- **Cutoff:** each candidate cutoff now needs configurations below, at and above it in both splits. With widths of 2, 3 and 4 bits, only the 3-bit cutoff qualifies. The resulting module lists match the sealed design, so the design was not regenerated and its hash is unchanged.
- **Leave-one-out:** the intercept and the constrained coefficient are now refitted inside each fold. The fast calculation matches explicit per-fold fits to about 6e-16.
- **Known-answer checks:** all pass at both budgets. They now also run the full bootstrap decision. One definition changed: a "threshold win" now means beating both controls. Under the old criterion (point gain over raw widths alone), the raw-width control would have counted as a win at 5.762 GiB.
- **Figure:** relabelled as a simulation of the corrected analysis. Each curve is named by its lower-bound event, and the null no longer shows module recovery.
- **Compute records:** reconstructed from the start/end time markers in the job logs, because `sacct` is root-only on this cluster. The real GPU total is 0.19 GPU-hours, all from the smoke test. The 0.105 GPU-hours recorded for the nine discovery jobs was queue time: those jobs never started. I left `jobs.jsonl` unedited and put the corrected totals in `results/provenance.json` and the report.
- **Smaller code fixes:** the probe now resumes only rows from the same scorer and manifest, and sets eval mode. The fit and evaluation readers now reject duplicate or missing rows.
- **Not done:** I did not rerun the corrected smoke test or record model and tokenizer versions. Both matter only once GPU scoring resumes.

**Rerun sensitivity grid:** 100 simulated runs per cell (up from 24), plus a new 40 pp cell to look for where 80 % power is reached.

| Planted extra wrong answers | 5.155 GiB: both bounds > 0 | 5.762 GiB: both bounds > 0 |
|---|---|---|
| 0 (null) or 10 pp raw-width effect | 0 / 100 | 0 / 100 |
| 10 pp | 1 % | 4 % |
| 20 pp | 21 % | 8 % |
| 40 pp | 62 % | 12 % |

The planted module is picked in 99–100 % of runs from 20 pp upward. Facts relevant to low power, recorded without interpretation:
- At 5.762 GiB, an eligible module is at 2 bits in a median of only 3 of the 16 held-out configurations.
- Even on noiseless data, only 1 of 3 planted single-module cases at 5.762 GiB clears both bootstrap bounds.
- On 16 configurations, only 15–37 % of module pairs have a unique crossing pattern.

All outputs are in `experiments/E-0009/`. The round-0 results are kept in `results/round0/`. I also changed six scripts under `search/tests/rloop/`, listed in the report.

```exec-report
status: done
gpu_h_used: 0.19
results_dir: experiments/E-0009/results
sanity_test_passed: true
deviations:
  - "Stopped at the sensitivity gate before GPU scoring (prereg rule: structural failure goes back to design); no discovery or hold-out responses, no s0le crossing inspection."
  - "Cutoff set reduced to 3 bits only, as forced by the below/at/above support rule with widths {2,3,4}; a nonempty model requires a strictly positive full-data coefficient."
  - "Known-answer 'threshold win' redefined as beating both controls (both point gains > 0 or both simultaneous lower bounds > 0); the two-module max case uses a pair with a unique discovery crossing pattern."
  - "Simulation uses 100 runs per cell (round 0: 24) and adds a 40 pp knee cell; noise scales are assumptions; joint four-bound success was not simulated."
  - "Smoke test not rerun after the stop-token fix; K/V group size fixed at 128; Bonferroni percentile intervals; design reads the s0le allocation only for a non-identity check."
  - "Compute reconciled from in-allocation log markers (sacct is not permitted); jobs.jsonl left unedited and records 0.105 GPU-h of queue time for discovery jobs that never started."
changed_files_outside_experiment:
  - search/tests/rloop/e0009_lib.py
  - search/tests/rloop/e0009_sim.py
  - search/tests/rloop/e0009_known.py
  - search/tests/rloop/e0009_fit.py
  - search/tests/rloop/e0009_eval.py
  - search/tests/rloop/e0009_probe.py
  - search/tests/rloop/e0009_design.py
summary: "The corrected, as-registered max-shortfall analysis passes all known-answer checks but still fails the sensitivity gate: no planted knee up to 40 pp reaches 80% power (max per-budget success 62% at 5.155 GiB, 12% at 5.762 GiB; 0/100 false positives); no GPU scoring; 0.19 GPU-h total."
```

~~~brief
**What changed.** The audit found that round 0 simulated a different analysis from the one preregistered. The preregistered analysis has now been implemented and re-simulated, and it still cannot detect a planted cutoff effect reliably. With 40 percentage points (pp) of extra wrong answers below the cutoff, it succeeds in 62 % of simulated runs at 5.155 GiB and 12 % at 5.762 GiB, against the 80 % required.

**What was run.** All of it was CPU-only work on the already sealed set of 64 compressed configurations, with no model inference.
- **Analysis fixes.** The predictor is now the largest shortfall below a 3-bit cutoff across up to three modules, with one coefficient that cannot go negative. The 4-bit cutoff was dropped because no configuration lies above it. Leave-one-out selection now refits the model inside each fold.
- **New known-answer checks.** These include a case that tells a maximum apart from a sum.
- **Rerun simulation.** Simulated wrong answers (100 runs per setting) were analysed end to end: discovery on 16 configurations, a frozen held-out test on 16 others, and simultaneous bootstrap lower bounds. The comparison is a planted cutoff effect against two cases where no cutoff should win: a mean-only null and a smooth raw-width effect.

**Result.** The preregistered design needs about 80 % power at the planted effect size. No planted size up to 40 pp reaches it.

| Planted extra wrong answers | 5.155 GiB success | 5.762 GiB success |
|---|---|---|
| 0 (null) | 0 of 100 | 0 of 100 |
| 10 pp smooth raw-width effect | 0 of 100 | 0 of 100 |
| 10 pp cutoff effect | 1 % | 4 % |
| 20 pp cutoff effect | 21 % | 8 % |
| 40 pp cutoff effect | 62 % | 12 % |

The planted module is chosen in 99–100 % of runs from 20 pp upward. The full decision needs success at both budgets, so its rate is at most 12 % even at 40 pp.

**Checks.** All new known-answer checks pass.
- **Noiseless planted cutoff.** The exact module and cutoff were recovered in 6 of 6 cases.
- **Two-module case.** Both modules were recovered at both budgets. A sum model fits it worse on held-out data.
- **Controls.** Neither control produced a false threshold win.
- **Leave-one-out.** The fast calculation matches explicit per-fold fits to about 1e-15.
- **Compute.** Rebuilt from the job logs: 0.19 GPU-hours, all from the smoke test. The nine discovery GPU jobs never started. The 0.1 GPU-hours the job wrapper recorded for them was time spent waiting in the queue.

**Caveats.**
- The simulation's noise levels are assumptions, and the joint result across both budgets was not simulated directly.
- At 5.762 GiB the base wrong rate is 1.2 %, close to the FP16 ceiling. There, each module sits below the cutoff in only about 3 of the 16 held-out configurations.
- The smoke test was not rerun after the stop-token fix.
- No task responses exist, so C-0040 (crossing a few module precision thresholds causes benchmark damage) is still untested by this experiment.
~~~