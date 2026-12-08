E-0022 is done. None of the 20 random allocations per budget matched or beat the knapsack on the first fresh panel (600 items), at 5.155 GiB or at 5.762 GiB. So nothing needed re-scoring on the second panel. All sanity tests passed, and the engine's precheck passed.

- **Result:** draw minus knapsack, as a six-task mean, ran from −0.273 to −0.138 at 5.155 GiB and from −0.180 to −0.037 at 5.762 GiB. The C-0038 kill flag is 1: zero winners at both budgets, and that held in 99.75% of 2,000 item resamples. The C-0046 kill flag is 0.
- **json_kv failures:** 70.3% of failed outputs were near-misses of the correct value, and 5.8% were another record's value.
- **Compute:** 26.39 GPU-h measured, against a 45 GPU-h hard stop.
- **Deviations:** two CPU-only jobs have no compute record after engine restarts. The second panel was not scored because there were no candidates to confirm. The analysis ran locally rather than through the job command.

Everything is in `experiments/E-0022/`: the full report is `exec_report.md`, and the analysis output is `results/analysis/analysis.json`.

```exec-report
status: done
gpu_h_used: 26.39
results_dir: experiments/E-0022/results
sanity_test_passed: true
infeasible: false
deviations: ["Engine restarts killed local launchers (run_phase1.sh, run_phase1b.sh); resumed with the same commands.", "Step-0 Slurm job 1714738 and CPU-only placeholder job code/wait_step0.sh (Slurm 1715366) lost their rloop-job wrappers, so they have no jobs.jsonl rows; both 0 GPU-h.", "No P2 scoring (not even the knapsacks): zero apparent winners on P1, so there were no nominees to replicate.", "CPU analysis (e0013b_analyze.py) run locally, not through the job command."]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "P1 complete (42 configs + 1 repeat, 600 items each): W=0 of 20 at 5.155 and 5.762 GiB (joint bootstrap reproduction 0.9975) -> c0038_refuted_flag=1, c0046_refuted_flag=0, c0038_supported_flag=0; json_kv near-miss share 0.703, rival-value share 0.058; all sanity tests pass; 26.39 GPU-h measured."
```

~~~brief
**What changed.** E-0022 (random memory allocations versus the knapsack at equal memory) finished. None of the 40 random allocations (20 per budget) scored as well as the knapsack on 600 fresh items, at 5.155 gibibytes or at 5.762 gibibytes.
**What was run.** For each budget, 20 compression allocations were drawn at random. Each spends within 0.05 gibibytes below the budget. They were scored on Qwen3-8B on a new, self-built set of 600 items (100 per task over six tasks), against the knapsack allocation for the same budget on the same items. The plan was to re-score any allocation that tied or beat the knapsack on a second, separate item set. No allocation qualified, so the second set was not scored.
**Result.** Winners: 0 of 20 at each budget. The prereg's refutation of "at least 10% of random allocations match the knapsack" needed 0 at both budgets, repeated in at least 80% of item resamples. Observed: 99.75% of 2,000 resamples. The upper bound on the share of winners is 13.9% per budget (95% one-sided). Gap from random allocation to knapsack, as a six-task average score: from −27.3 to −13.8 points at 5.155 gibibytes, and from −18.0 to −3.7 points at 5.762 gibibytes. "At most 1% are winners" was not refuted, because there were 0 confirmed winners where at least 2 were needed. For failed answers on the key-value lookup task, 70.3% were near-misses of the correct value (predicted above 50%) and 5.8% were another record's value (rival-hypothesis threshold 25%).
**Checks.** All sanity tests passed. The self-comparison gave exactly 0. A planted +2-point effect was recovered inside its interval. One allocation run twice gave identical outputs on 600 of 600 items. The archived replay matched. The item sets were reproducible and did not overlap. Deviations: engine restarts meant launchers were restarted, and two CPU-only jobs have no compute record. The second item set was not scored because there was nothing to confirm. The analysis ran locally.
**Caveats.** One scoring seed only. There are 20 allocations per budget, so a winner share up to 13.9% cannot be ruled out, and this run does not show that no winner exists. Compute was 26.39 graphics-processor hours, against a 45-hour hard stop.
~~~