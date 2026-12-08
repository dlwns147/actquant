I fixed the one blocking audit issue, which was in the figure only. No experiment job was rerun and no result numbers changed. The engine's precheck passes.

- **Figure script:** I rewrote `experiments/E-0021/code/fig_grid_caps.py` and regenerated `results/figures/grid_caps.png` (107 KB) from the existing `results/selections.csv` and `results/grid_rows.json`. It now has three panels:
  - **(a)** all 520 grid rows over the full memory range (4.32–6.38 GiB), with a marker for each of the 10 budget caps and both sets of selections. The 4.548 and 4.750 GiB picks that the old figure hid are now shown.
  - **(b)** signed slack (cap minus memory, MiB) for each pick at each budget.
  - **(c)** the signed score difference between the hard-cap pick and the historical pick at each budget.
- **Figure caption:** the caption and reading guide in `results/figures.yaml` now say the score difference depends on the budget. The hard-cap pick scores lower at 4.548 and 6.165 GiB and higher at the other 8 budgets.
- **Report:** `exec_report.md` now includes that score comparison and an "Audit round 0 fix" section.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0021/results
sanity_test_passed: true
infeasible: false
deviations: ["Foreground sbatch --wait call was killed by the tool timeout during container cleanup; the engine adopted the finished job (1714686, rc 0). Its jobs.jsonl row records gpus 1 / gpu_h 0.285 by default, but the job ran on the CPU partition with 0 GPUs.", "The one-item check ran on the login node, as the prereg's one-item command specifies.", "Audit round 0: figure regenerated from existing results (full memory range, per-budget cap markers, signed slack, signed J difference); no experiment rerun."]
changed_files_outside_experiment: ["search/tests/rloop/grid_cap_replay.py", "search/PROJECT.md"]
summary: "Historical grid replay reproduced all 10 archived picks, and all 10 are over their cap (slack -5.5 to -27.3 MB). The hard-cap rule found an eligible grid row at all 12 caps. The figure was regenerated to show the full memory range and the score differences, which go in both directions depending on the budget."
```

~~~brief
**What changed.** The E-0021 figure (grid replay and hard-cap picks) now shows the full memory range and all selections, and correctly shows that the score difference between the two rules depends on the budget. No result numbers changed.
**What was run.** No new experiment. The plotting script was rewritten and rerun on the saved results. It shows all 520 grid architectures with every budget cap marked, how far each pick is under or over its cap, and the signed score difference between the hard-cap pick and the archived pick at each budget.
**Result.** All 10 archived picks are over their cap by 5.3 to 26.1 MiB. All hard-cap picks are at or under their cap. The hard-cap pick has a lower stored calibration score (lower is better) at 4.548 GiB (0.138672 vs 0.139435) and 6.165 GiB (0.009695 vs 0.009720), and a higher score at the other 8 budgets. At the two main caps it is 0.044205 vs 0.042030 at 5.155 GiB and 0.017532 vs 0.017105 at 5.762 GiB. This is one deterministic enumeration, so there are no seeds.
**Checks.** The engine's file precheck passes. The earlier replay checks (all 10 archived picks reproduced, fixtures and integrity checks) are unchanged.
**Caveats.** The job record lists 0.285 GPU-hours, but the job used no GPU because it ran on the CPU partition. The code version used for the original November picks can only be identified by file hashes, not by a git commit.
~~~