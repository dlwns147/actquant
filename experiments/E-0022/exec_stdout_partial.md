E-0022 is now in its main scoring run: 15 GPU jobs are launched and running detached. Step 0 (building the two test panels on CPU) passed all its checks, and the one-item smoke run passed.

- **Step 0:** both panels are built, with 600 items each (100 per task across 6 tasks). Rebuilding the first panel gave the same hash, nothing overlaps the archived HELMET-200 items, and the two panels share nothing (`results/panels.json`).
- **Smoke run:** knapsack row 7 on one item per task produced 6 rows with every field the prereg expects. Memory is 5,535,126,336 bytes, the same as in the replay test. Model setup took 445 s and scoring the 6 items took 16 s.
- **Main run:** `code/launch_scoring.py p1` started 15 jobs on A100-80GB. 14 of them score 3 configurations each: knapsack rows 7 and 13 plus the 40 random draws. The last one repeats one draw to check determinism.
- **Two jobs may have no compute record:** the step-0 job and the placeholder wait job lost their tracking processes in the engine restart. Both ran on CPU only, so no GPU time is missing.
- **Not yet done:** the analysis of the first panel, re-scoring the apparent winners on the second panel, metrics, figures and the precheck. I'll do these after the engine's wait.

```exec-report
status: running
gpu_h_used: 0.8
results_dir: experiments/E-0022/results
sanity_test_passed: true
infeasible: false
deviations: ["Engine restarts killed the local launchers (run_phase1.sh, then run_phase1b.sh); runs resumed with the same commands.", "Step-0 Slurm job 1714738 and the placeholder wait job 1715366 lost their rloop-job wrappers in restarts, so they may lack jobs.jsonl rows; both CPU-only (0 GPU-h).", "Added CPU-only placeholder job code/wait_step0.sh so the engine waited for step 0; it computes nothing."]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "Step 0 ALL OK (P1/P2 600 items each, disjoint, deterministic); smoke knap7 m=1 passed with all fields; 15 P1 scoring jobs (42 cfgs + 1 repeat) launched detached on A100-80GB."
```

~~~brief
**What changed.** Both fresh item panels are now built and passed their checks, the one-item smoke run worked, and the main scoring on the first panel has started. There are no results on random draws versus the knapsack yet.
**What was run.** The CPU step built two separate sets of fresh items, 100 per task across 6 tasks, 600 items per set. It also confirmed that rebuilding gives the same set and that no item overlaps the old HELMET-200 items. Knapsack row 7 was then scored on one item per task. After that, 15 GPU jobs were started to score knapsack rows 7 and 13 and the 40 random allocations (20 per budget, 5.155 and 5.762 gibibytes) on the first panel, plus one repeat of a single draw to check determinism.
**Result.** No comparison numbers yet. In the smoke run, knapsack row 7 used 5,535,126,336 bytes, the same as in the earlier replay test, and every output field the prereg requires was present.
**Checks.** The panel checks passed (same result on rebuild, no overlap, the two panels share nothing). The smoke run passed. The archived replay test had already passed. Deviations: after engine restarts the launchers were restarted with the same commands, and a CPU-only placeholder job was added so the engine would wait for the panel build.
**Caveats.** The panel-build job and the placeholder job lost their tracking processes in engine restarts, so they may have no compute record of their own. Neither used a GPU.
~~~