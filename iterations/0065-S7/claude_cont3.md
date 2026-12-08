E-0022 is still running and no new results have come in since the last call. Step 0 (building the two test panels on CPU, Slurm job 1714738) is still preparing the kilt_nq task of panel P1, so `results/panels.json` doesn't exist yet.

The engine woke me straight away because step 0 was submitted before this call and its tracking process died in the engine restart. To stop that, I submitted a small CPU-only placeholder job through the job command: `code/wait_step0.sh` (Slurm job 1715366, no GPU). It does no work and ends when step 0 finishes, so the engine now has something to wait on without calling me again. The script that launches the one-item smoke run once step 0 passes its checks (`code/run_phase1b.sh`, pid 588333) is still alive. The interim notes are in `experiments/E-0022/exec_report.md`.

```exec-report
status: running
gpu_h_used: 0.5875
results_dir: experiments/E-0022/results
sanity_test_passed: true
infeasible: false
deviations: ["Engine restart killed run_phase1.sh; resumed with code/run_phase1b.sh (same commands).", "Step-0 Slurm job 1714738 has no jobs.jsonl row from its own wrapper (wrapper died in the restart); CPU-only, 0 GPU-h.", "Added CPU-only placeholder job code/wait_step0.sh (Slurm 1715366, --gpus 0) so the engine waits for step 0; it computes nothing."]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "Step 0 (panel build, CPU) still running in P1 kilt_nq prep; replay sanity passed earlier (0.5875 GPU-h); CPU placeholder job 1715366 submitted so the engine waits for step 0; smoke and main scoring not started."
```

~~~brief
**What changed.** No new results since the last call. The panel-building step on CPU is still running, so the smoke run and the main scoring have not started.
**What was run.** Nothing new was computed. I submitted a CPU-only placeholder job (no GPU) that ends when the panel build finishes, so the engine waits for it instead of calling the executor over and over.
**Result.** No new numbers. Earlier, the archived replay sanity test passed: knapsack row 7 on 20 archived HELMET-200 items, 0.5875 GPU-hours measured.
**Checks.** The replay sanity test and all the step-0 sampling checks passed earlier. Two deviations: after the engine restart the phase-1 launcher was restarted with the same commands, and this placeholder wait job was added.
**Caveats.** The panel-build job lost its tracking process in the engine restart, so it has no measured-compute record of its own. It uses no GPU.
~~~