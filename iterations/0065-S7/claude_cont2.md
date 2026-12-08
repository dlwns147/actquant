E-0022 is still running. I started no new jobs in this call because the next step is waiting on step 0, and step 0 isn't finished.

- **Replay sanity test:** passed. Knapsack row 7 was scored on 20 archived HELMET-200 items, finished with exit code 0 and used 0.5875 GPU-hours (measured).
- **Step 0 (Slurm job 1714738):** this is the CPU-only job that builds the panels. It is still preparing the first panel's kilt_nq task, about 16% through, with roughly 46 minutes left on that task. The other tasks on both panels still come after it.
- **Waiter:** the waiting script `code/run_phase1b.sh` is still alive. When step 0 writes `results/panels.json` with its checks marked as passed, it will submit the one-item smoke run through the job command.
- **Step 0 compute record:** the process that submitted step 0 was killed when the engine restarted, so step 0 won't get its own row in `results/jobs.jsonl` from that process. It uses no GPU.

I added this status to `exec_report.md` under "Continuation 2".

```exec-report
status: running
gpu_h_used: 0.5875
results_dir: experiments/E-0022/results
sanity_test_passed: true
infeasible: false
deviations: ["Engine restart killed the original driver run_phase1.sh; resumed with code/run_phase1b.sh (same commands). The rloop job wrapper of step-0 Slurm job 1714738 also died, so step 0 (CPU-only, 0 GPU-h) will have no jobs.jsonl row from its wrapper."]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "Replay sanity test passed (rc=0, 0.5875 GPU-h); step 0 (CPU panel prep, Slurm 1714738) still running in P1 kilt_nq; the detached waiter will submit the smoke run when panels.json has checks_ok."
```

~~~brief
**What changed.** The archived replay sanity test for E-0022 (random memory-band allocations against the knapsack allocation on two new six-task panels) passed. The panel build is not finished yet.
**What was run.** The knapsack allocation from row 7 of the table was scored again on 20 archived HELMET-200 items, and its per-item outputs were checked against the archived run. The panel build (step 0) keeps running on CPU and is preparing the kilt_nq task of the first panel.
**Result.** Replay: every per-item check matched. Measured memory of knapsack row 7 is 5,535,126,336 bytes. Measured compute is 0.5875 GPU-hours. There are no allocation-comparison results yet, so none of the predictions can be compared.
**Checks.** All step-0 checks passed earlier: the band draws are uniform, the band count agrees between the two counting methods, the memory model matches on 52 configurations with 0 bytes difference, and all 40 draws fall inside their band. The replay sanity test also passed. Deviation: after the engine restart the driver script was restarted with the same commands.
**Caveats.** The process that submitted step 0 died in the restart, so step 0 has no measured-compute record of its own (it is CPU-only, 0 GPU-hours). The one-item smoke run and the main scoring have not started.
~~~