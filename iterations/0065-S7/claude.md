Still running after the engine restart, with nothing scored yet.

- **Step 0 (Slurm job 1714738):** survived the restart. It is still in the fresh-key inventory: about 8,900 s (roughly 2.5 h) in at the restart, re-hashing archived prompts. The restart killed my local driver script, so I replaced it with `code/run_phase1b.sh`.
- **Archived-replay sanity test (job 1715188):** submitted.
- **One-item smoke run:** a detached waiter submits it once step 0 writes `results/panels.json` with all checks OK. If step 0 fails its checks, the smoke run is not submitted.

The main scoring on the first panel is not launched yet; it starts after I've checked the smoke output.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0022/results
sanity_test_passed: false
infeasible: false
deviations: ["Step 0 builds the full panels (--max_m 100, which contains the m=1 prefix) before the one-item smoke run, instead of a separate --max_m 1 build", "json_kv P2 = the 24 remaining panel-eligible fresh clusters + regenerated items (seed 2026120460) to reach 100", "Engine restart killed the local driver; the step-0 Slurm job continued and the remaining phase-1 jobs were resubmitted by code/run_phase1b.sh"]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "Step-0 panel build (job 1714738) is still in the fresh-key inventory; archived replay sanity job 1715188 submitted; smoke run is queued to start once the panels pass their checks; no configuration scored yet."
```

~~~brief
**What changed.** Nothing new is measured since the last report. The engine restart interrupted the local control script; the panel-building job on the cluster kept running and the remaining checks were resubmitted.
**What was run.** The CPU setup job is still rebuilding the list of never-used test items, which is the slowest step because it re-hashes the archived prompts. The replay test has been submitted: it reruns the knapsack configuration on 20 archived items and checks the outputs match the stored ones token for token. The one-item smoke run starts automatically once the panels pass their checks.
**Result.** No scores yet. The sampler results from the previous report still stand: every draw falls inside the 0.05 GiB band below each budget, and its memory matches the project's own calculation exactly.
**Checks.** Sampler checks passed earlier. Still pending: the panel overlap and determinism checks, the replay test, the smoke run, and the score-level tests (determinism, self-comparison and planted effect).
**Caveats.** Rebuilding the fresh-item list takes hours (about 2.5 hours so far), which delays everything after it. If the panel checks fail, the smoke run is not started and the experiment ends inconclusive.
~~~