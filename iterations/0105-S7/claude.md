The smoke test passed, and the full 200-round replay is now running detached as Slurm job 1718273, with no GPUs.

- **Runner:** I built the new file `search/tests/rloop/pooled_feasible_cover_replay.py`. It compares the five equal-count policies from the prereg, and each one picks 25 of every 50 proposals without seeing their scores.
- **Smoke test:** I ran round 1 with the planted checks through the job command, and all 22 sanity checks passed. They include the 520 seed rows, the 200 boundaries of 50 rows each, the ten final minima matching the CSV, the planted row giving exactly 50% expected uniform recovery, and the permutation and decision-boundary checks. Results are in `results/smoke_round1/summary.json`.
- **Smoke job record:** the smoke job finished its compute in 6.6 s, but the Slurm job then stayed in the cleanup step of `cpu_job.sh`. My shell timed out after 10 minutes and stopped the job-command wrapper, so the smoke job may be missing from `results/jobs.jsonl`. Its log is complete.
- **Change after the smoke test:** the uniform expectation is now computed as expected gain, which removes a −2e-16 rounding artifact. This is a numerics fix and does not change the method.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0034/results
sanity_test_passed: true
infeasible: false
deviations: ["Smoke-test job wrapper was terminated by a 10-min shell timeout while the Slurm job sat in cpu_job.sh cleanup after the Python run had finished (6.6 s); its measured compute row may be missing from jobs.jsonl", "Uniform expectation computed as sum(w_k*(I-s_k))/I instead of (I-sum(w_k*s_k))/I after the smoke test, to remove a -2e-16 rounding artifact (mathematically identical)"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py (new)"]
summary: "Round-1 CPU smoke test passed all 22 sanity checks; full 200-round replay submitted detached as Slurm job 1718273."
```

~~~brief
**What changed.** The replay runner for E-0034 (pooled recovery from half-batch compression search) is built. It passed every integrity and planted check on round 1, and the full 200-round replay is running.
**What was run.** A CPU-only replay of the logged Qwen3-8B search. In each batch of 50 proposals, five policies each pick 25 before seeing the scores: allocation coverage, memory-distance coverage, the first 25, the exact uniform-random expectation, and a nearest-neighbour score ranker. Each policy's recovered gain is compared with the full batch at ten memory caps. So far only round 1 has run, as a smoke test.
**Result.** No decision numbers yet; the full replay is still running.
**Checks.** All 22 sanity checks passed. They cover the 520 seed rows, all 200 batch boundaries, all ten final minima matching the stored results, a planted row recovering exactly 50% under uniform selection, exact-cap eligibility, exclusion of an over-cap representative, 25 unique picks per policy, unchanged picks when scores or row order are shuffled, and the inclusive +10 and 0 percentage-point decision boundaries.
**Caveats.** The smoke job's wrapper was stopped by a shell timeout while the cluster job was still in its cleanup step, so that job's measured compute may be missing from the job records. Its log is complete.
~~~