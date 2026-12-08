The main experiment hasn't run yet. Step 0, the CPU job that builds the frame, the random draws and the two item panels, is still running as Slurm job 1714738. When it finishes, a driver script submits two A100 jobs: the one-item smoke run and the archived-replay sanity test.

So far:
- **Sampler checks passed.** The toy uniformity test passed. The float and exact-integer band counts agree to about 1e-16, and the acceptance rate is 74% at 5.155 GiB and 92% at 5.762 GiB. The memory formula matches `get_net_info` exactly on 52 configurations.
- **Draws are ready.** There are 20 draws per budget, all inside the band, and rerunning with the same seeds gives identical draws.
- **Frame memory** has mean 5.312 GiB, sd 0.053 GiB and max 6.377 GiB, close to the prereg's expected values.

The main scoring on the first panel (42 configurations plus one repeat for the determinism check) starts only after I've checked the smoke output. Its launcher and the analysis script are already written.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0022/results
sanity_test_passed: false
infeasible: false
deviations: ["Step 0 builds the full panels (--max_m 100, which contains the m=1 prefix) before the one-item smoke run, instead of a separate --max_m 1 build", "json_kv P2 = the 24 remaining panel-eligible fresh clusters + regenerated items (seed 2026120460, one query per new 220-pair context, depths cycled) to reach 100"]
changed_files_outside_experiment: ["search/tests/rloop/e0013b_frame.py (new)", "search/tests/rloop/e0013b_sample.py (new)", "search/tests/rloop/e0013b_build.py (new)", "search/tests/rloop/e0013b_analyze.py (new)"]
summary: "Step-0 sampler checks and both draw sets pass; panel build (CPU job 1714738) is running, then the smoke and replay A100 jobs; main scoring not yet launched."
```

~~~brief
**What changed.** The band sampler works. It now draws compression settings whose memory sits within 0.05 GiB below the budget. The 20 draws per budget all fall inside the band, and their computed memory matches the project's own memory calculation exactly.
**What was run.** A CPU-only setup step. It builds the per-layer cost table, tests the sampler on a small toy space, compares a floating-point count of the band against an exact integer count, and draws 20 settings per budget (5.155 and 5.762 GiB). It also builds the two disjoint item panels and checks them for overlap with past evaluation items; that part is still running. No setting has been scored against the knapsack yet.
**Result.** No experiment result yet. Frame memory has mean 5.312 GiB, standard deviation 0.053 GiB and maximum 6.377 GiB; the preregistration expected about 5.31, 0.053 and 6.377. The sampler accepts 74% of proposals at 5.155 GiB and 92% at 5.762 GiB (at least 50% required).
**Checks.** Passed so far: toy uniformity, band count agreement, every draw inside the band, memory formula agreement on 52 settings, and identical draws when rerun with the same seed. Still pending: the panel checks, the one-item smoke run, the archived replay, determinism of the scores, the self-comparison and the planted-effect test.
**Caveats.** The second panel's key-value retrieval task has only 24 unused eligible items left. The other 76 will be newly generated items in the same format, so that panel is a mix of original and generated items for that task.
~~~