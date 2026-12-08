E-0013 is running again, but only its blocking sanity check, not the experiment itself: no sampled configurations have been scored yet. Attempt 1 stopped because the knapsack baseline did not replay the archived outputs token for token.

**Likely cause (from reading the code, not yet tested).** The archived knapsack run came from `correlation.py --helmet`, which builds the weights by running AWQ (activation-aware weight quantization) fresh for each configuration. Its `meta.json` records `w_method: awq, seed 0`. The attempt-1 scorer instead applied AWQ settings from a precomputed lookup table onto an FP16 copy of the model. The generation loop is the same in both. Every mismatched token sits after the scored answer, inside a made-up follow-on "Key: <uuid>" where several hex digits have nearly equal logits. A tiny difference in the weights could flip those tokens without changing the score.

**What's running.**
- I wrote a new scorer, `code/e0013_score2.py`, with a `--w_method awq` option that builds the model the way the archive run did, and a `--seed` option.
- With that path, it is now replaying the knapsack at 5.155 GiB on the full 20 archived items across the six tasks (SLURM job 1711331, one A100).
- I reused attempt 1's frame and fresh-key outputs (both jobs finished with exit code 0) instead of rerunning them.

**What happens next.**
- **If all 20 items match:** every arm switches to the fresh-AWQ build, and the smoke test, timing pilot, size choice, lock and main runs follow as the prereg specifies. Each run then costs about 8 more minutes for the AWQ step.
- **If the mismatch persists:** even the archive's own code path cannot pass the replay test, so I'll report the prereg as infeasible as written.

The interim report is in `experiments/E-0013/exec_report.md`.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0013/results
sanity_test_passed: false
infeasible: false
deviations:
  - "Reused attempt-1 results/frame (job 1701990, rc 0) and results/fresh (job 1701973, rc 0) instead of rerunning them."
  - "New scorer e0013_score2.py adds --w_method awq (online AWQ per configuration, as correlation.py wrote the archive) and --seed 0; it is being tested in the 20-item replay and, if that passes, will score every arm instead of the AWQ-table path."
  - "Carried over from attempt 1: the sampler is a floor-DP superset sampler with exact-byte rejection (same uniform target), and the canonical map is the identity."
changed_files_outside_experiment:
  - "search/tests/rloop/e0013_score2.py (new file)"
summary: "Sanity test 3 (20-item token-for-token replay of the knapsack at 5.155 GiB) relaunched through the archive's online-AWQ weight path (SLURM 1711331); no main-sample scoring yet."
```

~~~brief
**What changed.** No new results yet. A probable cause has been found for why E-0013 (uniform random configurations versus the knapsack baseline on fresh items) failed its replay check. The archived knapsack outputs were produced by running AWQ (activation-aware weight quantization) fresh for each configuration. The earlier scorer instead rebuilt the same weights from a precomputed lookup table.
**What was run.** A new scorer that can build the model exactly as the archive run did is replaying the knapsack configuration at 5.155 GiB on 20 archived items across the six tasks, and comparing its outputs token by token with the stored ones. The job is still running on one A100 GPU.
**Result.** None yet. Neither preregistered measurement exists so far: the largest number of random configurations matching or beating the knapsack at either budget, and whether that number reaches the threshold set against the "at most 1% winners" hypothesis.
**Checks.** In the earlier attempt, the sampler uniformity test and the memory-formula test passed. Those outputs are reused here. The token-for-token replay is the check being retried now.
**Caveats.** The cause is inferred from reading the code and has not been tested yet. If the archive's own build path also fails to reproduce the stored tokens, the experiment cannot be run as preregistered and goes back for redesign. With fresh AWQ, each configuration takes about 8 extra minutes to build. The timing pilot will measure that cost.
~~~