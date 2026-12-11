E-0040 (the deployment-cap batch-gain replay) is now running as Slurm job 1720138 on the CPU partition with no GPUs. It replays both archives over all logged rounds. There are no results yet.

- **One-item check:** the engine's pre-run failed because `deployment_cap_gain_replay.py` didn't exist yet, so I wrote it. The one-item command (Qwen3 archive, round 1, smoke mode) then ran with exit code 0 and printed every expected field.
- **Sanity tests:** all passed:
  - the known-answer greedy case picks the first and third candidates for a value of 1.6;
  - a candidate exactly at a cap counts as within it;
  - a planted late hit gives a lead of exactly 25 evaluations, and a policy that misses the target cannot win;
  - the hypervolume calculation gives 16.325, matching the exact union of boxes.
- **Input checks:** all passed except one I added myself, a check on the weight-bit split. The archived weight-bit column includes the 0.25-bit scale overhead from group-128 quantization, so the inputs are consistent and the check was wrong. I corrected it before starting the full run. Score-permutation invariance and unique selections passed in the smoke round.
- **Seed boundary:** I confirmed it against the seed file named inside each archive. That file isn't on the prereg's input list; the check only reads it.
- **Hypervolume comparator:** I used a tie threshold of 0 instead of the 1% in `elite_search.py`, so it matches the cap-gain rule's strict improvement and adds no tunable parameter. This is listed as a deviation.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0040/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "hypervolume tie threshold", registered: "port of elite_search.py magnitude HVI (1% tie there)", ran: "tie 0, same as cap_gain's strict improvement; no tunable parameter", affects_decision: false}
  - {what: "seed boundary verification", registered: "verify append boundaries", ran: "also read the archive's own seed_stats file (not in the prereg input list) to confirm 520 seed rows", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/deployment_cap_gain_replay.py
summary: "Replay script written; one-item smoke run (qwen-genome round 1) produced all expected fields and all sanity tests passed; full two-archive replay submitted as Slurm job 1720138."
```

~~~brief
**What changed.** The replay program for E-0040 (batch gain at deployment memory caps) now exists and works on one real round. The full replay of both search trajectories is running. There are no results yet.
**What was run.** A one-round smoke test on the Qwen3-8B trajectory. Each of six selection rules picked 25 of the 50 proposals in round 1 using only earlier scores: joint cap gain, singleton cap-gain rank, predicted-score rank, closeness to a cap, first 25 in archived order, and hypervolume improvement. A per-cap "most memory under the cap" control was also run. The full run covers 199 Llama-3.1-8B rounds and 200 Qwen3-8B rounds at the ten memory caps.
**Result.** None yet. In round 1, no rule and not even the full batch reached the target score at either main cap (5.155 and 5.762 GiB), which is expected: on the Qwen3-8B trajectory those targets first appear in rounds 197 and 177.
**Checks.** All planted sanity tests passed. The greedy known-answer case reached 1.6, and the hypervolume calculation matched an exact union of boxes (16.325 both ways). Input checks passed except one weight-bit check, which was wrong because the archive includes a 0.25-bit scale overhead; it was corrected before the full run.
**Caveats.** The hypervolume rule uses no 1 percent tie threshold, unlike the original search code. Each trajectory has a single seed.
~~~