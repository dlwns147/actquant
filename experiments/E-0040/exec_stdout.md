The crash is already fixed. The failing job log is the second smoke attempt, which died on `json.dumps` of a NumPy boolean in the sanity-test output. I fixed that earlier with a JSON helper, `jd()`, that converts NumPy scalars. All output serialization now goes through it; the only remaining plain `json.dumps` is the canonical-hash function, which takes plain Python dicts.

- **Reruns:** I reran the smoke job (exit code 0) and then the full two-archive replay (exit code 0, 104.9 s), both with the fixed script.
- **Results:** the results in `experiments/E-0040/results/` come from the fixed script, which matches the copy in `code/`. `all_checks_passed` is true and the engine precheck passes.
- **What the logs show:** the job records show the earlier failures (rc 2, rc 1) followed by two successful runs (rc 0).
- **Changes this round:** none. I didn't change the method or the prereg, and no rerun was needed. `exec_report.md` already documents the fix and the results.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0040/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "hypervolume tie threshold", registered: "port of elite_search.py magnitude HVI (1% tie there)", ran: "tie 0, same strict improvement as cap_gain; no tunable parameter", affects_decision: false}
  - {what: "seed boundary verification", registered: "verify append boundaries", ran: "also read each archive's own seed_stats file (not in prereg input list) to confirm 520 seed rows", affects_decision: false}
  - {what: "withheld decision indicators", registered: "omit win/kill indicators unless all four cells are informative", ran: "written as 0 with decision_withheld=1 because the engine requires values; Llama@5.762 target is in the seed set", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/deployment_cap_gain_replay.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Reported crash (JSON serialization of NumPy bool in smoke run) was already fixed; the full replay ran with the fixed script, all checks passed, decision withheld (Llama 5.762 GiB target in seed set); no rerun needed this round."
```

~~~brief
**What changed.** Nothing new this round. The reported crash was already fixed before the full run, so the E-0040 (batch gain at deployment memory caps) results stand as reported.
**What was run.** No new run. I confirmed that the crash came from the sanity-test printout failing to write a NumPy true/false value as text. The fix was already in the script that produced the full replay of 199 Llama-3.1-8B and 200 Qwen3-8B rounds.
**Result.** Unchanged. The decision is withheld because the Llama target at 5.762 GiB is already in the starting rows. Joint cap gain missed two targets and tied the fastest comparator in the third, with a lead of 0 evaluations.
**Checks.** The full replay finished with exit code 0 and all sanity and input checks passed. The engine's file check passes.
**Caveats.** There is one trajectory per model and no repeat runs. Deviations are as listed in the report.
~~~