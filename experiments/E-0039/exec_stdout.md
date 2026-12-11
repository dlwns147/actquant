The "crash" was the engine's first pre-run of the one-item command. At that point `tests/rloop/t13_exchange_poc.py` didn't exist yet, so Python couldn't open it. I created the script afterwards. This round needed no code change.

I reran the one-item command exactly as registered, including the `pip install` of the two wheels. It exited 0 and the fixture passed. It took the empty-support certificate path with both bounds at 0.0 pp, and the engine's precheck passes. I did not rerun the full run, because the script hasn't changed since that run. I added a "Fix round 1" note to `exec_report.md`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0039/results
sanity_test_passed: true
infeasible: false
deviations:
  - what: one-item and full commands run on the CPU partition through the job command
    registered: "one-item command (engine default 1-GPU allocation)"
    ran: "same script and arguments via job --gpus 0 on cpu-max10/nogpu, per the PI directive for CPU-only work"
    affects_decision: false
  - what: no calibration or verdict scoring and no fresh-panel preparation
    registered: "score complete calibration windows and judge on fresh clusters when matched pairs exist"
    ran: "certified empty compound support, so the prereg's exact-zero certificate path applied (both picks = common incumbent)"
    affects_decision: false
  - what: greedy repair may revisit a slot already edited by the proposal
    registered: "greedy positive-byte repair within the edit limit"
    ran: "allowed; 1 of 8 repaired proposals restored one cache slot to its incumbent option; the certificate does not depend on it"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_exchange_poc.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Crash was the pre-run before the script existed; no code change needed. The registered one-item command now exits 0 (fixture passed, empty-support certificate, bounds 0.0/0.0 pp); the full certificate run is unchanged; precheck OK."
```

~~~brief
**What changed.** Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. The registered command now runs cleanly.

**What was run.** I reran the one-item command exactly as registered, including the library install step, on a CPU node. I did not rerun the full certificate run, because the script is unchanged since then.

**Result.** The outcome is the same as in the earlier report. No exact compound exchange exists at the 5.762 GiB incumbent, so both arms keep the same configuration. The lower and upper bounds on the six-task gain are both exactly 0 percentage points, against the prediction of a lower bound above 2 points to win and an upper bound below 2 points to kill. One search seed; 0.0 GPU-hours used.

**Checks.** The toy-example test passed, and the engine's file check passes. No new deviations from the prereg.

**Caveats.** The earlier caveats stand. The certificate covers one starting configuration, one cap, at most four cache changes and exact byte balance only. The failed pre-run charged 0.054 GPU-hours.
~~~