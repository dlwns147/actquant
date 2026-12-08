E-0026 can't be run as the prereg is written, so I stopped before any full run. The weight rule in the prereg cannot build either lean arm at the 5.155 GiB cap.

Both lean arms start with all layers at 3-bit weights. At 16,384 tokens that already costs more than the cap: 5.568 GiB for W_lean (the 4-bit K/V arm) and 5.289 GiB for KVq_lean (the 2-bit K/V arm). The smoke run's assertion "all-3-bit base exceeds cap" fired for the same reason. I got these byte counts from a direct CPU call and didn't save them to a file under `results/`.

The earlier one-item failure was a different problem: `tests/rloop/t14_redund.py` didn't exist. I wrote it as a new file. The input check passed in the smoke job (`results/jobs/20261204-095028_ed1d4e_cpu_job.log`), but nothing past arm construction has run.

The fix is to start both arms from all-2-bit weights and raise whole layers to 3-bit. That would take about 17 layers for W_lean and about 30 for KVq_lean (my estimates, not yet run through the script). 2-bit weights are a much harsher base than the 3→4 design assumed, so the PI should confirm this is the comparison they want.

```exec-report
status: failed
gpu_h_used: 0.07
results_dir: experiments/E-0026/results
sanity_test_passed: false
infeasible: true
deviations: []
changed_files_outside_experiment: ["search/tests/rloop/t14_redund.py (new)"]
summary: "Prereg weight rule cannot be built: all-3-bit weights already exceed the 5.155 GiB cap for both arms (5.568 and 5.289 GiB). A 2→3-bit rule would fix it. No run was started."
```

~~~brief
**What changed.** We now know the E-0026 design (does a second gold copy reverse a cache-lean vs weight-lean ranking) cannot be run as written. All-3-bit weights already cost 5.568 GiB with 4-bit K/V and 5.289 GiB with 2-bit K/V, against a 5.155 GiB cap.

**What was run.** I wrote the missing probe script, `t14_redund.py`, and ran its smoke check on one item. The input check passed. The run stopped when it tried to build the two lean arms.

**Result.** No experimental results exist. For reference, the prereg predicted an interaction (R minus S) above 5 percentage points; it could not be measured.

**Checks.** The sanity tests did not run, because arm construction failed first. The prereg's memory-band check (each arm within 0.05 GiB of the cap) cannot be met with a 3→4-bit rule.

**Caveats.** My proposed fix, a 2-bit base with about 17 layers raised to 3-bit for W_lean and about 30 for KVq_lean, is an estimate. It changes the question, because 2-bit-base weights are much lower quality. The PI should confirm it before a redesign. The one-item run used about 0.07 GPU-hours.
~~~