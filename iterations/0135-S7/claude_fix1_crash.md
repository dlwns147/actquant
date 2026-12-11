The crash is already fixed, so I changed nothing and reran nothing.

- **Cause:** the failed job (1717990) was the engine's pre-run one-item check at 13:21. It ran before `tests/rloop/thinkq_noise_probe.py` existed, so Python couldn't open the file.
- **Current state:** the probe now exists at `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py`. Every later job in `results/jobs.jsonl` ended with exit code 0, including the one-document check (1719527) and the full 16-document run (1719997).
- **Missing NAS copy:** the file does not exist under `/NAS/SJ/actquant/search/...`, the path in the error message. Those later jobs still found and ran it, so this doesn't block anything.
- **Results:** the results in `exec_report.md` come from the passing run and are unchanged.
- **Sanity checks and precheck:** the sanity checks passed, and I ran the engine's precheck on those results earlier and it reported OK. I did not rerun it this round.

```exec-report
status: done
gpu_h_used: 2.41
results_dir: experiments/E-0036/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "Byte model source", registered: "model/KIVICache.py", ran: "utils/func.py compute_memory (KIVICache.py has no byte function)", affects_decision: false}
  - {what: "16-bit key option", registered: "16-bit keys", ran: "keys stored unquantized (masked only); key group size 128 for every option; no 16-bit option fits the cap", affects_decision: false}
  - {what: "Value path", registered: "FP16 V", ran: "real cache's v_bits=16 path for reference and every option; v_round_gap/sig median 2.0e-5, max 6.3e-3", affects_decision: false}
  - {what: "Scoring implementation (fix round 1)", registered: "replay of KIVIFakeCache", ran: "scoring and parity share replay_cache()/step_out(); v2 results in results/superseded_v2/ not used", affects_decision: false}
  - {what: "Mask-off choices", registered: "choices fitted on docs 0-7, scored on docs 8-15", ran: "fitted once with mask on, scored with mask on and off; mask-off refit secondary", affects_decision: false}
  - {what: "Unit of analysis", registered: "held-out documents", ran: "per-document gains pooled over 36 layers (8 held-out docs)", affects_decision: false}
  - {what: "Cancelled submissions", registered: "n/a", ran: "Slurm jobs 1718751 and 1719454 cancelled while pending; engine adopted 1.25 GPU-h record for 1719454, mostly queue wait", affects_decision: false}
  - {what: "Analysis execution", registered: "job command", ran: "code/analyze.py ran locally on CPU (post-processing only)", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py
summary: "Reported crash is the early one-item job 1717990 (probe file not yet written, rc 2); file now exists and all later jobs, including the full run 1719997, exited 0; no rerun needed, results unchanged (joint gain 0.545 mask on, 0.538 mask off)."
```

~~~brief
**What changed.** Nothing new was measured. The crash in this fix round is an old failure that has already been resolved.
**What was run.** No rerun. The failed job (1717990) was the engine's first one-document check. It ran before the probe script had been written, so Python could not open the file. The script now exists, and every later job finished successfully, including the one-document check and the full 16-document run.
**Result.** The earlier results stand. The joint key-bits-and-prune-depth choice lowered attention-output error by 54.5% with the final mask on and 53.8% with it off, across 8 held-out documents in one deterministic run. The prereg predicted at least 10% with the mask on and below 5% with it off.
**Checks.** All three sanity checks passed in the full run, and 144 of 144 comparisons with the real cache matched exactly. I ran the engine's file check on these results earlier, and it passed. I did not rerun it this round.
**Caveats.** The probe file is not present under the `/NAS/SJ/actquant/search/` path named in the old error, but later jobs found and ran it, so this does not block anything. Recorded compute is 2.41 of 3 GPU-hours, including 1.25 hours logged for a cancelled job that was mostly queue waiting.
~~~