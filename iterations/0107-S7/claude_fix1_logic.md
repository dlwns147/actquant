I've fixed the blocking audit issue in the probe, but nothing has rerun yet, so there are no new results. The earlier gains (0.546 with the final mask on, 0.539 with it off) are superseded and shouldn't be used.

**The fix.** The scored errors now use exactly the same code as the cache-matching check (sanity b). Both go through two shared functions, `replay_cache()` and `step_out()`, which for each of the 64 decode steps:
1. build the cache the way the real one does, including its rounding of values;
2. run it through the model's own bf16 attention kernel and output projection.

The separate fp32 attention path is gone.

The reference is the same cache with unquantized, unpruned keys, so its values also carry that rounding. I added a diagnostic, `v_round_gap`, that records how far the reference moves if raw values are used instead. The version before this fix is saved as `code/thinkq_noise_probe.v2.py`.

**Rerun status.** The first foreground one-document check (job 1719454) sat in the busy Slurm queue past the 10-minute shell limit and was cancelled before it started. I resubmitted it detached as job 1719527. When it passes, the full 16-document run and the analysis follow.

```exec-report
status: running
gpu_h_used: 0.69
results_dir: experiments/E-0036/results
sanity_test_passed: false
infeasible: false
deviations:
  - "Modeled cache bytes come from utils/func.py compute_memory (the prereg names model/KIVICache.py, which has no byte function)."
  - "16-bit key option = keys stored unquantized (masked only); key group size 128 for every option. No 16-bit option fits the declared cap."
  - "Fix round 1: scoring and parity share replay_cache()/step_out() (model bf16 attention kernel + o_proj per decode step, real cache's v_bits=16 value path). The reference uses the same value path with unquantized, unpruned keys; v_round_gap records the raw-V difference as a diagnostic."
  - "Pre-fix probes kept as code/thinkq_noise_probe.v1.py and code/thinkq_noise_probe.v2.py; v2 results (gains 0.546 / 0.539) are superseded."
  - "Choices fitted once on docs 0-7 with mask on, scored on docs 8-15 with mask on and off; mask-off refit reported as secondary."
  - "Units in metrics.json/per_unit.jsonl are per-document gains pooled over 36 layers (8 held-out docs)."
  - "Slurm jobs 1718751 and 1719454 (one-item submissions) were cancelled while pending."
  - "Analysis (code/analyze.py) runs locally on CPU (post-processing only)."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py (new file; v3 shares the scoring and parity implementation)
summary: "Fix round 1: scoring now shares replay_cache/step_out (bf16 kernel, real V path) with parity; one-document check resubmitted detached as Slurm job 1719527; full run and analysis follow."
```

~~~brief
**What changed.** The audit found that the error scores and the cache-matching check used different arithmetic. The probe now uses one shared code path for both, and the earlier results (gains of 0.546 with the final mask on and 0.539 with it off) are superseded. No new numbers exist yet.
**What was run.** No new measurements yet. The probe now scores every key-bits and prune-depth option for each of the 64 decode steps separately. It uses the model's own half-precision attention arithmetic and output projection, and the real cache's handling of values, which is exactly what the cache-matching check uses. The one-document check has been resubmitted to the cluster. The full 16-document run and the analysis come after it passes.
**Result.** None yet. The prereg predicts a held-out gain of at least 10% with the final mask on and below 5% with it off. A gain below 3% with the mask on would refute the claim.
**Checks.** Pending for the corrected probe. The first resubmission was cancelled while still waiting in the cluster queue, before it ran.
**Caveats.** The reference now uses the real cache's 16-bit rounding of values, the same as every option, so the scores isolate the effect of how keys are treated. A recorded diagnostic shows how much this rounding moves the reference. The cluster queue is congested, which may delay the reruns.
~~~