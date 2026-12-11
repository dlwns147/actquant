The corrected probe passed its one-document check, and the full 16-document run is now going as Slurm job 1719997. There are no new gain numbers yet.

- **One-document check (job 1719527, exit code 0):** the 16-bit, no-pruning setting has zero error against the reference. All 12 checks against the real cache's output match exactly. Those checks cover 2 settings × layers 0, 17, 35 × the first and last decode positions. The planted-noise check also behaves as expected: no change with the final mask on, and at least 1.48 relative change with it off.
- **Old outputs:** the superseded v2 outputs are moved to `results/superseded_v2/`.
- **Remaining:** when job 1719997 finishes, I'll run `code/analyze.py`, then the precheck, then write the final report.

```exec-report
status: running
gpu_h_used: 0.78
results_dir: experiments/E-0036/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "Byte model source", registered: "model/KIVICache.py", ran: "utils/func.py compute_memory (KIVICache.py has no byte function)", affects_decision: false}
  - {what: "16-bit key option", registered: "16-bit keys", ran: "keys stored unquantized (masked only); key group size 128 for every option; no 16-bit option fits the cap", affects_decision: false}
  - {what: "Scoring implementation (fix round 1)", registered: "replay of KIVIFakeCache", ran: "scoring and parity share replay_cache()/step_out() (model bf16 attention kernel + o_proj per decode step, real cache's v_bits=16 value path); reference = same path with unquantized, unpruned keys; v_round_gap diagnostic records the raw-V difference", affects_decision: false}
  - {what: "Superseded outputs", registered: "n/a", ran: "probe v1/v2 kept in code/; v2 results moved to results/superseded_v2/ and not used", affects_decision: false}
  - {what: "Mask-off choices", registered: "choices fitted on docs 0-7, scored on docs 8-15", ran: "choices fitted once on docs 0-7 with mask on, scored on docs 8-15 with mask on and off; mask-off refit reported as secondary", affects_decision: false}
  - {what: "Unit of analysis", registered: "held-out documents", ran: "per-document gains pooled over 36 layers (8 held-out docs)", affects_decision: false}
  - {what: "Cancelled submissions", registered: "n/a", ran: "Slurm jobs 1718751 and 1719454 were cancelled while pending", affects_decision: false}
  - {what: "Analysis execution", registered: "job command", ran: "code/analyze.py runs locally on CPU (post-processing only)", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py
summary: "Fixed probe passed the one-document check (job 1719527, rc 0; 12/12 parity checks out_relerr 0, sanity a and c pass); full 16-document run started detached as Slurm job 1719997."
```

~~~brief
**What changed.** The corrected probe passed its one-document check. Error scores and the cache-matching check now share one code path. The full 16-document run has started, so no new gain numbers exist yet.
**What was run.** A check on one document with the fixed probe. It compared the probe's replayed attention output with the real cache's output at layers 0, 17 and 35, at the first and last decode positions, for two settings (2-bit keys with depth 32 pruned, 3-bit keys with depth 64 pruned). The full run on 16 documents and all 36 layers is now running on the cluster.
**Result.** All 12 cache-matching comparisons agree exactly: same key mask, keys, values and output. The 16-bit, no-pruning setting has zero error against the reference. The held-out gains the prereg predicts (at least 10% with the final mask on, under 5% with it off) will be computed after the full run.
**Checks.** All three sanity checks pass on one document. (a) Zero error for the 16-bit, no-pruning setting. (b) Exact match with the real cache. (c) Planted noise has no effect with the final mask on and at least 1.48 relative change with it off. Deviations from the prereg are unchanged from the earlier round.
**Caveats.** The earlier gains (0.546 and 0.539) are superseded and were moved aside. The reference keeps the real cache's 16-bit rounding of values, the same as every option.
~~~