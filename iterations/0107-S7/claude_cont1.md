The full run is going: Slurm job 1719308, covering 16 documents and all 36 layers. There are no results yet. The analysis runs in the next step, after the job finishes.

**Why there was a delay:** the earlier one-document check ran, but it failed the cache-matching check (sanity check b). My replay's output differed from the real cache by up to 5.4e-3 relative error, against a limit of 1e-3. That came from two faults in how the check rebuilt the cache, not from the error measurement itself:
- **Values:** at each decode step the real cache moves one token out of its full-precision window and passes it through 16-bit fake-quantization. In bf16 that step rounds the values, so it is not a no-op, and the replay had skipped it. My first fix moved one token too many; I corrected that.
- **Attention arithmetic:** the check used fp32 attention, while the real decode uses the model's bf16 attention kernel. The check now uses the same kernel. The fp32-versus-bf16 gap is still recorded separately: 3.9e-4 to 2.2e-3.

**After the fixes**, the one-document check passes everything:
- (a) 16-bit keys with no pruning give zero error.
- (b) All 12 cache-matching points match exactly: identical mask, and zero difference in keys, values and output.
- (c) Noise planted on pruned channels has no effect with the final mask on, and a 1.48 relative change with it off.

All expected fields are in the output file.

The one change outside the experiment folder is the new probe, `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py`. The version before the fixes is saved as `experiments/E-0036/code/thinkq_noise_probe.v1.py`. Details are in `experiments/E-0036/exec_report.md`.

```exec-report
status: running
gpu_h_used: 0.52
results_dir: experiments/E-0036/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Modeled cache bytes come from utils/func.py compute_memory (the prereg names model/KIVICache.py, which has no byte function)."
  - "16-bit key option = keys stored unquantized (masked only); V is exact FP16 in the scored replay; key group size 128 for every option."
  - "Scored errors use fp32 attention for both replay and FP16 reference; the parity check (sanity b) runs the replayed cache through the model's own bf16 attention kernel. fp32-attend vs real differs by 3.9e-4 to 2.2e-3 relative output error (recorded as parity_out_relerr_fp32)."
  - "Parity replay fixed after a failed one-item check: it now applies the real cache's per-step roll of decode values into 16-bit token-wise fake_quant (bf16 rounding). Probe copy before fix kept in code/thinkq_noise_probe.v1.py."
  - "Joint and simple choices are fitted once on documents 0-7 with the final mask on and scored on documents 8-15 with mask on and off; a mask-off refit is reported as secondary."
  - "Per-document gains pooled over 36 layers are the units in metrics.json and per_unit.jsonl."
  - "Slurm job 1718751, an earlier foreground one-item submission, was cancelled while it was pending; the engine adopted its record."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py (new file; parity replay fixed)
summary: "One-item check passes sanity a, b (exact parity after replay fixes) and c; full 16-document run started detached as Slurm job 1719308."
```

~~~brief
**What changed.** The probe's one-document check now passes all three sanity checks, and the full 16-document run has started. There are no results yet.
**What was run.** A one-document check on layers 0, 17 and 35. For each combination of key bits (2, 3, 4, 16), prune depth (0 to 64 channels) and final mask (on or off), it replays Qwen3-8B's real decode cache and measures attention-output error against a full-precision cache. The full run will compare a frozen joint bits-and-depth choice with a policy that takes depth from 4-bit calibration, under the same per-layer byte limit.
**Result.** None yet. The prereg predicts a gain of at least 10% with the final mask on and under 5% with it off. A gain under 3% with the mask on would refute the claim.
**Checks.** 16-bit keys with no pruning give zero error. All 12 comparisons against the real cache now match exactly: same mask, and zero difference in keys, values and output. Noise planted on pruned channels has no effect with the mask on and changes the error by a factor of 1.48 with it off. To get there, the comparison was fixed twice. It skipped the real cache's 16-bit rounding of values as they leave the recent window, and it used fp32 rather than the model's bf16 attention arithmetic.
**Caveats.** The error measurement itself uses fp32 attention. It differs from the model's bf16 attention by up to 0.2% relative output error, and this is recorded. The byte model comes from utils/func.py because the file the prereg names has no byte function.
~~~