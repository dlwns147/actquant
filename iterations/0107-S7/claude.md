The run has not finished. The first one-item attempt failed only because the probe script did not exist yet. I wrote it, and the one-item check is now waiting in the Slurm queue as job 1718825.

- **Probe:** I added one new file outside the experiment folder, `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py`. It replays the real decode cache path layer by layer for every key-bits × prune-depth × final-mask setting, and runs sanity checks (a), (b) and (c).
- **Cancelled job:** I first submitted the one-item check in the foreground, but my call timed out while it was still queued. I cancelled that job (1718751, my own) before it ran and resubmitted it detached as 1718825, so its compute is recorded.
- **Ready to run:** the full run (`experiments/E-0036/code/run_full.sh`) and the analysis (`experiments/E-0036/code/analyze.py`) start once the one-item check passes.
- **Deviations so far:** the byte function named in the prereg is not in `model/KIVICache.py`; the identical model lives in `utils/func.py`, so I use that. The "16-bit" option stores keys without fake-quantization, and values stay at full precision. The joint and simple choices are fitted once with the final mask on, then scored with the mask on and off; a version refit with the mask off is reported as a secondary result.

```exec-report
status: running
gpu_h_used: 0.03
results_dir: experiments/E-0036/results
sanity_test_passed: false
infeasible: false
deviations:
  - "Modeled cache bytes come from utils/func.py compute_memory (the prereg names model/KIVICache.py, which has no byte function); per-layer K bytes at n_token 8256, residual 128, ThinK residual 32, sink 8, group 128."
  - "16-bit key option = keys stored unquantized (masked only); V is exact FP16 in the scored replay; key group size fixed at 128 for every option."
  - "Joint and simple choices are fitted once on documents 0-7 with the final mask on and scored on documents 8-15 with the mask on and off; a mask-off refit is reported as secondary."
  - "Per-document gains (1 - err_joint/err_simple pooled over 36 layers) are the units in metrics.json and per_unit.jsonl; the ratio of sums over documents is also reported."
  - "A first foreground one-item submission (Slurm job 1718751) was cancelled while pending after the tool call timed out in the queue; it never ran."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py (new)
summary: "Probe written (the first one-item attempt failed because the file was missing); one-item check queued as Slurm job 1718825; full run and analysis start after it passes."
```

~~~brief
**What changed.** No result yet. The probe the first try lacked now exists, and its one-document check is waiting in the Slurm queue.
**What was run.** Nothing has finished. The first engine-run check failed because the probe script was missing. I wrote it: it replays Qwen3-8B's real decode cache one layer at a time for each combination of key bits (2, 3, 4, 16), prune depth (0 to 64 channels) and final mask (on or off), and measures the attention-output error against a full-precision cache. It then compares a frozen joint bits-and-depth choice with a policy that takes depth from 4-bit calibration, under the same per-layer byte cap.
**Result.** None yet. The prereg predicts at least a 10% gain with the final mask on and under 5% with it off; under 3% with the mask on would refute the claim.
**Checks.** The sanity checks (16-bit exactness, matching the real cache at the first and last scored positions, planted noise on pruned channels) have not run yet. Deviations: the byte model comes from utils/func.py because model/KIVICache.py has none; 16-bit keys are stored unquantized; the choices are fitted with the mask on and scored with it on and off.
**Caveats.** The Slurm queue is busy, so the check has not started. One earlier submission was cancelled before it ran.
~~~