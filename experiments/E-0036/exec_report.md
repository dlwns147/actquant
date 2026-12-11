# E-0036 exec report — final-mask noise deletion as an allocation choice (C-0123)

E-0036 (the final-mask noise-deletion probe for claim C-0123) replayed Qwen3-8B's real decode-time key cache on 16 gov_report documents, across all 36 layers.
After the audit-round-0 fix, the probe scores every option through the same code path as the parity check. On held-out documents 8-15, the frozen joint
(key bits, prune depth) choice reduced the summed attention-output error, relative to the simple policy, by 54.5% with the final mask on and 53.8% with it off.
All three sanity checks passed: 144 of 144 parity checks have an output relative error of 0.

**Question.** Does a frozen joint key-bits-and-prune-depth choice beat a depth-from-4-bit policy at the same per-layer byte cap,
and lose that advantage when the final ThinK mask is off?

## Fix round 1 (audit round 0)
The blocking issue: the scored replay used raw values and fp32 attention and o_proj. The parity check (sanity b) used the real cache's value path and the model's bf16 kernel.
- The probe (v3) defines `replay_cache()` (built from `replay_keys` / `replay_values`) and `step_out()`. **Both** the scored replay and the parity check use them.
- For each decode step s = 0..63 separately, these functions build the cache the attention sees:
  - the replayed old keys (pruned, rotated, quantized);
  - the FP decode keys up to position P+s;
  - values on the real cache's v_bits = 16 path.

  They then pass this cache through the model's own attention kernel (bf16) and o_proj.
- The reference is the same path with unquantized, unpruned keys. The fp32 `attend()` path has been removed.
- New diagnostic `v_round_gap`: ‖ref(cache V path) − ref(raw V)‖² per (doc, layer). Relative to sig, it is a median of 2.0e-5 and a maximum of 6.3e-3 (`results/raw/T18_noise.npz`).
- Earlier code is kept as `code/thinkq_noise_probe.v1.py` and `code/thinkq_noise_probe.v2.py`. The v2 outputs are in `results/superseded_v2/` and are not used.

## What was run
- Probe: `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py` (new file, adapted from `tests/rot_layer_probe.py`).
  - Grid: each document × layer × key bits ∈ {2,3,4,16} × depth ∈ {0,16,32,48,64} × final mask ∈ {on, off}.
  - For each grid point, it scores 64 continuation queries (positions 8192-8255) one at a time with causal access.
  - err = squared post-o_proj difference from the reference.
- Model: Qwen3-8B with s0le weights (budget 5.155), Hadamard K/V rotation, sink 8, and the ThinK last-32-query mask.
- Byte cap per layer = the K bytes of the 3-bit, depth-0 option = 3,656,448 B.
  - Feasible: 2-bit and 3-bit at every depth, and 4-bit at depth ≥ 32.
  - No 16-bit option fits.
- One-document check, from the repository root (`one_item_command`): Slurm job 1719527, rc 0, 336 s.
- Full run via `code/run_full.sh`: Slurm job 1719997, rc 0, 1349 s, 0.375 GPU-h on an L40S. Log: `results/jobs/20261204-164750_e99a83_cpu_job.log`.
  `<job_command> bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps …huggingface_hub-0.30.2… …transformers-4.51.3… && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 16 --parity --out save/rloop/T18_noise.npz"`
- Analysis (local, CPU): `python3 code/analyze.py --npz /login2-data/leesangjun/SJ/actquant/search/save/rloop/T18_noise.npz --res results`. It writes:
  - `results/raw/T18_noise.npz` and `results/raw/err_table.csv`;
  - `results/summary.json`, `results/metrics.json` and `results/per_unit.jsonl`;
  - two figures and the log `results/logs/analyze.txt`.

## Results (one deterministic run; units = 8 held-out documents; source `results/summary.json`)
| Metric | Prereg prediction | Observed: mean over docs (pooled ratio) | 95% paired document bootstrap of the mean (pooled) |
|---|---|---|---|
| joint_gain_mask_on | win ≥ 0.10; kill < 0.03 | 0.545 (0.553) | [0.518, 0.584] ([0.518, 0.595]) |
| joint_gain_mask_off | win < 0.05 | 0.538 (0.546) | [0.511, 0.575] ([0.511, 0.589]) |

Gain = 1 − err_joint / err_simple. Both errors are summed over 36 layers per held-out document. Per-document values are in `results/metrics.json`; the range is 0.500-0.663 with the mask on.

Facts behind these numbers (`results/summary.json`):
- Choices were frozen on documents 0-7 with the mask on:
  - Simple policy: 3-bit, depth 0 in all 36 layers. Because depth is 0, err_simple is identical with the mask on and off.
  - Joint choice: 4-bit, depth 32 in 22 layers; 3-bit, depth 0 in 14 layers.
- Secondary: refitting on the mask-off calibration error gives a mask-off gain of 0.538 (pooled 0.546).
- Secondary, strict-layer counts:
  - 2-bit: 25 layers with a mask-on gain ≥ 10%; 7 of those have a mask-off gain < 5%.
  - 3-bit and 4-bit: 0 layers with a mask-on gain ≥ 10%.
  - Strict count: 7 layers.
- Figures: `results/figures/choices.png` and `results/figures/gain_per_doc.png`, listed in `results/figures.yaml`.

## Sanity checks (full run)
- (a) 16-bit keys at depth 0: max err/sig = 0 (limit 1e-6). **Pass.**
- (b) Parity against the real `KIVIFakeCache` o_proj output on document 0. 144 checks: 2-bit/depth 32 and 3-bit/depth 64, 36 layers, positions 8192 and 8255.
  All 144 have an identical mask, key max-abs 0, value max-abs 0 and output relative error 0 (limit 1e-3). These values are in the job log and in `parity_*` in the npz.
  The scored path and the parity check now share one implementation. **Pass.**
- (c) Planted noise on pruned channels: max relative change with the mask on = 0; min relative change with the mask off = 0.198. **Pass.**
- The engine precheck reports: OK.

## Deviations from the prereg
- Modeled cache bytes come from `utils/func.py compute_memory`. The prereg names `model/KIVICache.py`, which has no byte function.
- The 16-bit key option means keys stored unquantized (masked only). The key group size is 128 for every option.
- V follows the real cache's v_bits = 16 path (bf16 rounding when tokens leave the FP window), for the reference and every option alike.
- Choices are fitted once on documents 0-7 with the mask on and scored on documents 8-15 with the mask on and off. A mask-off refit is reported as secondary.
- Units in metrics.json and per_unit.jsonl are per-document gains pooled over 36 layers (8 held-out documents).
- Slurm jobs 1718751 and 1719454 were cancelled while pending.
  The engine adopted the record for 1719454 at 1.25 GPU-h. That figure is mostly queue wait.
- Analysis ran locally on CPU (post-processing only).

## Compute
Total recorded in `results/jobs.jsonl`: 2.41 GPU-h (cap 3). This includes the 1.25 GPU-h adopted record for the cancelled job 1719454. The full run itself used 0.375 GPU-h.

## Changed files outside the experiment
- `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py` (new file; v3)
