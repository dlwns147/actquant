# E-0037 exec report — transferred query moments vs full-prompt ThinK mask (C-0124)

**Summary.** The second attempt finished: the one-item check is job 1719150 and the full 16-document run is job 1719151, both exit code 0. All three sanity checks passed, including parity, where the post-o_proj relative error was at most 2.2e-4 against the 1e-3 limit. On the 8 evaluation documents, the full-prompt mask's continuation error over the transferred mask's error was 0.998 (median over 36 layers, 2-bit keys, p = 64; bootstrap 95% CI 0.983–1.015). The preregistered win needs ≥ 1.08 and the kill fires at ≤ 1.03, so this is below the kill threshold. The switch gain was 0.0059 against the ≥ 0.05 win threshold, and no layer's chosen option changed.

**History.** First attempt (jobs 1718838 one-item, 1718839 full 16 documents) finished with exit code 0. Sanity (a) and the planted case (c) passed. Parity (b) failed on the output check only: masks matched and key max-abs was 0.0, but post-o_proj relative error vs the real cache was 0.051/0.061 (layer 0, first/final position), 0.0049/0.0038 (layer 17), 0.00019/0.00027 (layer 35), against a 1e-3 threshold (results/jobs/20261204-141621_75fbf9_cpu_job.log). Cause: `KIVIFakeCache` passes even 16-bit V through the Hadamard-rotated `fake_quant` (token scheme) once a token leaves the FP residual window (`model/KIVICache.py` prefill and `_update_generation`, one token per decode step; first 8 sink tokens restored), while the probe used raw V. Fix: the probe now replays V the way the cache serves it at each decode step: positions 8..(8192-128+i) round-tripped for query i. The main error `err` uses this V. The previous raw-V error is still saved as `err_rawv`, and parity records `v_maxabs` and `out_relerr_rawv`. Both jobs were resubmitted detached (1719150 one-item, 1719151 full). The first-attempt npz files are kept in `results/run1_rawV/` for reference only.

**Question.** On continuation queries, does a ThinK key mask built from other documents' query moments give lower attention-output error than the same document's full-prompt mask? Does it change the option chosen under a common byte cap?

## What was implemented
- `search/tests/rloop/thinkq_mask_probe.py` (new file; copy in `code/thinkq_mask_probe.py`)
  - Model: Qwen3-8B with s0le 5.155 AWQ-table weights, Hadamard KV rotation, sink 8, residual 128, FP16 V.
  - Documents: gov_report test split, shuffle seed 1, ≥ 8,256 tokens. The prompt is the first 8,192 tokens. The scored continuation queries are positions 8,192–8,255.
  - Cache replay, per layer, as `KIVIFakeCache` builds it:
    - All prompt keys are masked, quantized and masked again. Quantization uses the channel scheme with group 128; the sink is rounded up to one FP group.
    - Decode keys stay FP at full dimension.
    - The ThinK key norm uses the old-key slice `keys[:8064]`.
  - Mask sources:
    - window: the repository pruner on the last 32 prompt queries.
    - full: all 8,192 prompt queries.
    - transferred: the mean continuation-query moments of the other documents. Calibration documents 0–7 use leave-one-out; evaluation documents 8–15 use documents 0–7.
  - Error: post-o_proj error per query against unquantized, unpruned K.
  - Bytes: from the repository's `utils.func.compute_memory`.
  - Grid: {2,3,4} bits × p ∈ {16,32,48,64}, plus p = 0 as context.
  - Sanity checks: (a) 16-bit p = 0; (b) parity against a real `KIVIFakeCache` prefill + 64-step teacher-forced decode at the first and final scored positions (mask match, key max-abs, output relative error); (c) a planted 8-channel, 2-of-8 case checked against enumeration of all 28 masks.
- `code/analyze.py` computes the following from the raw npz files:
  - the preregistered median-over-layers ratio and the switch gain under the cap, which is the per-layer bytes of the 3-bit, depth-0 option (the same cap as the sibling probe E-0036);
  - a 1,000-resample paired document bootstrap;
  - secondary ratios and copy / non-copy query ratios.

## Commands (from the repository root, through the job command)
```
<job_command> bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps <hub wheel> <transformers wheel> && python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_mask_onecheck.npz"
<job_command> bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install ... && python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 16 --out save/rloop/T18_mask_full.npz"
python3 code/analyze.py      # after both finish
```

## Deviations / design choices so far
1. Upstream layers run with unquantized KV, so each layer's inputs are clean (quantized weights only) and every option sees the same inputs.
2. 16-bit is treated as no quantization.
3. Key group size is 128 for every option.
4. The prereg does not define the byte cap. I used the bytes of the 3-bit, depth-0 option, as in E-0036's prereg.
5. "Copy" queries are continuation positions whose bigram (t−1, t) already occurs in the prompt.
6. The window mask uses the repository's bf16 scorer, while full and transferred use float32 moments.
8. Parity fix (see Status): V replayed as the cache serves it (16-bit rotated round-trip outside the residual window); first attempt superseded.
7. The one-item check was submitted together with the full run instead of before it, because the queue wait exceeded the foreground limit. An earlier foreground attempt (job 1718800) was cancelled while still pending.

9. `analyze.py` fix after the run: numpy int64 document indices were cast to int so `summary.json` serializes. No numbers changed.
10. The `switch_gain` uses options frozen per layer on calibration documents 0–7 and scored on 8–15, so it can be nonzero with no option switch. Here all 36 layers chose the same option for every source, so the 0.0059 reflects only the mask difference within those options. No layer chose a 2-bit option under the cap; the chosen options were k3p16 or k4p32.

## Environment
SLURM, 1× NVIDIA L40S per job (nodes n82/n86), transformers 4.51.3, huggingface_hub 0.30.2 (wheels installed per job), git b6866a6. Measured compute over all six jobs in `results/jobs.jsonl` is 0.716 GPU-h, against a 3 GPU-h cap. The jobs were 1717991 (failed path, rc 2), 1718800, 1718838, 1718839, 1719150 and 1719151.

## Results
There are no seeds: the run is deterministic. The evaluation units are 8 documents (8–15) × 64 continuation queries, with 36 layers. The baseline is the same document's full-prompt mask. Sources: `results/summary.json`, `results/metrics.json`, `results/per_unit.jsonl` and `results/per_layer.csv`.

| Metric | Predicted (win / kill) | Observed | 95% CI (1,000-resample doc bootstrap) |
|---|---|---|---|
| transfer_vs_full_ratio_cont, p64_k2 (full err / transferred err, median over layers) | ≥ 1.08 / ≤ 1.03 | 0.998 | 0.983 – 1.015 |
| switch_gain, transfer_vs_full_cap (1 − transferred / full summed relative error under cap) | ≥ 0.05 | 0.0059 | −0.016 – 0.028 |
| layers whose chosen option differs, transferred vs full | — | 0 of 36 | — |

Per-document primary ratios ranged from 0.963 to 1.036 (`per_unit.jsonl`). Per-document switch gains ranged from −0.028 to 0.063.

Secondary metrics (median over layers, evaluation documents, `summary.json` → `secondary_ratios`):
- Full over transferred, at p = 16/32/48/64:
  - 2-bit: 1.001 / 0.996 / 1.006 / 0.998
  - 3-bit: 0.986 / 1.017 / 1.009 / 0.998
  - 4-bit: 1.007 / 1.006 / 1.015 / 0.998
- Window over full, at the same depths:
  - 2-bit: 1.001 / 0.993 / 1.005 / 0.989
  - 3-bit: 1.040 / 1.001 / 1.002 / 0.975
  - 4-bit: 1.040 / 1.025 / 0.988 / 0.967
- Copy-query ratio (full over transferred, p64_k2): 0.995. Non-copy ratio: 0.998. Copy fraction: 0.508.
- Pruned-set Jaccard, transferred vs full, median at p = 16/32/48/64: 0.75 / 0.82 / 0.86 / 0.90.
- Gains under the cap: window vs full −0.043, transferred vs window 0.046.

Sanity checks (all passed):
- (a) 16-bit, p = 0: maximum error/signal ratio 0.0.
- (b) Parity, layers 0, 17 and 35: masks match, key max-abs 0.0, output relative error first/final:
  - layer 0: 2.8e-5 / 2.2e-4
  - layer 17: 1.3e-6 / 2.5e-6
  - layer 35: 1.0e-6 / 6.8e-6

  The raw-V output error is kept for reference: 0.051 / 0.061 at layer 0.
- (c) Planted case: enumeration best (3, 6), probe scorer (3, 6), repo scorer (3, 6).

Figures: `results/figures/ratio_by_layer.png` and `results/figures/ratio_by_depth.png` (see `results/figures.yaml`).
