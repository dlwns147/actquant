status: done

# Report E-0084
Measurement: KIVI KV3 (a2k3) and the KV2 + KV4-on-layers-27/31 mix (a2mix) on E-0068's 300 GSM8K items; references a2 / a3 are
E-0068's stored outputs. Nothing launched yet (hand over for the pre-launch check).

## Milestones
- [x] code: code/ copied from E-0068 (env, job, items, arms, gsm runner, e61/common59/awqgptq61/arms/sampler/scorer/score66 unchanged) plus the changes below
- [x] reproduction: a2 on E-0068's first batch -> 100/100 identical token ids (results/smoke/repro.json)
- [x] smoke 2 items, 4 arms, production scorer: ok (results/smoke/smoke.md); code hash b66a92074fdd49416219f3b5e222ffad6c364a63b89f594e74d9c00706ca3b0e
- [x] launch.sh / finalize.sh written
- [ ] full run (PI launches code/launch.sh); then finalize.sh and score.py

## What changed vs E-0068 code
- arms68.py: arms a2k3 (kvb 3) and a2mix (kvb "mix": per-layer dict, 4 on layers 27, 31, else 2).
- e61.py Sess61.quant_kv: kv_bits may be a per-layer dict (scalar behaviour unchanged, verified by the repro).
- items68.py reads E-0068's results/items.json (300 test ids) read-only; gsm68.py: --limit (repro only).
- finalize84.py (+ finalize84_lib.py paired()): per_unit / outputs / tables / examples for a2k3, a2mix and references a2, a3 (from E-0068 raw/gsm).
- lane.sh: sequential runs of one arm; no after_pid chaining (a pid wait hangs here because dead pids stay zombies; two smoke jobs of a first attempt were cancelled for that, jobs.jsonl).
- Memory: KV KiB/token from the e61.cell_bytes packing formula per attention layer (8 layers, 4 KV heads x 256), at cache length 4K / 16K / 128K: a2 10.172 / 10.043 / 10.005; a3 6.203 / 6.051 / 6.006; a2k3 8.188 / 8.047 / 8.006; a2mix 7.195 / 7.049 / 7.006.
- Loop flags: per-item for both nothink decoders and think, all through paired().

## Launch plan (code/launch.sh)
2 detached jobs on GPU 4 (a2k3) and GPU 5 (a2mix), in parallel (cap 46 GiB each; E-0068 think peak 39.5 GiB at bs 50).
Each: nothink greedy + sampled 1K (bs 100), then think sampled 16K (bs 50). Estimate from E-0068 (a2 think 4.7 h, a3 3.4 h, nothink 0.27 h, two lanes
per GPU there): ~5 h wall on GPU 5, i.e. ~5 GPU-h of the 6 cap; resumable per batch. If over, the PI should extend or stop at the cap.

## Breakdown and outputs (smoke only, 2 train items; no result claim)
results/smoke/tables.md, examples.md. Think smoke at cap 2048 hit the cap for a3, a2k3, a2mix (2 items): a smoke length artifact, not a result.

## Calls
- 2026-12-10 · exec_1: built, reproduced a2, smoked, wrote launch/finalize; hand over (ready). Files: experiments/E-0084/{code, results/smoke, jobs.jsonl, report.md}. No file outside.
- 2026-12-10 · exec_2: fix round (finalizer: nothink loop flags through paired(); KV KiB/token by packing formula at 4K/16K/128K; launch.sh GPUs 4 / 5); re-ran finalize on smoke, new hash, status ready. Files: code/finalize84.py, code/launch.sh, results/smoke/{per_unit.jsonl,outputs.jsonl,metrics.json,tables.md,examples.md,smoke.md}, report.md.

## Cleanup
Deleted: stuck smoke logs of the cancelled chain (results/logs/E-0084-smoke-gsm-*.log, empty). Exec_2: nothing created beyond the above. Left: results/smoke/raw (small, cited), E-0084 code. No new weights (QW points at E-0068's /SSD/huggingface/actquant_E-0068/qweights, in use).

## Score (PI 07:00)
finalize ok; verdict none (comparator). Thinking: KV4 .803, KV3 .840, mix2.5 .763, KV2 .690.
