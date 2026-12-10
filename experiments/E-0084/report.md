status: ready

# Report E-0084
Measurement: KIVI KV3 (a2k3) and the KV2 + KV4-on-layers-27/31 mix (a2mix) on E-0068's 300 GSM8K items; references a2 / a3 are
E-0068's stored outputs. Nothing launched yet (hand over for the pre-launch check).

## Milestones
- [x] code: code/ copied from E-0068 (env, job, items, arms, gsm runner, e61/common59/awqgptq61/arms/sampler/scorer/score66 unchanged) plus the changes below
- [x] reproduction: a2 on E-0068's first batch -> 100/100 identical token ids (results/smoke/repro.json)
- [x] smoke 2 items, 4 arms, production scorer: ok (results/smoke/smoke.md); code hash 38de943d3d99bffcb747609f61bc4dae4bac6e275be2bd7175c04b56ce5508e1
- [x] launch.sh / finalize.sh written
- [ ] full run (PI launches code/launch.sh); then finalize.sh and score.py

## What changed vs E-0068 code
- arms68.py: arms a2k3 (kvb 3) and a2mix (kvb "mix": per-layer dict, 4 on layers 27, 31, else 2).
- e61.py Sess61.quant_kv: kv_bits may be a per-layer dict (scalar behaviour unchanged, verified by the repro).
- items68.py reads E-0068's results/items.json (300 test ids) read-only; gsm68.py: --limit (repro only).
- finalize84.py (+ finalize84_lib.py paired()): per_unit / outputs / tables / examples for a2k3, a2mix and references a2, a3 (from E-0068 raw/gsm).
- lane.sh: sequential runs of one arm; no after_pid chaining (a pid wait hangs here because dead pids stay zombies; two smoke jobs of a first attempt were cancelled for that, jobs.jsonl).
- Memory: no new computation; KV KiB/token by the E-0068/E-0080 accounting (per attention layer, 8 layers): a2 10.01, a2k3 8.01, a2mix 7.01, a3 6.01 (fixed per-layer constants in finalize84.py, from E-0068's a2 / a3 values).

## Launch plan (code/launch.sh)
2 detached jobs on GPU 5: E-0084-full-a2k3, E-0084-full-a2mix, in parallel (cap 46 GiB each; E-0068 think peak 39.5 GiB at bs 50).
Each: nothink greedy + sampled 1K (bs 100), then think sampled 16K (bs 50). Estimate from E-0068 (a2 think 4.7 h, a3 3.4 h, nothink 0.27 h, two lanes
per GPU there): ~5 h wall on GPU 5, i.e. ~5 GPU-h of the 6 cap; resumable per batch. If over, the PI should extend or stop at the cap.

## Breakdown and outputs (smoke only, 2 train items; no result claim)
results/smoke/tables.md, examples.md. Think smoke at cap 2048 hit the cap for a3, a2k3, a2mix (2 items): a smoke length artifact, not a result.

## Calls
- 2026-12-10 · exec_1: built, reproduced a2, smoked, wrote launch/finalize; hand over (ready). Files: experiments/E-0084/{code, results/smoke, jobs.jsonl, report.md}. No file outside.

## Cleanup
Deleted: stuck smoke logs of the cancelled chain (results/logs/E-0084-smoke-gsm-*.log, empty). Left: results/smoke/raw (small, cited), E-0084 code. No new weights (QW points at E-0068's /SSD/huggingface/actquant_E-0068/qweights, in use).
