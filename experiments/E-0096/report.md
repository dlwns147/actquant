status: running

# Report E-0096 (hybrid stage-2 table, Qwen3.5-4B MATH thinking, KIVI + Hadamard, W4 awqclipstd)

Note: the executor prompt file (calls/exec_1.PROMPT.md) says "E-0086" in its generic rules; I applied them to E-0096 (brief: "E-0096 exec_1").

## Milestones
- [x] code written: code/run96.py (runner), job.sh, smoke.sh, smoke_cmp.py, launch.sh, finalize.sh, finalize96.py, env.sh
- [x] sanity test: 4 items, cap 64, B 1 vs B 4 identical tokens and margins on all four arms (results/smoke/smoke.md)
- [x] smoke through the production scorer (score.py on results/smoke: win / kill rows carry values; only problem = prereg.lock missing)
- [x] full run launched (two lanes, below)
- [ ] done: PI starts the finalize call when both lanes end

## Launch facts
- Items: E-0090/results/items/items.json, all 200 (ids math|<idx>), prompt = chat template with enable_thinking=True, sampler = E-0064 per-item seeded draw (T 1.0, top-k 20, top-p .95, float64 inverse CDF, seed 64000 + idx; the same warpers and inverse_cdf imported from sampler.py), cap 32,768, stop <|im_end|>, scorer = E-0087 finalize87.score (E-0090's). Greedy is not used.
- FP arm: E-0090's FP rows were made by HF generate (E-0068 a0, shard batch 50), not a batch-invariant engine: NOT reused. FP is rerun on hyb93b.Engine (BF16 weights, BF16 KV, fp32 state; E-0091 run91hf.py is the model).
- W4+KV4, W4+KV3, W4+KV2+PACE48: engine93hq.EnginePKQ (E-0093, read-only), W4 = packed awqclipstd ($W4Q, W4Swap.check on load: 200 linears, 0 differ), PACE48 calibrated on the W4 model, KIVI + Hadamard, graph off (as E-0091 run91hq.py).
- Lane E-0096-L5 on GPU 5: kv2p then fp. Lane E-0096-L7 on GPU 7: kv4 then kv3 (jobs.jsonl lines written by code/job.sh; launched 2026-12-10 ~21:57 UTC; pids in jobs.jsonl). Each arm `timeout 21600`, B from measured memory (mem 88 GiB, halved on OOM, resumed by item id), rows -> /SSD/actquant_rloop/E-0096/raw/<arm>.jsonl, timing + layout -> raw/timing_<arm>.jsonl. An interrupted lane resumes with the same arm command (an item restarts from its seed).
- Smoke jobs: E-0096-smoke-g5/-g7 were killed at once (the smoke item file had 2 items, not 4) and rerun as -g5b/-g7b on the first 4 items of items.json.
- Rates seen at start: kv4 ~9.3 engine calls/s (32 tokens per call, ~300 tok/s); kv2p ~6.5 calls/s (~210 tok/s). E-0090 mean tokens (no rotation): fp 12.5K, kv4 18.8K, kv3 19.0K, kv2 21.7K, i.e. 2.5 / 3.8 / 3.8 / 4.3 M tokens per arm. Estimates: kv4 ~3.5 h, kv3 ~3.5 h (lane 7 ends ~7 h after launch, ~05:00 UTC 2026-12-11); kv2p ~5.7 h then fp (rate unmeasured, ~2-3 h; lane 5 ends ~8-9 h after launch, ~06:00-07:00 UTC). Total ~15-16 GPU-h, which EXCEEDS the 14 GPU-h cap by ~1-2 h on these estimates; I did not change any arm (the PI decides whether to let it run).
- Code hash at launch: smoke/run on code revision recorded per jobs.jsonl line (code_rev); finalize96.py and finalize.sh were completed and group names fixed after launch (run96.py, the only code the lanes run, unchanged). Hash of code/ now: 4468af8d3631b10288ae5e53063967901cb916bae578354ec517e3a263270cde

## What the finalize call does
1. Wait for both lanes' end lines in jobs.jsonl (status done) and 200 rows in each of raw/{fp,kv4,kv3,kv2p}.jsonl.
2. `bash experiments/E-0096/code/finalize.sh` -> finalize96.py: scores every row, writes results/per_unit.jsonl (groups fp, w4kv4, w4kv3, w4kv2pace; metrics accuracy, finish, cap, closed_think, tokens; by level / length_bin / finished / arm), results/outputs.jsonl, results/tables.md (main table, paired FP - arm with bootstrap 95% and Holm interval, change against E-0090 no-rotation rows, per level, per length bin, measured peak and layout bytes per arm), results/finalize.done. Exit 4 if an arm is short.
3. `python scripts/score.py experiments/E-0096 --out experiments/E-0096/verdict.json`, then fill "Breakdown and outputs" (failure types, 2-3 quoted examples per arm with margins) and set status done.
Note: prereg.lock does not exist in experiments/E-0096 (score.py reports lock_ok false); not created by me.

## Breakdown and outputs
Pending the full run. Smoke only (4 items, cap 64): all arms capped inside open thinking, as expected at cap 64.

## Calls
- 2026-12-10 exec_1: wrote code/ (run96.py, job.sh, env.sh, smoke.sh, smoke_cmp.py, launch.sh, finalize.sh, finalize96.py), results/smoke/*, results/logs/*, jobs.jsonl, report.md; ran smoke, launched lanes L5 and L7. No file outside experiments/E-0096 changed except /SSD/actquant_rloop/E-0096/ (raw rows, smoke rows).
- Incident: a stray `mv` replaced /dev/null with a regular file for about 1 minute; I restored it as the character device (1,3, mode 666); running jobs were unaffected (checked: both lanes alive, GPUs busy).

## Cleanup
Deleted: scratch copies in the session scratchpad, results/smoke_ka (known-answer scratch). Left on purpose: /SSD/actquant_rloop/E-0096/smoke (smoke rows the smoke.md cites, small) and raw/ (the running lanes' output).

## Probe p1 (descriptive, not part of the locked verdict; prereg untouched)
Question: isolate weights vs rotation. Arm = W4 awqclipstd (E-0095 Qwen3.5-4B build, dequantized BF16 `w4.safetensors`) + KIVI KV4 WITHOUT rotation + PACE48 state, run through E-0090's HF-generate runner (HF path, NOT batch-invariant; E-0096's own kv4 uses the batch-invariant engine, so the E96-vs-p1 contrast mixes rotation and engine). Same 200 items, per-item seeds, cap 32,768, scorer (E-0087 `score`).
- Code: `code/p1/hybrid96p1.py` = E-0090 `hybrid90.py` with one changed line (the `QW` assert: `w4-awqclipstd`), `code/p1/env.sh` (E-0090 env, QW switched), `code/p1/job.sh`, `code/p1/analyze.py` (table + paired bootstrap, writes `results/p1/p1_table.md`).
- Smoke (2 items, cap 512, GPU 0, run `E-0096-p1smoke2`; first try `E-0096-p1smoke` failed rc 2, `$E96` unset, fixed in env.sh): rc 0, weights info build = awqclipstd path, kv bits 4 on all full-attention layers, 512 steps, 14.7 GiB peak. Not scored through score.py (descriptive probe).
- Full run: job `E-0096-p1` on GPU 0 (see jobs.jsonl for pid), 4 shards x 50 items sequentially, rows -> `/SSD/actquant_rloop/E-0096/p1/raw/kv4_s<k>.jsonl`. E-0090 kv4 shards took ~1.1 h each, so ~4.5 h expected (cap 6 GPU-h; each shard `timeout 9000`). Shard files appear only when a shard finishes; a re-run skips finished shards.
- To finish: `source code/p1/env.sh; python code/p1/analyze.py` once all 4 shards exist (EXIT line in `results/logs/E-0096-p1.log`).
- Analyzer check on existing data: E-0090 kv4 reproduces acc 65.5, cap rate 32.0 (200 items). p1 numbers: pending.
Status of p1: running (no results yet).
- 2026-12-10 exec_p1: wrote code/p1/*, results/logs/E-0096-p1*.log, jobs.jsonl lines, this section; smoke done, full run launched. Nothing outside experiments/E-0096 changed except /SSD/actquant_rloop/E-0096/p1/ (smoke + raw rows). Smoke rows left on purpose (cited above, small).
