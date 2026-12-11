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

## Probe p2 (descriptive, NOT part of the locked verdict; prereg untouched)
Question: p1 kv4 (HF path, no rotation) vs E96 kv4 (engine, rotation) mixes path and rotation. Arm **kv4norot** = E-0096's kv4 arm (same items, sampler, seeds, cap 32,768, scorer, engine93hq.EnginePKQ, W4 packed awqclipstd, graph off) with the Hadamard rotation off.
- Switch: engine93hq has none; `code/p2/norot.py` replaces `hyb93hp.hadamard` by the identity (the only source of the rotation: `rot()`, `EnginePK.attend`, `EnginePKQ.attend`, `PKSliceQ.join` all call it), so rot(x) = x bitwise, q@I = q, o@I^T = o. `code/p2/run96p2.py` = copy of run96.py (kv4 only) with `import norot` and `--shard k/n`; diff against run96.py is 3 lines (see file). E-0093 / run96.py untouched.
- K/V check (`code/p2/check_kv.py`, `results/p2/check_kv.json`, GPU 2, 2 prompts, first and last attention layer, prefill-join path and 96 decode steps through the ring pack path): stored 4-bit codes vs e61.fq_asym-style min-max RTN codes of the raw unrotated K (groups of 32 tokens per channel) and V (32 channels per token), recomputed independently: **0 mismatches in 131,072 + 131,072 (row 0) and 98,304 + 98,304 (row 1) codes per layer; dequantised K/V bitwise equal to fq_asym output (max abs diff 0.0)**; rot(x)==x bitwise: True.
- Smoke: run `E-0096-p2smoke` (GPU 2, 2 items, cap 512), rc 0, 2 rows, peak 5.2 GiB (rows /SSD/actquant_rloop/E-0096/p2/smoke).
- Full run launched (shards by item position j%2; B from memory, resume-safe by item id, `timeout 10800` each = cap 6 GPU-h): **E-0096-p2-s0 (GPU 2)** and **E-0096-p2-s1 (GPU 4)**, logs results/logs/E-0096-p2-s{0,1}.log, rows -> /SSD/actquant_rloop/E-0096/p2/raw/kv4_s{0,1}.jsonl (rows are written as items finish). Both were running at the end of this call; I did not wait. Rerun the same `code/p2/launch.sh` command per shard to resume (job.sh refuses a busy GPU; launch.sh itself re-launches both).
- To finish: `source code/env.sh; python code/p2/analyze.py` (writes results/p2/p2_table.md; uses only items finished in every kv4-family arm that has rows, prints n; E96 kv4 had 154 / 200 rows at the last run, so numbers below on it are early-finisher biased).

### Part 2: fp, E96 engine vs E90 HF generate (CPU, 200 common items; results/p2/p2_table.md)
| arm | acc | cap rate | mean tokens |
|---|---|---|---|
| E90 fp (HF generate, batch 50, left padded) | 87.0 | 9.5 | 12522 |
| E96 fp (batch-invariant engine) | 87.5 | 9.0 | 12858 |
Paired E96 - E90: acc +0.5 [-3.5, +5.0], cap -0.5 [-4.5, +3.5], tokens +336 [-484, +1167]. Identical full sequences 1 / 200; first differing token median 198 (10% 37, 90% 604) (BF16 numerics differ, so the sampled paths diverge early); correctness differs on 19 items (10 vs 9). No path effect at fp on the score.
Same sampler / temperature / seeds: yes. E-0090 hybrid90.py:77 `rec = SeededSampler([x['idx'] for x in batch])`, applied as the last logits processor at hybrid90.py:89 (`do_sample=False`, the processor forces the drawn token); E-0068 sampler.py:20-21 `SEED_BASE = 64000`, `TEMP, TOPK, TOPP, MINP = 1.0, 20, 0.95, 0.0`, :52 per-item `torch.Generator().manual_seed(SEED_BASE + i)`, :62-68 reference warpers, softmax, float64 uniform, `inverse_cdf`. E-0096 run96.py: `gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))`, `reference_warpers()`, `torch.rand(1, generator=g, dtype=torch.float64)`, `inverse_cdf` (run96.py `choose`), imported from the same sampler.py. Differences: HF is batch 50 left-padded with one prompt-padded forward; the engine is batch-invariant with a batch-1 prefill; stop handling (HF truncates at <|im_end|> after the batch ends; engine stops the item), the same cap.

### Part 1/3 results so far (kv4 family, common items n = 154; kv4norot has no rows yet)
p1 - E90 (weights): acc -6.5 [-13.6, +0.6], tokens +1605; E96 kv4 - p1 (path + rotation): acc +23.4 [+16.9, +29.9], cap -22.7 [-29.2, -16.2] (n = 154, biased to E96's early finishers). The path-only and rotation-only contrasts need kv4norot.
Status of p2: **running** (run ids E-0096-p2-s0, E-0096-p2-s1). Code hash (code/ now, no .pyc): 9d11e599b9243da6.

## Cleanup (p2 call)
Deleted: nothing. Left on purpose: /SSD/actquant_rloop/E-0096/p2/smoke (36 KB, cited), results/p2/check_kv.log / .json (cited).
- 2026-12-11 exec_p2: wrote code/p2/{norot.py,run96p2.py,check_kv.py,launch.sh,analyze.py}, results/p2/*, results/logs/E-0096-p2smoke.log, E-0096-p2-s{0,1}.log, jobs.jsonl lines, this section; launched E-0096-p2-s0/-s1 on GPUs 2 and 4. Nothing outside experiments/E-0096 changed except /SSD/actquant_rloop/E-0096/p2/ (smoke + raw rows).
