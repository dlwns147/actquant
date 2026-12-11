status: done (verdict hold; FP-KV4 +10.5 [5.0,16.0]; audit_1 pass)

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
Full tables: results/tables.md (verdict.json checks[].by). n = 200 each: FP 87.5, KV4 77.0, KV3 78.5, KV2+PACE48 52.5; cap rate 9.0 / 20.5 / 19.5 / 44.5 %.
- Level: FP - KV4 L3 +6.0, L4 +9.3, L5 +15.2 [5.1, 25.3]: harm grows with difficulty.
- Length: FP - KV4 ~0 below 16K (<4K +1.7, 4-8K 0.0, 8-16K +2.9), +20.0 [10.5, 29.5] on items whose FP trace is 16-32K or capped: the loss is unfinished long thinking; finished-item accuracy 95-100 % in every arm.
- Outputs: failure types dominated by cap_open_think (FP 17, KV4 40, KV3 36, KV2p 84); wrong_answer 4-7 in every arm.
- Attribution (probes, descriptive): path +0.5 (p4), rotation -1.5 (p2), PACE48 state -19.0 (p4), KIVI-4 teacher-forced ~0 over W4 (p5). p5 KV4 round r2 dropped: E-0098 S rows (state codec x KV pick at Tc) cover it.

## Against published work
Audit published: [] (no matching published row: Qwen3.5-4B, 32K MATH thinking, W4+KIVI-4 is not a published setting).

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

## Probe p3 (descriptive, NOT part of the locked verdict; prereg untouched)
Question: what differs between the quantized HF generate path (E-0090 hybrid90 / p1) and the packed engine (engine93hq, p2 with rotation off) that could
explain p1 59.0 % / 38 % cap vs kv4norot 78.5 % / 18.5 %, and which path implements KIVI as published.

### 1. Difference table (from the code; files read: p1 `code/p1/hybrid96p1.py`, E-0090 `e61.py`, E-0068 `arms68.py`, `common59.fq_asym`, StateQuant `patch.py`; engine `run96.py` / `p2/run96p2.py`, E-0093 `engine93hq.py`, `hyb93hp.py`, `hyb93b.py`, E-0080 `packed80.quant_pack/unpack`)
| piece | HF path (p1 = E-0090 hybrid90 kv4 rule) | engine (E-0096 kv4 / p2 kv4norot) | same? |
|---|---|---|---|
| **GDN recurrent state** | **PACE-4/8** (`ArmRuntime(model, 'a4', pace)`, hybrid96p1.py `rt = ... 'a0' if fp else 'a4'`; statequant pace48: state rounded every 8 decode tokens / 256 prefill tokens, int8 k/v decode buffer, calibrated on the W4 model) | **fp32, no quantizer** (run96.py `pace_on = a.arm == 'kv2p'`, `rt = ArmRuntime(model, 'a0', None)` for kv4 / kv3; p2 is a copy) | **NO** |
| PACE position counter | one counter per layer for the whole padded batch (padded positions counted) | (kv2p only) per-row own token count (`_DevPos`) | n/a for kv4 |
| W4 weights | $QW/w4.safetensors (awqclipstd, dequantized BF16; gates in_proj_a/b BF16) via e61.WeightSets | packed awqclipstd (W4Q) dequantized per forward; W4Swap.check vs the same e61 fake set: 200 linears, 0 values differ (p2 log, and p3 runs) | yes (bitwise) |
| K quantizer | e61 `fq_masked`: per channel, groups of 32 tokens, asym min-max RTN, fp32 math, BF16 out; pad positions excluded from min/max | E-0080 `quant_pack`: same arithmetic; mx/mn stored BF16 (exact: they are BF16 inputs), dequant fp32 -> BF16; p2 check_kv: codes and dequantized K equal fq_asym bitwise | yes |
| V quantizer | `fq_asym` per token, groups of 32 channels | same (p2 check_kv bitwise) | yes |
| bits | 4 (K and V), all 8 full-attention layers | 4, all 8 | yes |
| residual window | after every forward call, quantize [done, target) with target = floor((n - 32) / 32) * 32: the last 32-63 tokens BF16 in the cache | same `_target` rule (e61 KV_G = KV_R = 32); window in a BF16 ring of 64 slots | yes |
| when quantized / re-quantized | once per group, after the call that completes it (prefill: everything up to target(L) after the prompt call); never re-quantized (kv4: no prog) | once per group, at join (prefill) and after each decode step | yes |
| K group alignment | groups at PADDED absolute positions (batch 50, left padding): an item's groups are shifted by its pad count, its first group partly pad (masked) | groups at the row's own positions 0, 32, 64, ... | differs (padding only) |
| K rotation | none | E96 kv4: Hadamard; p2 kv4norot: none | p2 vs p1: yes |
| RoPE | K cached after RoPE (HF cache), quantized post-RoPE | post-RoPE (k reaches the cache layer after RoPE) | yes |
| decode attention arithmetic | HF sdpa on the BF16 fake-quant cache, padding mask, batch 50 | fp32 q.K over dequantized BF16 values, one fp32 softmax over packed + ring, fp32 P.V, fixed split order | differs (numerics) |
| prefill | one padded batch-50 call (sdpa + GDN with left pads) | batch-1 call per item | differs (padding) |
| logits / sampler | fp32 logits from BF16 lm_head; E-0064 seeded sampler (same seeds, warpers, inverse CDF) | same | yes (p2 part 2) |
| conv state | BF16 | BF16 | yes |

So with the same W4, KIVI-4 and no rotation, the two runs differ in (i) the GDN state rule: **p1 / E-0090 kv4 = W4 + KIVI4 + PACE48; E-0096 kv4 / p2 kv4norot = W4 + KIVI4 + fp32 state**, (ii) left padding (batch prefill, K group alignment, PACE counter), (iii) attention arithmetic. The p2 "PATH" contrast (+19.5 acc, -19.5 cap) therefore contains the state rule.

KIVI as published (Liu et al. 2024): K per channel and V per token, group size G (32 in the paper), a full-precision residual of the most recent R tokens (R = 128 in the paper's main setting; G and R quoted from memory of the paper, not re-checked against the text in this call), K quantized group-wise once R tokens accumulate, V streamed per token. Both paths implement the same project variant of it (e61 rule): K per channel / V per token, G = 32, a 32-63-token BF16 window, K and V both quantized in complete 32-token blocks after each call. Neither uses R = 128; neither re-quantizes. On the KV quantizer itself the two are the same rule (bitwise-equal codes, p2 check_kv); the HF path adds pad-shifted K groups in batched runs. Neither path is more KIVI-faithful than the other on the KV cache; the state rule (PACE48) is not part of KIVI.

### 2. Measurement (teacher forcing; `code/p3/tf3.py`, `code/p3/analyze3.py`)
Traces: the first 4 rows in items.json order of E-0096's fp arm (/SSD/actquant_rloop/E-0096/raw/fp.jsonl) with 8,000-16,000 generated tokens that stopped: idx 91 (14,919 tokens), 309 (8,944), 407 (13,847), 427 (15,247). Variants (per-token NLL of the trace token, top-1, margin; held K / V of the 8 full-attention layers at own positions 100 / 1000 / 3000 / 6000 / 8000):
`fp` (HF BF16, one chunked teacher-forced pass), `hf_pad_pace` (= p1 rule: W4 + KIVI4 + PACE48, the 4 traces left-padded in one generate batch), `hf_pad_fp` (state -> fp32), `hf_one_pace` (padding -> batch 1), `hf_one_fp` (both), `eng_fp` (= p2 kv4norot rule), `eng_pace` (engine with PACE48, as E-0096 kv2p does it). Each switch moves one HF piece toward the engine (and eng_pace moves the engine's state toward HF). The batch-4 padding is smaller than E-0090's batch 50.

**Smoke (first 300 generated tokens per trace, results/p3/smoke/p3_table.md, results/p3/smoke.md):** mean dNLL vs fp, token-weighted over 4 x 300 tokens: hf_pad_pace +0.0176, hf_one_pace +0.0166, eng_pace +0.0171 (PACE48 variants) vs hf_pad_fp +0.0151, hf_one_fp +0.0139, eng_fp +0.0141 (fp32 state). Per trace, hf_one_fp and eng_fp agree within 0.0015 nats (0.2162 / 0.2162, 0.2025 / 0.2040, 0.2696 / 0.2693, 0.1194 / 0.1190). Held K / V relative error vs fp at own position 100: PACE48 variants K 0.18-0.29 / V 0.13-0.38 per layer vs fp32-state variants K 0.15-0.25 / V 0.13-0.35 (layer 3 K 0.22 vs 0.15, V 0.30 vs 0.21); HF and engine with the same state rule are within 0.003-0.008 of each other per layer. At 300 tokens the state rule separates the variants and padding / path do not; the long-trace result is the full run below.

**Full run (whole traces): RUNNING at the end of this call.** Jobs `E-0096-p3-a` (GPU 2: eng_fp, hf_pad_pace, fp, hf_one_pace x 4 traces) and `E-0096-p3-b` (GPU 4: eng_pace, hf_pad_fp, hf_one_fp x 4 traces), launched 03:12 UTC by `code/p3/launch3.sh` (jobs.jsonl lines, pids there; per-process logs results/p3/full/<variant>.log). Engine progress at 03:18 UTC: 3,000 of 15,247 calls (eng_fp), ~5.5 calls/s with all 13 processes running -> eng_fp ends ~03:55-04:05 UTC, eng_pace (slower) and the batch-1 HF variants later; whole run ~1 h expected. A helper (`bg E-0096 p3-finalize 3`, pid 737015, log process/helpers/E-0096-p3-finalize.log, ends by 06:17) waits for both end lines and runs `analyze3.py results/p3/full` -> **results/p3/full/p3_table.md** (sections A NLL per variant x trace x position bin with 512-token block bootstrap, B / B2 / B3 held K / V error per layer, per position, and between variants) and p3_summary.json. If the helper did not run: `source code/env.sh; python code/p3/analyze3.py results/p3/full`. Not yet done: reading the full table into this section (which switch closes the NLL gap at 8-16K tokens), the output examples.

### 3. Which earlier results used the HF path (from each experiment's code)
- **E-0090**: all arms HF generate (`hybrid90.py`, batch 50, left padded). fp = BF16 + fp32 state (a0). kv4 / kv3 / kv2 and the phase-B spec arms = W4 AWQ-only + KIVI (e61) + **PACE48** state (a4).
- **p1 (E-0096 code/p1)**: HF path = hybrid90 with the awqclipstd weights; kv4 = W4 + KIVI4 + **PACE48**.
- **E-0095**: HF generate (`gsm95.py`, arms95 = arms68 a0 runtime), weights only: no KIVI, no PACE (KV and state BF16 / native). The state and KV pieces above do not apply.
- **E-0091**: the reported hybrid arms are engine rows: fp = hyb93b.Engine (`run91hf.py`, lane10), W4 arms = engine93hq (`run91hq.py`, lane11: kv4 / kv3 fp32 state, kv2p PACE48). The HF path (`hybrid91.py`, `run5h.py`, PACE48 on kv arms) ran only in the smoke `E-0091-smoke-hybrid-g3` and the r5 rows, which the E-0091 report lists as discarded.
- **E-0096 main table**: engine; kv4 / kv3 fp32 state, kv2p PACE48; fp hyb93b.
So every E-0090 / p1 "W4 + KVb" number includes PACE48 state quantization, and E-0096 kv4 / kv3 and p2 kv4norot do not.

Status of p3: **running** (E-0096-p3-a, E-0096-p3-b; analysis by the p3-finalize helper). Cost so far: smoke ~0.1 GPU-h; full run ~2 x 1 h = ~2 GPU-h expected (cap 4).

## Cleanup (p3 call)
Deleted: nothing yet. Left on purpose: results/p3/smoke/ and results/p3/smoke2/ (cited by smoke.md, 2.1 MB + 0.4 MB), the running jobs' results/p3/full/, the p3-finalize helper (needed to write the table).
- 2026-12-11 exec_p3: wrote code/p3/{tf3.py, analyze3.py, lane3.sh, launch3.sh, finalize3.sh}, results/p3/{smoke.md, smoke/, smoke2/}, results/logs/E-0096-p3*.log, jobs.jsonl lines, this section; ran smoke jobs E-0096-p3smoke-a/-b/smoke2 (GPUs 2, 4), launched E-0096-p3-a/-b, started helper E-0096/p3-finalize. Outside experiments/E-0096: process/helpers.txt and process/helpers/E-0096-p3-finalize.log (written by kit.sh bg).

## Probe p4 (descriptive, NOT part of the locked verdict; prereg untouched)
Question: p3 showed p1 / E-0090 used PACE48 state and p2 kv4norot fp32 state. Arm **kv4norot_pace** isolates the state codec at a fixed engine path.
Arm: code/p4/run96p4.py = p2/run96p2.py (engine93hq awqclipstd W4, KIVI-4, rotation off via norot.py, same 200 items, sampler, seeds, cap 32,768, scorer; 2 shards) with one change, the PACE48 state done as run96.py does for kv2p:
- run96.py:20 `pace_on = a.arm == 'kv2p'` -> p4 `pace_on = a.arm in ('kv2p', 'kv4')`
- run96.py:29 `pace = R.calibrate_pace(model, tok)[0] if pace_on else None` (unchanged line, now on)
- run96.py:33 `rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)`, and :65 `Q.EnginePKQ(model, kvb=..., pace_on=pace_on, graph=False, pace=pace)` (unchanged lines, now on).
Rows -> /SSD/actquant_rloop/E-0096/p4/raw/kv4_pace_s{0,1}.jsonl.

Known answer (results/p4/check_state.json, results/p4/smoke.md): state after prefill, 2 prompts, p4 setup vs the kv2p setup (KIVI-2, Hadamard): **bitwise equal, 24/24 linear layers, both prompts**. Contrast p4 vs fp32-state engine: differs in 24/24 layers (max abs 5.47 / 8.92). Smoke: 2 items x 256 tokens ran without error. Prompts are short (70 / 59 tokens), so this checks the prefill-end state only, not the decode-time PACE rounding.

Run: **E-0096-p4-run** (GPU 2, detached; shard 0/2 then 1/2 in one job, resume-safe: rerun `bash code/p4/launch.sh 2` on an empty GPU continues by item id; PI may start shard 1 elsewhere with run96p4.py --shard 1/2 --tag _s1). Not finished at the end of this call; no result yet.
Analysis: `source code/env.sh; python code/p4/analyze.py` -> results/p4/p4_table.md (contrasts kv4norot_pace - kv4norot = STATE codec, kv4norot_pace - p1 = PATH at PACE48; paired, common items only, n printed; by level, subject, failure types, first differing token).
Status of p4: **running**. Cost this call: ~0.1 GPU-h (check + smoke); the run itself ~1-3 GPU-h by p2's pace.

## Cleanup (p4 call)
Deleted: nothing. Left on purpose: /SSD/actquant_rloop/E-0096/p4/smoke (small, cited), results/p4/check_state.json, the running job's raw dir.
- 2026-12-11 exec_p4: wrote code/p4/{norot.py,check_state.py,run96p4.py,launch.sh,analyze.py}, results/p4/{check_state.json,smoke.md}, results/logs/E-0096-p4{check,smoke,-run}.log, jobs.jsonl lines, this section; launched E-0096-p4-run on GPU 2. Nothing outside experiments/E-0096 and /SSD/actquant_rloop/E-0096/p4/ changed.

## Probe p5 (descriptive, NOT part of the locked verdict; prereg untouched) — status: running (handed over)
Question: which state codecs of the T-4 menu avoid the +0.018 nats/token that PACE48 adds on long fp traces (p3)?

### Codecs found (files read)
| codec | where | bits / element |
|---|---|---|
| fp32 state | reference (no `sq.apply`) | 32 |
| PACE48 (+ int8 k/v buffer) | `E-0068/code/arms68.py:calibrate_pace` -> `E-0064/code/arms.py:pace48_int8buf` (StateQuant `pace48`, E-0054 clone) | 6.44 (RESEARCH.md T-4 menu; E-0054 Table 2 cell) |
| GGA@44 | `E-0067/code/statecodecs.py:GGACodec` (RTN codes), plan `E-0067/results/gga_plan.pt` | 4.75 (T-4 menu); the run records `E-0067 bytes_formula` value in the .pt (`bpv`) |
| GGA@44 + PW-S8 | `statecodecs.make_arm('gga+pw-rtn')` | 5.78 (T-4 menu); `bpv` recorded |
| uniform 8-bit | no project-own codec. Nearest: StateQuant `presets.rtn(bits=8, axis='k', group=32)` (per-token RTN, library); E-0072 `arms72.py` has only rtn/weyl 6 and 7 bit (E-0072: collapse) | `bits_per_value(128,128)` recorded |
No uniform-8 codec of the project's own exists; `rtn8` (library) is run as the uniform 8-bit entry.

### Method
`code/p5/tf5.py` = `code/p3/tf3.py` (HF batch 1, teacher-forced fp traces 91 / 309 / 407 / 427, W4 awqclipstd, Sess90 KIVI-4 when `--kv kv4`) with `--state {fp,pace,gga,gpw,rtn8}` and `--kv {fp,kv4}` (state context = `sq.apply(model, method)`, same as p3's `rt.context()`). KV fp = BF16 cache. `code/p5/analyze5.py` -> `results/p5/p5_table.md`: dNLL vs the p3 bf16 `fp` reference and vs the same-KV fp32-state run, token-weighted, 512-token block bootstrap, bins 0-2K/2-4K/4-8K/8K+, share dNLL>1, per trace. The KV4 rows for fp32 and PACE48 state are the p3 `hf_one_fp` / `hf_one_pace` runs (same code, not re-run).

### Smoke (results/p5/smoke, trace 91, first 300 tokens, GPU 4; run E-0096-p5smoke rc 0)
Ran gga/kv fp, rtn8/kv4, fp32/kv fp end to end (mean NLL 0.2451 / 0.2116 / 0.2152 on 300 tokens); .pt files written. Not a verdict run.

### Run status
- E-0096-p5-r1: 7 workers OOM'd at start (14-15 GiB each, GPU 4); killed by exact pid; end line `failed` in jobs.jsonl; outputs deleted.
- **E-0096-p5-r1b** (GPU 4, 5 parallel workers, 20 runs = 5 state codecs x 4 traces, KV fp), launched ~2026-12-11 (START stamp in `results/logs/E-0096-p5-r1b.log`). Expected ~1.5-2 h (3 GPU-h cap; GGA is ~2x slower per token than fp32 state in the smoke).
- Still to do after r1b: (1) `bash code/p5/finalize5.sh` -> `results/p5/p5_table.md`; (2) KV4 round for the best non-PACE codec: `bash code/p5/lane5q.sh E-0096-p5-r2 4 $PWD/results/p5/full 5 <state>,kv4,91 <state>,kv4,309 <state>,kv4,407 <state>,kv4,427` (GPU 4 only when free), then finalize5.sh again. No results yet; no claims.

### Cleanup (p5 call)
Deleted: results/p5/full of the failed r1 (killed). Left on purpose: results/p5/smoke (cited), the running job's results/p5/full.
- 2026-12-11 exec_p5: wrote code/p5/{tf5.py,lane5.sh,lane5q.sh,launch5.sh,analyze5.py,finalize5.sh}, results/p5/smoke, results/logs/E-0096-p5{smoke,-r1,-r1b}.log, jobs.jsonl lines, this section. Nothing outside experiments/E-0096 changed.

## PI: p4 reading (2026-12-11 07:36 UTC, results/p4/p4_table.md)
- STATE codec at fixed engine path (kv4 no-rot): PACE48 - fp32 state = -19.0 [-25.5, -12.5] acc on 200, cap +19.0 [+12.5, +25.5], +3,723 tokens; finished-item accuracy unchanged (96.7 vs 96.3): the whole loss is unfinished thinking.
- PATH at PACE48 (engine vs HF): +0.5 [-5.5, +6.5]: the p1-vs-p2 19.5-pt gap is entirely the state codec. Loss concentrates in L4 / L5 (81 -> 56, 73 -> 49).
- A +0.018 nats/token teacher-forced state cost (p3/p5) maps to -19 points in 32K free generation: teacher-forced dNLL badly under-predicts long-generation harm.
