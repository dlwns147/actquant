status: done

# Report E-0097 (exec_1: engineering only; no arm, pick or MATH item run)

## Milestones
- [x] code written: code/engine97.py (per-layer K / V widths), lib97.py, known97.py, mem97.py, score97.py, test97.py, job.sh, env.sh
- [x] sanity test: known answers (a) kv4, kv3 bitwise; (b) stored codes; (c) B 1 vs B 16: all PASS; scorer (d): PASS (max 0.00193 vs 0.002)
- [ ] smoke through the production scorer: not applicable in this call (no arm run; results/smoke/smoke.md has the known answers; code hash 36559b26b9a012cb (my 8 files: engine97 env job known97 lib97 mem97 score97 test97; code/prep97*.py and run97.py were added by another session during this call, not run or reviewed by me) at the time of the last run)
- [ ] full run launched: no (prereg is a draft; launch.sh / finalize.sh not written in this call)
- [ ] done

## Known answers (details in results/smoke/smoke.md, known97.json, test97.json)
- (a) all layers K4 / V4 vs engine93hq kv4, and all 3 vs kv3, 4 E-0090 items (idx 0-3), greedy, cap 1,024: tokens identical and every per-step max logit identical (4/4 and 4/4). PASS.
- (b) mixed K [4,2,3,4,2,3,4,2] / V [2,4,3,2,4,3,2,4] on attention layers [3,7,11,15,19,23,27,31]; 2 prompts, 200 decode steps (prefill pack and ring pack both used): the dequantized stored codes equal e61 fq_masked (K, bk) / fq_asym (V, bv) of the recorded rotated BF16 inputs for 16 of 16 (layer,row) pairs, 0 differing values. PASS.
- (c) mixed config B 1 vs B 16, 8 items (idx 0-7), cap 1,024 (all 8 hit the cap): tokens and max logits identical 8/8. PASS.
- (d) scorer vs production decode: 4 fp traces (E-0090 items idx 10-13, W4 packed + fp KV, seeded sampling T 1 top-k 20, 2,048 tokens each), 8 components (attention-layer j, part, width): (0,K,2) (3,V,2) (7,K,3) (2,V,3) (5,K,4) (6,V,4) (1,K,2) (4,V,2) x 4 traces = 32 pairs. |dNLL_teacher-forced - dNLL_decode| max 0.00193, sd 0.00050, mean -0.00041 (TF lower); every value is in results/smoke/test97.json. PASS by the registered 0.002, margin 0.00007. Mean diff by part / width: K2 -0.00017, K3 -0.00017, K4 -0.00025, V2 -0.00076, V3 -0.00022, V4 -0.00033 (V is biased low in the scorer; worst pair (3,V,2) trace 0: TF -0.00097 vs decode +0.00096). fp teacher-forced vs fp decode log-prob of the generated token: mean abs 0.0062 / 0.0080 / 0.0041 / 0.0068 nats per trace.
- Read with care: the single-component dNLL values themselves are small (mean over traces: K2 0.0011, K3 0.0001, K4 0.0001, V2 0.0006, V3 0.0003, V4 -0.0001 nats / token, teacher-forced) and of the same order as the TF-vs-decode noise (sd 0.0005) and the per-trace sd; on 2,048-token traces a single component is barely above this noise. Long (16K) traces and 48 traces average it down; not measured here.
- A first run of (d) failed (max 0.0024) because of a harness bug (driver used item 0's choose for every row); fixed in test97.py, old output results/smoke/test97_harness_bug.json.

## Deployment memory function (results/mem/mem97.json, log results/logs/E-0097-mem.log)
Engine with MF = B = 16 (env E93_MF=16 + module patch: every KV buffer and the recurrent state have 16 rows, no 32-row padding), prompt reservation = longest of the 200 items (1414 tokens) + 32,768 + 16 -> Tmax 34304, Tcap 34816; synthetic prompts (832 tokens, 16 rows), 7 decode steps; peak = torch max allocated after reset at engine creation (weights resident 2.9859 GiB, no CUDA-graph, PACE off, fp32 state).
Model: peak = weights + B x rec_slot + c + B x sum over 8 attention layers of nkv x (D x Tcap x bk / 8 + D x (Tcap / 32) x 4 + Tcap x D x bv / 8 + Tcap x (D / 32) x 4 + 2 x 64 x D x 2); rec_slot 50331648 bytes; the KV formula equals the allocated KV bytes exactly (residual 0 bytes for all 4 configs); the state allocation is 24 MiB above B x rec_slot (conv states), absorbed in c. c fitted as the mean residual: 0.2815 GiB (per-config values 0.274-0.305).
| config (K / V widths per attention layer) | KV alloc GiB | state alloc GiB | measured peak GiB | model peak GiB | residual GiB |
|---|---|---|---|---|---|
| kv4 ([4, 4, 4, 4, 4, 4, 4, 4] / [4, 4, 4, 4, 4, 4, 4, 4]) | 5.3438 | 0.7734 | 9.3849 | 9.3613 | +0.0236 |
| kv3 ([3, 3, 3, 3, 3, 3, 3, 3] / [3, 3, 3, 3, 3, 3, 3, 3]) | 4.2812 | 0.7734 | 8.3224 | 8.3303 | -0.0079 |
| kv2 ([2, 2, 2, 2, 2, 2, 2, 2] / [2, 2, 2, 2, 2, 2, 2, 2]) | 3.2188 | 0.7734 | 7.2599 | 7.2678 | -0.0079 |
| mixed ([4, 2, 3, 4, 2, 3, 4, 2] / [2, 4, 3, 2, 4, 3, 2, 4]) | 4.2812 | 0.7734 | 8.3224 | 8.3303 | -0.0079 |

Per KV width: bytes per token and layer follow the formula (K + V at 4 bits: 5.34 GiB at B 16, 3: 4.28, 2: 3.22); kv3 and the mixed config (mean width 3) have the same KV bytes. The residual of kv4 (+0.024 GiB) is the largest.

## Scorer timing (results/smoke/test97.json, "timing_16k")
Plain HF teacher-forced pass of one 17,384-token sequence (prompt 1,000 + 16,384 generated), W4 packed, GDN reference torch path (fla not installed), 1 RTX PRO 6000 (GPU shared only with nothing on that card): fp pass 1.93 s (peak 6.7 GiB); component pass K width 2 at layer 3: 2.27 s (peak 8.7 GiB), at layer 31: 2.27 s; V width 2 at layer 3: 2.30 s (peak 11.9 GiB). Whole forward each time (no layer-major reuse). 48 components x 3 widths x 2 parts = 48 options (8 layers x 2 parts x 3 widths) x 48 traces = 2,304 passes ~ 1.5 GPU-h at 2.3 s, plus 48 fp passes.

## Calls
- 2026-12-11 · exec_1: built engine97 (per-layer K / V widths), ran known answers a-c (job E-0097-known, GPU 0), memory function (E-0097-mem, GPU 3), scorer test + timing (E-0097-scorer failed on a harness bug, E-0097-scorer2 passed; GPU 3), a debug job E-0097-dbg (GPU 3; its script deleted) · files changed: only inside experiments/E-0097 (code/*, results/*, jobs.jsonl, report.md); nothing outside.

## Breakdown and outputs
No MATH arm was run. Per-component values per trace: results/smoke/test97.json; known answers per item: results/smoke/known97.json.

## Deviations from the prereg
- Sanity (a) of the prereg says "4 items"; run as 4 items for kv4 and kv3 each, cap 1,024 (brief). (b) stored-codes comparison uses the engine's own rotated BF16 inputs captured at pack time (the quantizer input), compared with the e61 fake quantizer.
- The decode reference of scorer test (d) is hyb93hp.EngineR (fake rotated KIVI, which engine93hq's packed storage equals bitwise per E-0093), with only the tested component quantized; the packed engine has no fp-KV layer (widths 2-4 only).
- Scorer baseline for dNLL is the plain model's fp pass; the quantized-component pass uses an explicit fp32-score attention in that layer (rotated), so the 0.0004 mean TF-vs-decode offset above includes this numerics difference.

## Problems / what a fix round needs
- The scorer margin to the registered tolerance is 0.00007 (V components biased low by ~0.0003-0.0008 on 2,048-token traces); the PI may want the tolerance applied to means over components / a V-bias check on long traces before the full calibration.
- Not built in this call (not in the brief): the hybrid progressive port (arm 6), launch.sh / finalize.sh, picks.

## Cleanup
- Deleted: code/__pycache__, code/dbg97.py (debug script), /tmp/claude-0 job stdout files.
- Left on purpose: results/logs/*.log, results/smoke/*, results/mem/mem97.json, jobs.jsonl lines (known, mem, scorer, scorer2, dbg). No GPU process of mine is running.

## exec_3 (2026-12-11)
**Calibration list built, smoke passed, fp calibration run launched (not waited for).**
- `results/items/calib48.json` (+ `calib48_info.json`), built by `code/prep97c.py`: MATH **train** rows, level 3-5, boxed gold; eligible 5,536 after removing (whitespace-stripped problem text) MATH-500 (500), E-0090's 200, new200 (200), E-0094's 48 calibration candidates; `random.Random(97003).sample(eligible, 48)`. Overlap check of the picks with each excluded set: 0 / 0 / 0 / 0. Levels: L3 9, L4 11, L5 28. Subjects: algebra 7, count&prob 4, geometry 9, interm. algebra 9, number theory 7, prealgebra 8, precalculus 4. Item ids `mathtrain|<row>`, idx = 100000 + train row (per-item seed 64000 + idx, never equal to a test item's).
- Smoke `E-0097-calib-smk` (GPU 1, exit 0): 1 item (mathtrain|133), cap 64, 64 tokens, row fields as run96 (gen_ids, margins, lps, ents). Smoke output deleted.
- Run `E-0097-calib48-fp` (GPU 1, pid 727173, detached, resume-safe by item id): `code/run97.py --arm fp --sel all --items calib48.json`, cap 32,768, out `/SSD/actquant_rloop/E-0097/calib/fp.jsonl`, log `results/logs/E-0097-calib48-fp.log`; jobs.jsonl launch / submitted lines, end line written by the job. If it dies, rerun the same command.
- No results yet (no traces read); not a registered-metric smoke.
Calls: 2026-12-11 · exec_3: calib48 list, smoke, launched fp calibration run · changed: code/prep97c.py, results/items/calib48*.json, results/logs/*, jobs.jsonl, report.md.
Cleanup: deleted /SSD/actquant_rloop/E-0097/calib_smoke (tiny). Left on purpose: calib/ (running job).

## exec_4 (2026-12-11): short-context sensitivity (arms 2 / 3) and progressive KV4->KV2 port (arm 6)
Code hash of code/ at the end of this call: 9720093ffa495c62 (includes files by other sessions). My files: short97.py, short97_summ.py, engine97pg.py, known97pg.py, mem97pg.py. GPU 3 only (GPU-h used ~0.4).

### 1. Short-context sensitivity (results/scores/short_kl.json, short_kl_summary.json; log E-0097-short-kl.log)
Setup: WikiText-2 raw test split ('\n\n'-joined, Qwen tokenizer, 297,193 tokens, 145 windows of 2,048 available), 32 non-overlapping 2,048-token windows chosen by random.Random(970).sample (indices in the json), W4 awqclipstd packed, state fp32, the other layers fp KV. One component = attention layer j (0..7 = layers 3, 7, ..., 31) K or V at width w; whole window treated as decode (every query sees the KIVI-quantized prefix, last 32-63 tokens fp; score97 rule). KL(fp || quantized) from the bf16 logits, mean over 2,047 positions, then over 32 windows. 48 components (16 x {2,3,4}); per-window values stored.
Mean KL (nats / token x 1e-3), rows = layer j 0..7:
| j | K2 | V2 | K3 | V3 | K4 | V4 |
|---|---|---|---|---|---|---|
| 0 | 6.11 | 6.20 | 2.12 | 2.23 | 1.48 | 1.40 |
| 1 | 5.03 | 3.84 | 1.72 | 1.26 | 0.89 | 0.84 |
| 2 | 3.78 | 2.40 | 1.07 | 0.94 | 0.69 | 0.62 |
| 3 | 2.49 | 1.99 | 0.87 | 0.82 | 0.57 | 0.57 |
| 4 | 2.13 | 1.76 | 0.79 | 0.74 | 0.53 | 0.51 |
| 5 | 1.59 | 0.97 | 0.65 | 0.52 | 0.45 | 0.42 |
| 6 | 2.29 | 1.97 | 0.72 | 0.67 | 0.44 | 0.43 |
| 7 | 1.69 | 4.91 | 0.56 | 0.80 | 0.32 | 0.42 |
Ranking of layers (K + V summed), most sensitive first: w2: 0, 1, 7, 2, 3, 6, 4, 5; w3: 0, 1, 2, 3, 4, 6, 7, 5; w4: 0, 1, 2, 3, 4, 6, 5, 7. Max / min layer sum: 4.8 (w2), 3.7 (w3), 3.9 (w4); the top layer holds 25 / 26 / 27 % of the sum of the 8 layers. Spearman over the 16 components between widths: w2-w3 0.92, w3-w4 0.92, w2-w4 0.72. Layers 0 and 1 are the top two at w3 and w4 in 1,000 window-bootstraps (top component is in layer 0-1 in 100 %; 82 % at w2, where layer 7 V is third); mean Spearman of bootstrap vs full ranking 0.985 / 0.996 / 0.996.
How flat: not flat in the mean (about 4-5x between layers), monotone-ish decreasing with depth except layer 7 V at w2 (4.9e-3, 3rd largest) and layer 5 (smallest at w2, w3). Heavy windows: layer 0 K / V at w2 range 0.0013-0.048 / 0.0015-0.058 per window; the single largest window carries 25 % / 29 % of the mean there (medians over windows: 0K 2.4e-3, 0V 2.5e-3 versus means 6.1e-3, 6.2e-3), so layer 0's lead at w2 rests on a few windows; at median the layers 0-4 and 6 lie within 2.3-3.1e-3 (K2) and layer 7 V is the largest V (4.8e-3). Per-window values: short_kl.json.
Note: score97's own TF-vs-decode check (exec_1) covered 2,048-token traces and 8 components, not these windows.

### 2. Arm 6: progressive KV4 -> KV2 on the hybrid (code/engine97pg.py)
Port: engine93pg's rule on engine97's per-layer buffers, attention layers only (8). Row stores KV4 for its first s generated tokens; after the step in which its generated count reaches s, all packed positions [0, done) are re-quantized from the stored KV4 values: x4 = (deq4 @ H^T fp32 -> BF16), codes2 = Q2(rot(x4)); later positions are quantized from raw rotated values at 2 bits; ring (64) and state untouched.
Deviation from engine93pg (stated in the file header): no arena aliasing. The E-0080 qk_packed / pv_packed kernels take a contiguous [rows, D, T*b/32] tensor, so the 4-bit and 2-bit layouts cannot be strided views of one buffer. Each attention layer holds a 4-bit set of capacity T4 = round-up-1024(p + s + 128) and a 2-bit set of capacity Tcap; both are allocated and charged; the 4-bit set stays allocated (dead) after a row's switch. s >= cap allocates no 2-bit set (T4 = Tcap = engine97 uniform KV4). Attention runs per phase over the rows of that phase and selects per row; a phase with no row is skipped.
Known answers (results/smoke/known97pg.json, log E-0097-known-pg4.log; first runs pg / pg2 / pg3 were stopped or failed: see Calls):
| known answer | expected | actual | result |
|---|---|---|---|
| (a) stored K / V after the switch vs fake quantizer: [0, d) = fq2(rot(bf16(fq4(Kraw) @ H^T))), later = fq2(Kraw); 2 prompts, s = 96, 300 steps, B 2; 8 layers x 2 rows | 0 differing values | 16 / 16 pairs, 320 tokens each (switch at done 128 and 96), k_diff 0, v_diff 0 | PASS |
| (b) s = cap = 2,048: tokens + per-step max logits identical to engine97 uniform KV4, 8 items (lengths 2048, 1803, 2048 x 6) | identical | identical 8 / 8 | PASS |
| (c) B 1 vs B 16, 8 items, cap 2,048, s = 512 (prompt reservation 1,414 -> T4 3,072 < Tcap 4,096; every row switches) | identical tokens and max logits | identical 8 / 8 (all hit the cap 2,048) | PASS |
A first run of (a) differed in 5 of 327,680 K values of one (layer, row) because requant multiplied a non-contiguous float tensor (different matmul path); fixed with .contiguous(), then 0 differences. Context (not a registered test): with s = 512 the first generated token that differs from uniform KV4 (greedy, 8 items) is at position 26, 208, 248, 364, 547, 15, 461, 535 (items 0-7); items 0-4, 6, 7 diverge before the switch at 512. I did not isolate the cause; a candidate is the different fp32 split count of the T4 = 3,072 4-bit set vs uniform's Tcap = 4,096 (not tested).
Memory (B 16, deployment reservation: prompt 1,414 + 32,768 -> Tcap 34,816; results/mem/mem97pg.json, log E-0097-mem-pg.log):
| s | T4 | KV allocated GiB (4-bit set + 2-bit set + ring) | uniform KV4 / KV3 / KV2 for reference (mem97) |
|---|---|---|---|
| 1,024 | 3,072 | 3.69 | 5.34 / 4.28 / 3.22 |
| 2,048 | 4,096 | 3.84 | |
| 4,096 | 6,144 | 4.16 | |
| 8,192 | 10,240 | 4.78 | |
| 12,288 | 14,336 | 5.41 | |
| 16,384 | 18,432 | 6.03 | |
The progressive arm's KV bytes are KV4(T4) + KV2(Tcap): 0.156 GiB per 1,024 tokens of s (4-bit set) on top of 3.53 GiB for the 2-bit set at 34,816 (all per layer, 8 layers, 16 rows). A tier fit by memory function (weights + state + c + KV): s with KV bytes <= the tier's KV bytes (tier KV values are not recomputed here).
Extra peak at the switch (B 16, 16 rows switching one after another, per layer and row, transient above allocated before): 21.1 MiB at done 864 (s 64) and 69.5 MiB at done 2,848 (s 2,048); one requant takes ~1 ms per layer and row. Chunks are 4,096 tokens, so the transient is bounded by the 4,096-token chunk (not measured above done 2,848). Whole-run peak with s 2,048 at B 16 (synthetic 832-token prompts, 2,051 steps): 7.75 GiB (KV alloc 3.84, state 0.77, weights 3.02 GiB). Charge on top of the memory function: transient <= ~0.07 GiB measured , the memory function itself must use KV4(T4) + KV2(Tcap).
- 2026-12-11 · exec_4: item 1 short-context KL (job E-0097-short-kl, GPU 3), item 2 engine97pg + known answers (E-0097-known-pg, -pg2, -pg3 stopped / failed on bugs fixed in code, -pg4 passed) + memory (E-0097-mem-pg) · files: code/short97.py, short97_summ.py, engine97pg.py, known97pg.py, mem97pg.py, results/scores/short_kl.json, short_kl_summary.json, results/smoke/known97pg.json, results/mem/mem97pg.json, results/logs/E-0097-{short-kl,known-pg*,mem-pg}.log, jobs.jsonl, report.md; nothing outside the experiment folder

### exec_4 Cleanup / open points
- Deleted: code/__pycache__, results/smoke/known97pg_a.json (partial duplicate of known97pg.json), lock dir /SSD/actquant_rloop/E-0097-gpu3.lock. Left: all logs, jobs.jsonl lines (the stopped runs known-pg2 rc 143 and known-pg3 are intentional kills of my own pids).
- Open: the progressive arm's tier fit (s) is not chosen here (no tier values frozen); the 4-bit set is not freed after the switch (memory charged both); the early divergence from uniform KV4 at s = 512 (above) is not explained; arm 6 was not run on MATH items.

## exec_5 (2026-12-11): arm 4 objective (long dNLL on the 48 calibration traces) and arm 6 pre-switch equality
Code hash of code/ at the end: ea4a6372f3a49261 (includes files by other sessions). GPUs 1 and 3 only; GPU-h about 2.3 (2 x 0.75 h scoring, 0.5 h known answers).

### 1. Arm 4: per-component dNLL_long (results/scores/long_dnll.json, long_dnll_summary.json; code/long97.py, long97_summ.py; logs E-0097-long-s0, -s1; raw rows /SSD/actquant_rloop/E-0097/long/shard{0,1}.jsonl)
Setup: the 48 fp calibration traces (calib/fp.jsonl; lengths 1,689-32,768, mean 15,665; 5 hit the cap and are kept at the cap), prompts rebuilt from calib48.json (length asserted equal to the stored prompt_len). score97 rule (teacher-forced, one attention layer's K or V at width w, rest as deployed: W4 awqclipstd packed, fp32 state, other KV fp), dNLL = mean over all generated tokens of lp_fp - lp_q, mean over the 48 traces with equal weights. 48 components x 48 traces = 2,304 passes, 0 failures. Shards split by trace (sorted by length, alternating). Pass time 0.2 s (1.7K tokens) to ~5 s (32K). A one-trace smoke (E-0097-long-smoke, trace 11, 48 components) ran first, deleted. Not run: the exec_1 tolerance check on traces this long (exec_1: V components are biased low by 0.0003-0.0008 on 2,048-token traces).
Mean dNLL_long (nats / token x 1e-3), (SE over 48 traces):
| j | K2 | V2 | K3 | V3 | K4 | V4 |
|---|---|---|---|---|---|---|
| 0 | 0.182 (0.039) | 0.107 (0.040) | 0.019 (0.030) | 0.017 (0.033) | -0.046 (0.032) | 0.035 (0.035) |
| 1 | 0.430 (0.050) | 0.327 (0.047) | 0.067 (0.042) | 0.057 (0.035) | 0.071 (0.030) | 0.004 (0.026) |
| 2 | 0.709 (0.063) | 0.548 (0.058) | 0.127 (0.032) | 0.049 (0.031) | 0.047 (0.031) | 0.038 (0.030) |
| 3 | 1.002 (0.084) | 0.685 (0.072) | 0.160 (0.039) | 0.065 (0.033) | 0.041 (0.032) | 0.008 (0.029) |
| 4 | 0.721 (0.067) | 0.386 (0.051) | 0.223 (0.042) | 0.031 (0.034) | 0.036 (0.027) | 0.016 (0.033) |
| 5 | 0.328 (0.055) | 0.173 (0.042) | 0.083 (0.038) | 0.044 (0.029) | -0.007 (0.030) | -0.051 (0.032) |
| 6 | 0.447 (0.060) | 0.377 (0.046) | 0.033 (0.029) | 0.061 (0.032) | 0.019 (0.023) | -0.010 (0.025) |
| 7 | 0.143 (0.041) | 0.274 (0.070) | -0.001 (0.027) | 0.025 (0.032) | 0.002 (0.019) | -0.003 (0.024) |
(j = attention layer 0..7 = model layers 3, 7, ..., 31.)
- Ranking of layers (K + V summed, most sensitive first): w2: 3, 2, 4, 6, 1, 5, 7, 0; w3: 4, 3, 2, 5, 1, 6, 0, 7; w4: 2, 1, 4, 3, 6, 7, 0, 5. Top component: (3, K) at w2, (4, K) at w3, (1, K) at w4. Short-context ranking (short_kl) top layers: 0, 1 at w3 / w4; so the long ranking puts layers 0 and 7 last at w2 / w3, where short puts layer 0 first.
- Flatness: layer sums x1e-3: w2 0.29-1.69 (max / min 5.8, top layer 24.7 % of the sum of 8), w3 0.025-0.255 (10.3, 24.0 %), w4 -0.058-0.085 (min negative, undefined; sum of 8 = 0.2). Components with negative mean: 0 (w2), 1 (w3), 5 (w4). Median per-component SE: 0.053 / 0.033 / 0.030 x1e-3. At w2 the spread between components (0.14-1.0) is 3-19 SEs; at w3 the top component 0.223 is 5 SEs, most others 0-3 SEs; at w4 every mean lies within 2.3 SEs of 0 (largest 0.071 with SE 0.030): w4 is at noise level, its ranking is not resolved.
- Spearman, 16 components, long vs short_kl (rho, p): w2 -0.03 (0.91), w3 0.01 (0.97), w4 0.44 (0.09). Over the 8 layer sums: w2 -0.40 (0.32), w3 0.02 (0.96), w4 0.41 (0.32). The two objectives are unrelated at w2 and w3.
- Stability (1,000 trace-bootstraps): top component = (3, K) in 995 / 1,000 at w2; (4, K) 875, (3, K) 116 at w3; (1, K) 509, (2, K) 151, (3, K) 127, (2, V) 77, (0, V) 77 at w4. Mean Spearman of bootstrap vs full ranking: 0.97 / 0.80 / 0.79.
- Per-trace spread of the top components (is the lead carried by a few traces?):
| comp | mean x1e-3 | median | fraction of traces > 0 | largest trace share of the sum | top-5 traces share | mean without 3 largest | mean capped (5) / finished (43) | Spearman with trace length |
|---|---|---|---|---|---|---|---|---|
| w2 (3, K) | 1.00 | 1.00 | 100 % | 6.5 % | 22.7 % | 0.90 | 0.95 / 1.01 | -0.12 |
| w2 (4, K) | 0.72 | 0.75 | 93.8 % | 4.6 % | 20.9 % | 0.67 | 0.48 / 0.75 | -0.21 |
| w2 (2, K) | 0.71 | 0.72 | 95.8 % | 5.9 % | 22.1 % | 0.65 | 0.96 / 0.68 | -0.24 |
| w3 (4, K) | 0.22 | 0.18 | 77.1 % | 11.3 % | 39.2 % | 0.17 | 0.11 / 0.24 | -0.27 |
| w3 (3, K) | 0.16 | 0.17 | 70.8 % | 9.0 % | 42.5 % | 0.13 | 0.11 / 0.17 | -0.25 |
| w3 (2, K) | 0.13 | 0.11 | 72.9 % | 12.5 % | 46.7 % | 0.09 | 0.10 / 0.13 | -0.10 |
| w4 (1, K) | 0.07 | 0.05 | 60.4 % | 15.4 % | 65.8 % | 0.04 | 0.01 / 0.08 | -0.16 |
| w4 (2, K) | 0.05 | 0.06 | 62.5 % | 30.6 % | 106.7 % | 0.01 | -0.12 / 0.07 | -0.19 |
At w2 the lead is spread over all traces (no trace above 8 % of any top-4 sum, 94-100 % of traces positive). At w3 it is moderately concentrated (top 5 traces 39-47 %). At w4 it is carried by a few traces (top-5 share 66 % to >100 %; after removing the 3 largest traces the means fall to 0.01-0.04). The per-trace dNLL decreases with trace length (Spearman -0.1 to -0.4 for the top components); capped traces (5) are not larger than finished ones for the top w2 / w3 components except (2, K) w2 (0.96 vs 0.68). Quarter-trace means are stored in the shard rows (not summarised here). No generated-output examples: the scorer does not generate (teacher-forced on fixed traces).

### 2. Arm 6: divergence from uniform KV4 before the switch — cause and fix
Cause found (tested): the 4-bit buffer's capacity T4 (3,072 at s 512) differs from the uniform engine's Tcap (4,096). The score row passed to softmax (length T4 + W instead of Tcap + W) and the PV split-sum (T4 / SPLIT_T partials instead of Tcap / SPLIT_T) change the fp32 reduction shape, so the phase-0 output differs in the last bits from uniform KV4 and greedy tokens diverge (first differing token at 26-547 before; the 7 early ones were all before s = 512).
Fix (code/engine97pg.py, PKLayerPG97.Tref + _phase_attend): the 4-bit set pads its scores with -inf to Tref = Tcap before the softmax and pads the PV partials with zeros to Tcap / SPLIT_T before the sum(0); the packed buffers, their allocation and the charged memory are unchanged (transient only: [rows x Hh x Tcap] fp32 scores, 35 MB per layer at B 16, Tcap 34,816, not measured). The 2-bit set and s >= cap (T4 = Tcap, no padding) are unchanged.
Known answers (results/smoke/known97pg2.json, log E-0097-known-pg5.log; exec_4 answers re-run on the patched code in results/smoke/known97pg.json, log E-0097-known-pg6.log; the exec_4 file kept as known97pg_exec4.json):
| known answer | expected | actual | result |
|---|---|---|---|
| s = 512, 8 items, cap 2,048, B 8: first s generated tokens and per-step max logits equal uniform KV4 | identical | identical 8 / 8; first differing token (after the switch) at 542, 545, 576, 595, 547, 772, 555, 535 | PASS |
| s = 1,024 (same) | identical | identical 8 / 8; first differing token 1,073, 1,149, 1,061, 1,157, 1,038, 1,049, 1,043, 1,140 | PASS |
| (a) stored K / V after the switch vs fake quantizer | 0 differing values | 16 / 16 pairs, k_diff 0, v_diff 0 | PASS |
| (b) s = cap: tokens + max logits identical to uniform KV4, 8 items | identical | identical 8 / 8 | PASS |
| (c) B 1 vs B 16, s = 512, 8 items | identical | identical 8 / 8 | PASS |
Memory numbers of exec_4 (results/mem/mem97pg.json) unchanged (allocation is the same). Arm 6 not run on MATH items; tier fit of s not chosen.

### exec_5 Calls / Cleanup
- 2026-12-11 · exec_5: arm-4 scoring (E-0097-long-smoke, -long-s0 GPU 1, -long-s1 GPU 3), arm-6 pre-switch test (E-0097-known-pg5) and exec_4 answers re-run (E-0097-known-pg6), GPU 1 · files: code/long97.py, long97_summ.py, known97pg2.py, engine97pg.py (edited: Tref padding), results/scores/long_dnll*.json, results/smoke/known97pg.json (overwritten by the rerun), known97pg2.json, known97pg_exec4.json (copy of the exec_4 file), results/logs/E-0097-{long-*,known-pg5,known-pg6}.log, jobs.jsonl, report.md; nothing outside the experiment folder except /SSD/actquant_rloop/E-0097/long/ (raw shard rows, 748 KB).
- Deleted: code/__pycache__, the one-trace smoke rows. Left on purpose: /SSD/actquant_rloop/E-0097/long/ (per-trace quarters and short means used by nothing else yet), all logs. No process of mine is running.

### exec_6: uniform KV2 arm (fp32 state) — launched, not finished
- Arm `kv2` added to code/run97.py: engine97.EnginePKQ97 with kvb = {every attention layer: (2, 2)}, W4 awqclipstd packed, KIVI-2 + Hadamard, fp32 recurrent state, no PACE; new option `--shard k/n` (item j -> shard j mod n). Same items, sampler, seeds, cap 32,768 as the other arms.
- Known answer (code/known97k2.py, results/smoke/known97k2.json, log E-0097-k2-known.log): all-2 engine97 vs engine93hq kv2 (no PACE), 4 items, cap 1,024, greedy: expected identical tokens and per-step max logits; actual identical 4 / 4 (1,024 tokens each). PASS.
- Smoke: run97 kv2, 2 new200 items, cap 64, B 2: 2 rows written (/SSD/actquant_rloop/E-0097/smoke/kv2.jsonl), kv_alloc 0.25 GiB, state fp32 1.55 GiB, peak 5.0 GiB. No accuracy reading (cap 64).
- Full runs (detached, 24 h, no timeout, resume-safe, GPUs 0 and 1): E-0097-kv2-s0 (pid 746138) and E-0097-kv2-s1 (pid 746163), each via code/kv2_chain.sh k: E-0090 items shard k/2 -> /SSD/actquant_rloop/E-0097/raw/kv2_e90s{k}.jsonl, then the first job to finish claims (mkdir kv2_new200.claim) and runs all 200 new200 items -> raw/kv2_new200.jsonl; the other ends. Code hash at launch c73a7d1be269e2a4. Status: running, nothing waited for. Results: none yet.
- exec_6 Calls: 2026-12-11 · exec_6: added the kv2 arm and --shard, known answer, smoke, launched the two shards · files: code/run97.py (edited), code/known97k2.py, code/kv2_chain.sh, results/smoke/known97k2.json, results/logs/E-0097-{k2-known,kv2-s0,kv2-s1}.log, jobs.jsonl, report.md; outside: /SSD/actquant_rloop/E-0097/{smoke/kv2.jsonl, raw/kv2*}.
- Cleanup: deleted code/__pycache__. Left: smoke rows (cited), logs, the two running jobs. GPU cost of this call ~0.1 GPU-h.

## exec_7 (2026-12-11): decision tier Tc, picks, arm launcher, arm 4 launched
Code hash of code/ at the end: d8fbb7a8333295af (includes files by other sessions). Files: code/picks97.py, run97m.py (copy of run97.py + arms pick / pg; run97.py untouched because kv2 jobs were live), arm_chain.sh, launch_arm.sh, results/tiers.json, results/picks/Tc_*.json.

**Tier (Q-045), results/tiers.json.** Memory function of exec_1 (B 16, Tcap 34,816): peak = const 4.0490 GiB (weights + state + c) + KV; KV formula checked to 0 bytes against kv2 / kv3 / kv4 rows. Uniform KV2 peak 7.2678 GiB, KV3 8.3303 GiB; **Tc = 7.7990 GiB, cap with +1 % = 7.8770 GiB, KV budget 3.8280 GiB** (KV2 3.21875, KV3 4.28125).

**Picks at Tc** (K / V width per attention layer j = 0..7; costs clamped at 0 as in E-0094 / search_mckp; knapsack = exact DP, 1 MiB unit, 16 modules x {2, 3, 4}; grid = 6,561 products of 4 groups of 2 layers (K widths 3^4 x V widths 3^4), best by the same objective; fitting ones counted):
| arm | K | V | modeled peak GiB | slack GiB | objective |
|---|---|---|---|---|---|
| 1 uniform (KV2; KV3 does not fit) | 2 2 2 2 2 2 2 2 | 2 2 2 2 2 2 2 2 | 7.2678 | 0.609 | |
| 2 knapsack short_kl | 3 3 3 3 2 2 3 2 | 3 3 3 2 2 2 2 3 | 7.8654 | 0.0116 | 2.384e-2 (KL) |
| 3 grid short_kl | 3 3 3 3 2 2 2 2 | 3 3 2 2 2 2 3 3 | 7.7990 | 0.0780 | 2.557e-2 |
| 4 knap_long long_dnll | 2 3 3 3 3 2 3 2 | 2 2 3 3 3 2 3 2 | 7.8654 | 0.0116 | 2.35e-3 (dNLL) |
| 6 progressive KV4->KV2 | s = 1,408 (T4 3,072) | | 7.8396 | 0.0374 | |
All four picks differ (no tie). Arm 4 with unclamped costs: identical pick. Arm 6: KV = KV4(T4) + KV2(Tcap) + ring (model reproduces the 6 measured allocations of mem97pg to 0 bytes) + extra charge 105.5 MiB (max measured switch transient 69.5 MiB at done 2,848, B 16 + 36 MiB for the Tref pad scores, ~35 MB per layer, exec_5, not measured); s = 1,536 would need T4 4,096 (KV 3.84 GiB + extra, peak above the cap), so 1,408 is the latest multiple of 128 that fits. Switch transients for larger done than 2,848 are not measured (chunk-bounded, exec_4). Arm 1 = uniform KV2 = the exec_6 kv2 rows (running); arm 0 = E-0096 fp rows + E-0097 new200 fp.
Arm 4 picks layers 0, 5, 7 at K2 / V2 (V also 2 at layer 1), 3 at the rest (K 3: layers 1-4, 6; V 3: layers 2-4, 6); arm 2 spends width in layers 0-2 first (short_kl ranks layers 0, 1 top). Per-layer overlap of arm 4 with arm 2: the pick files are in results/picks/.

**Launcher.** code/launch_arm.sh <pickkey> <gpu> [smoke] (keys 2_knap_short_kl, 3_grid_short_kl, 4_knap_long, 6_progressive; refuses a busy GPU; jobs.jsonl lines; chain: E-0090's 200 then new200, resume-safe, rows /SSD/actquant_rloop/E-0097/raw/Tc_<key>_{e90,new200}.jsonl, no timeout). Smoke (2 items, cap 256, B 2, GPU 1; rows /SSD/actquant_rloop/E-0097/smoke7/, logs results/logs/E-0097-Tc-<key>-smoke.log): all four arms exit 0, 2 rows each, 256 tokens, hit_cap (cap 256, no accuracy reading). Not tested in the smoke: the pg switch (s 1,408 > cap 256) on MATH items (known answers of exec_4 / 5 cover it), batch invariance of run97m beyond those.
**Launched:** E-0097-Tc-4_knap_long (GPU 1, pid 757192, detached, chain over 400 items). Status: running; nothing waited for. Arms 2, 3, 6 are for the PI to launch as GPUs free (code/launch_arm.sh).
- Calls: 2026-12-11 · exec_7: tiers.json, picks, run97m.py, arm_chain.sh, launch_arm.sh, 4 smokes, launch of arm 4 · changed: code/picks97.py, run97m.py, arm_chain.sh, launch_arm.sh, results/tiers.json, results/picks/*, results/logs/E-0097-Tc-*, jobs.jsonl, report.md; outside: /SSD/actquant_rloop/E-0097/{smoke7,raw/Tc_4*}.
- Cleanup: deleted code/__pycache__, smoke7 timing files. Left: smoke7 rows (cited), logs, the running arm-4 job. GPU use this call ~0.1 GPU-h plus the running job.

## exec_8 (finalize)
All six Tc arms are complete (400 / 400 units each) and scored. **The two locked readings disagree: `scripts/score.py` returns `hold`; the prereg's text rule (results/verdict_record.json) returns `LOSS`.** Neither is chosen here.
Code hash (all of code/): 5bac8bd232bd5e24; analyzer code/finalize97.py sha256 09232773f524cf76; run by `bash code/finalize.sh` (CPU on gs15 in aqrl_main, about 1 min, log results/logs/E-0097-finalize.log). prereg sha256 matches prereg.lock.

### score.py (`python3 scripts/score.py experiments/E-0097`, full output in verdict.json)
verdict **hold**; problems none; units_short none (400 required); paired.
| row | value (knap_long - knap) | threshold | status | 95% (score.py, 2k) |
|---|---|---|---|---|
| win | 0.000 | above 0.05 | not met | [-0.040, +0.040] |
| kill | 0.000 | below 0.0 | not met | [-0.0375, +0.040] |

### Locked decision rules (results/verdict_record.json)
- Primary knap_long - knap: **0.0 points, 95% [-3.75, +3.75]** (10k), discordant 30 / 30, both correct 257, neither 83.
- REPLACE not met (difference < 5 and lower bound not > 0). LOSS met (upper bound 3.75 < 5). Label: **LOSS**.
- Non-inferiority (Bonferroni-3 lower bound > -3): uniform +0.5 yes; grid -5.5 no; progressive -3.5 no.
- Why they differ: the `predictions` kill row tests the point estimate (< 0.0, strict; it is exactly 0.0), while the text's LOSS tests the upper bound (< +5).
- Mechanism C, item state knap -> knap_long: capped->correct 29, correct->capped 28, capped->capped 59, finished_wrong->capped 5, capped->finished_wrong 3, correct->finished_wrong 2, finished_wrong->correct 1.

### Inventory (results/inventory.json)
Per arm and part: 200 rows, 0 missing, 0 duplicate, 0 foreign ids, 0 gold / idx / cap mismatches, signal arrays as long as the tokens, same prompt length across arms. Timing records show err = null (no OOM).
| arm (group) | pick (K / V, layers j 0..7) | rows used | B | B-16 peak GiB (memory function) | cap 7.877 (Tc +1%) | measured run peak GiB at run B (e90 / new200) |
|---|---|---|---|---|---|---|
| T/fp | fp | E-0096 fp (e90), E-0097-new200-fp | 32 | not bounded (reference) | - | 43.34 / 42.66 |
| T/uniform | 2 all / 2 all | E-0097 kv2 (kv2_e90s0, s1, new200) | 96, 192 | 7.268 | fits | 26.63, 27.20 / 50.02 |
| T/knap | 33332232 / 33322223 | Tc_2_knap_short_kl | 192 | 7.865 | fits | 58.33 / 56.98 |
| T/grid | 33332222 / 33222233 | Tc_3_grid_short_kl | 192 | 7.799 | fits | 57.53 / 56.21 |
| T/knap_long | 23333232 / 22333232 | Tc_4_knap_long | 192 | 7.865 | fits | 58.33 / 56.98 |
| T/progressive | KV4->KV2, s 1,408 | Tc_6_progressive | 192 | 7.840 (incl. 0.103 switch charge) | fits | 56.78 / 55.65 |
- The B-16 peaks are the memory function, not a B-16 measurement of these picks. The runs' allocated KV bytes per row (e90, Tcap 34,816) reproduce the function's KV term for uniform, knap, grid and knap_long; progressive allocates 7.737 before the switch charge. Run peaks are at B 32-192 and are not comparable with Tc.

### Deviations and record gaps
- Arm 1 is the E-0097 kv2 rows, not E-0096 rows (the brief says E-0096): E-0096 has no fp32-state KV2 (only kv2p, with PACE). Same as exec_7.
- Buffer length / batch differ in places: uniform e90 shard 0 ran at Tmax 33,280, the other e90 runs at 34,304 (new200: 33,792); B 32 (fp), 96 (uniform e90), 192 (rest). exec_5 saw a capacity change alter greedy tokens (progressive 4-bit set); the effect on these accuracies is not measured.
- Attention backend: not recorded per run; the loader read (arms68.load_model) passes `sdpa`; the packed engines use their own kernels.
- jobs.jsonl has no end line for E-0097-Tc-4_knap_long (its gs15 log ends `EXIT 0 1797007830`), E-0097-Tc-2-e90 and E-0097-Tc-3-e90 (adopted orphans; 200 rows each; no such pid alive on the check). The project copy of the arm-4 log is not refreshed.
- finalize ran as a foreground command, without its own jobs.jsonl line.
- E-0096 kv3 / kv4 / kv2p and E-0097-new200-kv3 rows are not arms at Tc and were not scored.
- The brief's template paths name experiments/E-0086; everything was written to E-0097.

## Breakdown and outputs
Full tables: results/tables.md; per item: results/outputs.jsonl (answers, failure type, tokens, repeat ratio, margins, entropy, log-prob, text head / tail); summaries: results/metrics.json.

#### Arms (cap 32,768; capped = 0)

| arm | n | acc | e90 | new200 | cap % | closed % | tokens mean / median | failure types | rep capped / finished | margin med | low-margin % | entropy | lp | tail1k margin / entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T/fp | 400 | 85.2 | 87.5 | 83.0 | 8.8 | 91.8 | 12638 / 8822 | {'correct': 341, 'wrong_answer': 24, 'cap_open_think': 33, 'cap_after_think': 2} | 0.327 / 0.183 | 7.27 | 7.5 | 0.348 | -0.285 | 9.67 / 0.244 |
| T/uniform | 400 | 66.0 | 65.0 | 67.0 | 29.2 | 72.5 | 18485 / 16828 | {'correct': 264, 'wrong_answer': 19, 'cap_open_think': 110, 'cap_after_think': 7} | 0.358 / 0.205 | 6.28 | 8.1 | 0.386 | -0.314 | 8.40 / 0.279 |
| T/knap | 400 | 71.8 | 74.5 | 69.0 | 22.8 | 79.0 | 16810 / 14218 | {'correct': 287, 'wrong_answer': 22, 'cap_open_think': 84, 'cap_after_think': 7} | 0.352 / 0.192 | 6.34 | 8.0 | 0.380 | -0.310 | 8.22 / 0.286 |
| T/grid | 400 | 72.2 | 72.5 | 72.0 | 23.5 | 77.2 | 17324 / 15096 | {'correct': 289, 'wrong_answer': 17, 'cap_open_think': 91, 'cap_after_think': 3} | 0.353 / 0.194 | 6.19 | 8.2 | 0.388 | -0.316 | 8.19 / 0.288 |
| T/knap_long | 400 | 71.8 | 74.0 | 69.5 | 23.0 | 78.5 | 16761 / 14134 | {'correct': 287, 'wrong_answer': 21, 'cap_open_think': 86, 'cap_after_think': 6} | 0.367 / 0.191 | 6.43 | 8.0 | 0.382 | -0.311 | 8.60 / 0.272 |
| T/progressive | 400 | 70.2 | 68.5 | 72.0 | 25.2 | 75.2 | 17972 / 16456 | {'correct': 281, 'wrong_answer': 18, 'cap_open_think': 99, 'cap_after_think': 2} | 0.376 / 0.202 | 6.39 | 8.0 | 0.383 | -0.312 | 8.48 / 0.273 |

#### Paired accuracy differences, points [95%] (row-only / other-only)

| contrast | diff | Bonferroni-3 interval |
|---|---|---|
| T/knap_long - T/knap | +0.0 [-3.8, +3.8] (30/30, n 400) | [-4.8, +4.5] |
| T/knap_long - T/uniform | +5.8 [+1.5, +10.0] (52/29, n 400) | [+0.5, +11.0] |
| T/knap_long - T/grid | -0.5 [-4.5, +3.2] (31/33, n 400) | [-5.5, +4.2] |
| T/knap_long - T/progressive | +1.5 [-2.5, +5.5] (36/30, n 400) | [-3.5, +6.2] |
| T/knap_long - T/fp | -13.5 [-17.8, -9.2] (14/68, n 400) | [-18.8, -8.5] |
| T/knap - T/uniform | +5.8 [+1.8, +9.8] (46/23, n 400) | [+0.8, +10.8] |
| T/grid - T/knap | +0.5 [-3.5, +4.5] (34/32, n 400) | [-4.2, +5.2] |
| T/progressive - T/knap | -1.5 [-5.5, +2.5] (30/36, n 400) | [-6.2, +3.5] |
| T/fp - T/knap | +13.5 [+9.2, +17.8] (68/14, n 400) | [+8.5, +18.8] |
| T/fp - T/uniform | +19.2 [+14.8, +23.8] (88/11, n 400) | [+13.8, +24.5] |
| T/fp - T/progressive | +15.0 [+10.8, +19.2] (73/13, n 400) | [+10.0, +20.2] |
| T/fp - T/grid | +13.0 [+9.0, +17.2] (65/13, n 400) | [+8.0, +18.2] |

#### By level: acc / cap % per arm (n); paired knap_long minus

| level | T/fp | T/uniform | T/knap | T/grid | T/knap_long | T/progressive | - knap | - uniform | - grid | - progressive | - fp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Level 3 (n 148) | 90.5 / 4.1 | 75.0 / 20.3 | 83.1 / 12.2 | 79.7 / 14.9 | 81.1 / 14.2 | 79.7 / 15.5 | -2.0 [-8.1, +4.1] (10/13, n 148) | +6.1 [-1.4, +13.5] (20/11, n 148) | +1.4 [-5.4, +7.4] (13/11, n 148) | +1.4 [-4.7, +7.4] (12/10, n 148) | -9.5 [-16.2, -3.4] (5/19, n 148) |
| Level 4 (n 107) | 81.3 / 10.3 | 67.3 / 25.2 | 70.1 / 21.5 | 65.4 / 29.0 | 66.4 / 26.2 | 65.4 / 28.0 | -3.7 [-11.2, +3.7] (6/10, n 107) | -0.9 [-9.3, +6.5] (9/10, n 107) | +0.9 [-7.5, +9.3] (11/10, n 107) | +0.9 [-7.5, +9.3] (11/10, n 107) | -15.0 [-23.4, -7.5] (3/19, n 107) |
| Level 5 (n 145) | 82.8 / 12.4 | 55.9 / 41.4 | 61.4 / 34.5 | 69.7 / 28.3 | 66.2 / 29.7 | 64.1 / 33.1 | +4.8 [-1.4, +11.0] (14/7, n 145) | +10.3 [+3.4, +17.9] (23/8, n 145) | -3.4 [-9.0, +2.1] (7/12, n 145) | +2.1 [-4.1, +8.3] (13/10, n 145) | -16.6 [-24.1, -9.0] (6/30, n 145) |

#### By part: acc / cap % per arm (n); paired knap_long minus

| level | T/fp | T/uniform | T/knap | T/grid | T/knap_long | T/progressive | - knap | - uniform | - grid | - progressive | - fp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e90 (n 200) | 87.5 / 9.0 | 65.0 / 32.0 | 74.5 / 22.5 | 72.5 / 24.5 | 74.0 / 21.5 | 68.5 / 29.0 | -0.5 [-5.5, +4.5] (13/14, n 200) | +9.0 [+3.0, +15.5] (30/12, n 200) | +1.5 [-4.5, +7.5] (20/17, n 200) | +5.5 [-0.5, +11.5] (23/12, n 200) | -13.5 [-19.5, -7.5] (8/35, n 200) |
| new200 (n 200) | 83.0 / 8.5 | 67.0 / 26.5 | 69.0 / 23.0 | 72.0 / 22.5 | 69.5 / 24.5 | 72.0 / 21.5 | +0.5 [-5.0, +6.0] (17/16, n 200) | +2.5 [-3.5, +8.5] (22/17, n 200) | -2.5 [-7.5, +2.5] (11/16, n 200) | -2.5 [-8.0, +3.0] (13/18, n 200) | -13.5 [-19.5, -7.5] (6/33, n 200) |

#### By fp output length (item-level): acc / cap % per arm (n); paired knap_long minus

| level | T/fp | T/uniform | T/knap | T/grid | T/knap_long | T/progressive | - knap | - uniform | - grid | - progressive | - fp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <4K (n 76) | 100.0 / 0.0 | 90.8 / 9.2 | 97.4 / 2.6 | 94.7 / 5.3 | 93.4 / 6.6 | 92.1 / 7.9 | -3.9 [-10.5, +2.6] (2/5, n 76) | +2.6 [-5.3, +10.5] (6/4, n 76) | -1.3 [-9.2, +6.6] (4/5, n 76) | +1.3 [-5.3, +7.9] (4/3, n 76) | -6.6 [-13.2, -1.3] (0/5, n 76) |
| 4-8K (n 106) | 90.6 / 0.0 | 84.0 / 7.5 | 84.0 / 6.6 | 87.7 / 3.8 | 84.9 / 7.5 | 84.0 / 8.5 | +0.9 [-5.7, +7.5] (6/5, n 106) | +0.9 [-5.7, +7.5] (7/6, n 106) | -2.8 [-8.5, +2.8] (3/6, n 106) | +0.9 [-5.7, +7.5] (7/6, n 106) | -5.7 [-11.3, -0.9] (1/7, n 106) |
| 8-16K (n 101) | 92.1 / 0.0 | 70.3 / 22.8 | 79.2 / 11.9 | 76.2 / 17.8 | 76.2 / 15.8 | 78.2 / 12.9 | -3.0 [-10.9, +4.0] (6/9, n 101) | +5.9 [-4.0, +15.8] (17/11, n 101) | +0.0 [-7.9, +7.9] (8/8, n 101) | -2.0 [-9.9, +5.9] (8/10, n 101) | -15.8 [-23.8, -8.9] (0/16, n 101) |
| 16-32K (n 82) | 92.7 / 0.0 | 34.1 / 62.2 | 41.5 / 54.9 | 46.3 / 51.2 | 43.9 / 50.0 | 41.5 / 57.3 | +2.4 [-8.5, +13.4] (12/10, n 82) | +9.8 [-1.2, +20.7] (16/8, n 82) | -2.4 [-14.6, +9.8] (11/13, n 82) | +2.4 [-8.5, +13.4] (12/10, n 82) | -48.8 [-59.8, -37.8] (0/40, n 82) |
| cap (n 35) | 0.0 / 100.0 | 20.0 / 80.0 | 28.6 / 71.4 | 25.7 / 74.3 | 37.1 / 62.9 | 25.7 / 74.3 | +8.6 [-2.9, +20.0] (4/1, n 35) | +17.1 [+5.7, +31.4] (6/0, n 35) | +11.4 [+0.0, +25.7] (5/1, n 35) | +11.4 [+0.0, +25.7] (5/1, n 35) | +37.1 [+20.0, +54.3] (13/0, n 35) |

#### By each arm's own output length: n / acc

| bin | T/fp | T/uniform | T/knap | T/grid | T/knap_long | T/progressive |
|---|---|---|---|---|---|---|
| <4K | 76 / 100.0 | 37 / 100.0 | 56 / 100.0 | 45 / 97.8 | 43 / 97.7 | 47 / 100.0 |
| 4-8K | 106 / 90.6 | 83 / 97.6 | 83 / 96.4 | 90 / 96.7 | 88 / 97.7 | 79 / 92.4 |
| 8-16K | 101 / 92.1 | 78 / 89.7 | 78 / 89.7 | 76 / 89.5 | 90 / 90.0 | 73 / 91.8 |
| 16-32K | 82 / 92.7 | 85 / 89.4 | 92 / 88.0 | 95 / 94.7 | 87 / 89.7 | 100 / 94.0 |
| cap | 35 / 0.0 | 117 / 0.0 | 91 / 0.0 | 94 / 0.0 | 92 / 0.0 | 101 / 0.0 |

#### Finished vs capped (each arm's own): n / acc

| | T/fp | T/uniform | T/knap | T/grid | T/knap_long | T/progressive |
|---|---|---|---|---|---|---|
| finished | 365 / 93.4 | 283 / 93.3 | 309 / 92.9 | 306 / 94.4 | 308 / 93.2 | 299 / 94.0 |
| capped | 35 / 0.0 | 117 / 0.0 | 91 / 0.0 | 94 / 0.0 | 92 / 0.0 | 101 / 0.0 |

#### Transitions other-arm state -> knap_long state (capped / correct / finished_wrong)

| vs | transitions |
|---|---|
| T/knap | {'capped->capped': 59, 'capped->correct': 29, 'capped->finished_wrong': 3, 'correct->capped': 28, 'correct->correct': 257, 'correct->finished_wrong': 2, 'finished_wrong->capped': 5, 'finished_wrong->correct': 1, 'finished_wrong->finished_wrong': 16} |
| T/uniform | {'capped->capped': 63, 'capped->correct': 51, 'capped->finished_wrong': 3, 'correct->capped': 25, 'correct->correct': 235, 'correct->finished_wrong': 4, 'finished_wrong->capped': 4, 'finished_wrong->correct': 1, 'finished_wrong->finished_wrong': 14} |
| T/grid | {'capped->capped': 61, 'capped->correct': 30, 'capped->finished_wrong': 3, 'correct->capped': 30, 'correct->correct': 256, 'correct->finished_wrong': 3, 'finished_wrong->capped': 1, 'finished_wrong->correct': 1, 'finished_wrong->finished_wrong': 15} |
| T/progressive | {'capped->capped': 61, 'capped->correct': 36, 'capped->finished_wrong': 4, 'correct->capped': 24, 'correct->correct': 251, 'correct->finished_wrong': 6, 'finished_wrong->capped': 7, 'finished_wrong->finished_wrong': 11} |
| T/fp | {'capped->capped': 22, 'capped->correct': 13, 'correct->capped': 61, 'correct->correct': 273, 'correct->finished_wrong': 7, 'finished_wrong->capped': 9, 'finished_wrong->correct': 1, 'finished_wrong->finished_wrong': 14} |

#### score.py per-level table (primary contrast)
For length_bin, finished and failure, score.py takes as a level every item that has it in ANY arm, so those levels overlap and are not conditional readings. level, part and fp_length_bin are item-level.
| factor | level | knap_long - knap (points) | 95% | n knap_long / knap |
|---|---|---|---|---|
| level | Level 3 | -2.0 | [-8.1, +4.7] | 148 / 148 |
| level | Level 4 | -3.7 | [-11.2, +3.7] | 107 / 107 |
| level | Level 5 | +4.8 | [-1.4, +11.0] | 145 / 145 |
| part | e90 | -0.5 | [-5.5, +4.5] | 200 / 200 |
| part | new200 | +0.5 | [-5.0, +6.5] | 200 / 200 |
| length_bin | 16-32K | +2.9 | [-3.4, +9.2] | 206 / 206 |
| length_bin | 4-8K | -1.0 | [-5.0, +3.0] | 202 / 202 |
| length_bin | 8-16K | -2.7 | [-7.6, +1.8] | 224 / 224 |
| length_bin | <4K | -3.5 | [-9.6, +1.8] | 114 / 114 |
| length_bin | cap | +0.0 | [-7.3, +7.8] | 193 / 193 |
| finished | capped | +0.0 | [-8.3, +7.3] | 193 / 193 |
| finished | finished | +0.0 | [-3.9, +3.9] | 380 / 380 |
| failure | cap_after_think | +0.0 | [-21.7, +26.1] | 23 / 23 |
| failure | cap_open_think | +1.1 | [-5.9, +8.6] | 187 / 187 |
| failure | correct | +0.0 | [-4.1, +4.1] | 363 / 363 |
| failure | wrong_answer | -8.1 | [-21.6, +2.7] | 37 / 37 |
| fp_length_bin | 16-32K | +2.4 | [-8.5, +13.4] | 82 / 82 |
| fp_length_bin | 4-8K | +0.9 | [-5.7, +7.5] | 106 / 106 |
| fp_length_bin | 8-16K | -3.0 | [-10.9, +4.0] | 101 / 101 |
| fp_length_bin | <4K | -3.9 | [-11.8, +2.6] | 76 / 76 |
| fp_length_bin | cap | +8.6 | [-2.9, +20.0] | 35 / 35 |

### Where the primary reading does and does not hold
- Upper bound < +5 holds overall and on e90 (+4.5); it does not hold on new200 (+6.0), at Level 5 (+11.0; Levels 3 and 4 are below, +4.1 and +3.7), or in the fp-length bins 4-8K (+7.5), 16-32K (+13.4) and cap (+20.0). Subsets have wider intervals.
- Level 5: knap_long - knap +4.8 [-1.4, +11.0], while grid (69.7) is above knap_long (66.2). Levels 3 and 4: -2.0 and -3.7.
- The "by knap output length" table in tables.md conditions on the comparator's own outcome (knap's capped items are all wrong for knap): a selection effect, not a gain.

### Failure types and signals
- Finished outputs are 92.9-94.4% correct in every KV arm (fp 93.4); the arms differ mainly in cap hits (fp 35, knap 91, knap_long 92, grid 94, progressive 101, uniform 117).
- Capped outputs with repeat ratio > 0.5: fp 8 / 35, uniform 19 / 117, knap 16 / 91, grid 18 / 94, knap_long 19 / 92, progressive 22 / 101.
- Median margin (6.19-6.43), low-margin share (8.0-8.2%) and entropy (0.380-0.388) are close among the KV arms; fp 7.27 / 7.5% / 0.348.

### Examples (middle item of each discordant list; m = median margin, H = mean entropy, rep = repeat ratio)
| arm vs knap | item | arm | knap |
|---|---|---|---|
| knap_long win | math\|3469 L4 | correct, 18,472 tok, m 5.38 H 0.408 rep 0.19: "...the residue modulo $13$ is $0$. \boxed{0}" | capped, 32,768, m 5.50 H 0.401 rep 0.32: "Wait, but wait. Wait, I listed $12^{-1}=12$. Wait, but wait." |
| knap_long loss | math\|3242 L3 | capped, 32,768, m 7.00 H 0.339 rep 0.36: "So the period must include 0. Wait, if $d_{19}=0$..." | correct, 32,662, m 10.00 H 0.246: "...the 3rd digit $d_3$ is 2. \boxed{2}" |
| uniform win | math\|3158 L3 | correct, 30,848, m 6.50: "\boxed{Sunday}" | capped, m 13.25 H 0.185 rep 0.68: "* Wait... * Wait... * Wait..." |
| uniform loss | math\|319 L5 | capped, m 14.50 H 0.042 rep 0.92: "Wait. Wait. Wait." | correct, 5,092, m 6.62: "\boxed{8}" |
| grid win | math\|2982 L4 | correct, 23,586, m 6.00: "\boxed{-\frac{1}{2}}" | scored wrong_answer, 24,019, m 5.38: "\boxed{-1/2}" |
| grid loss | math\|3122 L5 | capped, m 6.75 rep 0.28: "Does this include 1 and the number itself?" | correct, 29,774: "\boxed{16592}" |
| progressive win | math\|3279 L5 | correct, 31,342, m 4.25: "\boxed{152/225}" | cap_after_think, m 4.00 H 0.489 |
| progressive loss | math\|3521 L5 | capped, m 7.12 rep 0.30: "* Wait, but wait." | correct, 14,673: "\boxed{981}" |
| fp win | math\|3017 L3 | correct, 10,379: "\boxed{(A)}" | scored wrong_answer, 20,120: "\boxed{A}" (gold "\text{(A)}") |
| fp loss | math\|40 L5 | capped, m 13.88 H 0.177 rep 0.74: "I'll write. Okay. I'll write." | correct, 3,271 |

**Scorer flag for the audit: the registered scorer marks equivalent answers wrong.** I read the 22 knap `wrong_answer` rows by eye: all but 3 (math|974, math|2716, math|4391) look equivalent to gold (e.g. "-1/2" vs `-\frac{1}{2}`, "A" vs "(A)", "12x - 34" vs "-34 + 12x"); my judgment, not a registered check. The other arms' wrong_answer rows (fp 24, uniform 19, grid 17, knap_long 21, progressive 18) were not read. finalize87.score was applied unchanged to every arm and all numbers above use it.
Post-hoc bound, not registered: counting every finished (not capped) output as correct, knap_long - knap = -0.25 points, 95% [-4.25, +3.75] (upper bound still < +5). This does not bound every possible re-scoring, and the absolute accuracies and the gaps to fp would move.

### exec_8 Calls
- 2026-12-12 · exec_8: wrote the analyzer, smoke (4 units per arm), full scoring of 6 x 400 rows, score.py · files changed: code/finalize97.py, code/finalize.sh, results/{per_unit.jsonl, outputs.jsonl, metrics.json, verdict_record.json, tables.md, inventory.json, finalize.done, logs/E-0097-finalize.log}, results/smoke/{smoke.md (appended), per_unit.jsonl, outputs.jsonl, metrics.json, verdict_record.json, tables.md, inventory.json}, verdict.json, report.md; nothing outside the experiment folder. No GPU used, no git commit.

### exec_8 Cleanup
- Deleted: the gs15 copy of finalize97.py and the gs15 temporary output folder final_tmp; one scratchpad file. Left on purpose: raw rows on gs15 (/SSD/actquant_rloop/E-0097/raw 1,015 MB, E-0096/raw 333 MB) for the audit; results/smoke/ (cited by smoke.md).
