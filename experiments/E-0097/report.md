status: running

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
