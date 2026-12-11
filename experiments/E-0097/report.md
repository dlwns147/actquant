status: ready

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
