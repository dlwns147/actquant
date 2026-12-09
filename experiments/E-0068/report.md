status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0068

**Full run finished and finalized (exec_2).** All 7 arms ran on every endpoint. finalize.sh ok (per_unit 21925 rows, outputs 9100, problems none);
results/finalize.done lists the registered run ids. score.py --out verdict.json: `verdict: none`, lock_ok true; the only problem is
"no predictions block in prereg.md" (measurement prereg, by design). Full tables: results/tables.md; examples: results/examples.md.
Finalize code hash: see Calls.

## Milestones
- [x] code written: code/{env.sh, job.sh, quant_weights.sh, items68.py, arms68.py, gsm68.py, lc68.py, memory68.py,
  sanity68.py, finalize68.py, smoke.sh, launch.sh, finalize.sh}. Verbatim copies of the reused modules are in code/ too:
  awqgptq61.py, e61.py and common59.py (E-0061); arms.py, sampler.py and scorer.py (E-0064); score66.py (E-0066).
- [x] weights: E-0061's AWQ+GPTQ pipeline run on Qwen3.5-4B at W4 and W3 g128 (prep jobs E-0068-prep-awqgptq-w4 and -w3, both
  done, rc 0, about 6 min each). Output: /SSD/huggingface/actquant_E-0068/qweights/w{4,3}.safetensors (7.13 GB each,
  dequantized BF16) and meta in results/qweights/. Relative Frobenius error: W4 0.1237, W3 0.2646.
- [x] sanity test: 17/17 PASS (results/smoke/smoke.md, sanity.json).
- [x] smoke through the production scorer: 7 arms × every endpoint on 2 items (11 jobs, all rc 0). Outputs:
  per_unit.jsonl (213 lines), metrics.json and outputs.jsonl. score.py runs with lock_ok true. Its only "problem" is
  that the prereg has no predictions rows, which is by design (measurement prereg). The known-answer contrast
  reproduces (smoke.md).
- [x] full run launched and ended (PI)
- [x] done (finalize + score.py)

## What launch.sh runs (exactly the registered arms and units)
| endpoint | units per arm | settings |
|---|---|---|
| 1 GSM8K non-thinking | 300 fresh test ids (results/items.json: Random(68068) draw from the 819 test ids never run by the project) | greedy AND E-0064 SeededSampler (seed 64000+id), 1K cap, bs 100; E-0064/E-0066 token-level scorer (score66) |
| 2 GSM8K thinking | the same 300 | sampled, 16K cap, bs 50; accuracy, cap rate, loop rate (8-gram repeat > 0.5), tokens to </think> |
| 3 Long-context retrieval | 100 MK-NIAH plus 100 lookup items at each of 16K and 64K (400 per arm) | E-0061 generators and locked answer rule; first-answer-token margin, gold log p, top-5 |
| 4 Memory | 7 arms × seqlen 16/32/64/128K × batch 1/16 | memory68.py in finalize.sh (formula, with the format packed-checked; see below) |

Lanes (each lane runs its jobs one after another; caps from E68_MEM_GIB):

| GPU | lane T (56 GiB cap) | lane L (30 GiB cap) |
|---|---|---|
| 0 | think a0 → think a1 | nothink a0…a6 → lc mk16k → lc lk16k |
| 1 | think a2 → a3 → a4 | lc mk64k |
| 4 | think a5 → a6 | lc lk64k |

Estimate (based on smoke speed and E-0066's 4B bs-50 think speed):
- One think arm takes about 2.5 h (6 batches of 50, 16K steps each).
- LC 64K takes about 4 h per task (about 140 s per item for all 7 arms).
- LC 16K takes about 1.3 h per task.
- Nothink takes about 0.7 h for all arms.

Wall time is about 7.5 h on GPU 1 and about 5 h on GPUs 0 and 4. That is about **18 GPU-h** of occupancy, against a cap of 24. Peak memory measured in the smoke was 26.3 GiB for LC 64K. The think peak at bs 50 and 16K is an estimate (about 42 GiB: E-0066 measured 63.7 GiB at bs 50 and 32K in BF16). It has not been measured at full length.

## Arms as built (arms68.py)
| arm | weights | KV | GDN state |
|---|---|---|---|
| a0 | BF16 | BF16 | FP32 (native: the GDN kernels keep S in fp32) |
| a1 | BF16 | HybridQuant KV4: asym int4, per-token g128, rounded at write | HybridQuant S8EF: int8 g128, fp32 error-feedback residual (hybridquant.hooks, E-0054 port) |
| a2 | AWQ+GPTQ W4 g128 (gates in_proj_a/b, norms, embedding BF16) | KIVI KV4: K per-channel, V per-token, groups of 32, last 32 tokens BF16 | S8EF (same QuantSpec, e61.Sess61 after every forward call) |
| a3 | W4 | KIVI KV2 | S8EF |
| a4 | W4 | KIVI KV4 | PACE-4/8 + int8 k/v buffer (E-0064 pace48_int8buf, calibrated on the W4 model) |
| a5 | W4 | KIVI KV4 | FP32 |
| a6 | AWQ+GPTQ W3 g128 | KIVI KV4 | S8EF |

## Memory (endpoint 4)
From memory68.py on the smoke's PACE report. finalize.sh recomputes it from the full a4 run.
- Bytes are formula-based. The W, KIVI and S8 formats were checked equal to real bit-packed tensors (sanity test 6), but the run itself fake-quantizes.
- PACE uses statequant.report.
- The S8EF error-feedback residual is counted as implemented: fp32, 4 B/value. This makes S8EF state (40.4 bits/value) larger than the FP32 state (32).
- Vision tower, MTP head and activations are excluded.

| arm | weights GiB | state MiB/seq (bits/value) | KV KiB/token | 16K x1 | 16K x16 | 32K x1 | 32K x16 | 64K x1 | 64K x16 | 128K x1 | 128K x16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 7.83 | 48.0 (32.00) | 32.00 | 8.38 | 16.60 | 8.88 | 24.60 | 9.88 | 40.60 | 11.88 | 72.60 |
| a1 | 7.83 | 60.6 (40.38) | 8.50 | 8.03 | 10.92 | 8.16 | 13.05 | 8.43 | 17.30 | 8.96 | 25.80 |
| a2 | 2.96 | 60.6 (40.38) | 10.01 | 3.17 | 6.43 | 3.33 | 8.93 | 3.64 | 13.93 | 4.27 | 23.93 |
| a3 | 2.96 | 60.6 (40.38) | 6.01 | 3.11 | 5.43 | 3.21 | 6.93 | 3.39 | 9.93 | 3.77 | 15.93 |
| a4 | 2.96 | 9.7 (6.44) | 10.01 | 3.12 | 5.64 | 3.28 | 8.14 | 3.59 | 13.14 | 4.22 | 23.14 |
| a5 | 2.96 | 48.0 (32.00) | 10.01 | 3.16 | 6.24 | 3.32 | 8.74 | 3.63 | 13.74 | 4.26 | 23.74 |
| a6 | 2.54 | 60.6 (40.38) | 10.01 | 2.76 | 6.02 | 2.92 | 8.52 | 3.23 | 13.52 | 3.85 | 23.52 |

## Calls
- 2026-12-09 · exec_1: built and smoked arms a0–a6, then handed over (status ready, nothing launched).
  - Built the W4 and W3 AWQ+GPTQ 4B weights, the item draw, the GSM and LC runners, the memory model, sanity, finalize and launch.
  - Files changed: everything under experiments/E-0068/{code, results, jobs.jsonl, report.md}.
  - Outside the experiment: only /SSD/huggingface/actquant_E-0068/qweights/w{4,3}.safetensors (new assets, not project code).

## Breakdown and outputs
Source: results/tables.md (all per-arm, paired, discordant and token tables) and results/examples.md. GSM8K: 300 fresh test items per arm; LC: 100 per task per arm.

### Endpoints 1-2: GSM8K accuracy (cap rate; loop rate for think)
| arm | nothink greedy | nothink sample | think 16K sample | think cap | think loop | think closed | tokens to </think> median (closed) |
|---|---|---|---|---|---|---|---|
| a0 | 0.897 (0.033) | 0.887 (0.043) | 0.827 | 0.143 | 0.000 | 0.857 | 2954 |
| a1 | 0.907 (0.027) | 0.890 (0.053) | 0.847 | 0.110 | 0.000 | 0.893 | 3048 |
| a2 | 0.867 (0.060) | 0.857 (0.090) | 0.803 | 0.173 | 0.027 | 0.833 | 3095 |
| a3 | 0.870 (0.057) | 0.860 (0.087) | 0.690 | 0.293 | 0.033 | 0.717 | 3278 |
| a4 | 0.867 (0.070) | 0.867 (0.073) | 0.807 | 0.170 | 0.000 | 0.843 | 3090 |
| a5 | 0.897 (0.037) | 0.860 (0.080) | 0.803 | 0.173 | 0.027 | 0.830 | 3371 |
| a6 | 0.733 (0.197) | 0.590 (0.333) | 0.403 | 0.587 | 0.130 | 0.443 | 4996 |

Failure types (think): a0 cap_open_think 43 / wrong_number 9; a1 32 / 13; a2 50 / 7; a3 85 / 5; a4 47 / 7; a5 51 / 7; a6 167 / 3 (plus cap_after_think 1-9). Nothink: failures are mostly cap_nothink (a6: 59 greedy, 100 sample, of 300) and wrong_number (16-23 in every arm).
Mean think tokens: a0 6133, a1 5748, a2 6577, a3 7870, a4 6554, a5 6658, a6 12050.

### Paired gaps (arm - ref; discordant = arm-only correct / ref-only correct; 95% paired bootstrap CI)
Vs a0:
| endpoint | a1 | a2 | a3 | a4 | a5 | a6 |
|---|---|---|---|---|---|---|
| nothink greedy | +0.010 [-0.010,+0.030] 6/3 | -0.030 [-0.057,-0.003] 4/13 | -0.027 [-0.060,+0.007] 8/16 | -0.030 [-0.063,0.000] 8/17 | 0.000 5/5 | -0.163 [-0.210,-0.120] 3/52 |
| nothink sample | +0.003 8/7 | -0.030 [-0.063,+0.003] 8/17 | -0.027 [-0.057,0.000] 6/14 | -0.020 [-0.050,+0.010] 8/14 | -0.027 [-0.060,+0.003] 8/16 | -0.297 [-0.350,-0.243] 2/91 |
| think 16K | +0.020 [-0.027,+0.067] 28/22 | -0.023 [-0.073,+0.023] 24/31 | -0.137 [-0.197,-0.083] 18/59 | -0.020 [-0.070,+0.030] 27/33 | -0.023 [-0.070,+0.020] 21/28 | -0.423 [-0.487,-0.363] 10/137 |
| think cap (events: arm-only/ref-only hit cap) | -0.033 22/32 | +0.030 35/26 | +0.150 [+0.093,+0.210] 64/19 | +0.027 37/29 | +0.030 33/24 | +0.443 144/11 |
| think loop (arm-only/ref-only looped) | 0 0/0 | +0.027 [+0.010,+0.047] 8/0 | +0.033 10/0 | 0 0/0 | +0.027 8/0 | +0.130 39/0 |

Vs a5 (same W4 + KIVI KV4; differs in the GDN state): nothink greedy a2 -0.030 [-0.057,-0.007] 3/12, a4 -0.030 [-0.060,0.000] 5/14, a1 +0.010; nothink sample a2 -0.003, a4 +0.007; think a2 0.000 25/25, a4 +0.003 25/24, a3 -0.113 [-0.163,-0.060] 16/50, a6 -0.400 [-0.460,-0.340] 9/129, a1 +0.043 [-0.003,+0.090] 30/17; think cap a1 vs a5 -0.063 [-0.113,-0.017] 17/36, a4 vs a5 -0.003 26/27; think loop a4 vs a5 -0.027 [-0.047,-0.010] 0/8, a1 vs a5 -0.027 0/8, a2 vs a5 0.000 8/8. Full table: results/tables.md.

Tokens to </think>, paired on items closed in both arms (arm - a0): a1 -19 (236 joint), a2 +458 (223), a3 +866 (195), a4 +714 (224), a5 +532 (225), a6 +3271 (120 of 300). Closed counts: a0 257, a1 268, a2 250, a3 215, a4 253, a5 249, a6 133.

### Endpoint 3: long-context retrieval accuracy (100 items per task; first-answer-token margin median)
| arm | mk16k | lk16k | mk64k | lk64k |
|---|---|---|---|---|
| a0 | 1.00 (7.88) | 1.00 (6.97) | 1.00 (9.12) | 1.00 (7.31) |
| a1 | 1.00 (7.50) | 1.00 (6.84) | 1.00 (9.00) | 1.00 (7.19) |
| a2 | 1.00 (8.50) | 1.00 (7.06) | 1.00 (8.62) | 1.00 (7.59) |
| a3 | 1.00 (8.12) | 0.98 (6.38) | 0.98 (7.50) | 1.00 (7.03) |
| a4 | 1.00 (8.44) | 1.00 (6.38) | 1.00 (8.62) | 1.00 (6.50) |
| a5 | 1.00 (8.75) | 1.00 (6.72) | 1.00 (8.75) | 1.00 (7.34) |
| a6 | 0.99 (6.25) | 1.00 (6.28) | 1.00 (6.62) | 0.98 (6.59) |
Every miss is a wrong_record (no malformed, no cap). All paired CIs include 0 (at most 2 discordant items per cell). The endpoint is at ceiling (a0 = 100% on all four tasks); the margins and gold log p show only small shifts (a6 gold first-token log p median -0.13 / -0.16 on lk16k / lk64k vs -0.01 for a0; a3 and a4 -0.02..-0.03).

### Endpoint 4: memory (GiB; formula-based, not measured, see deviation 7)
| arm | weights | state MiB/seq | KV KiB/token | 16K x1 | 16K x16 | 32K x1 | 32K x16 | 64K x1 | 64K x16 | 128K x1 | 128K x16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 7.83 | 48.0 | 32.00 | 8.38 | 16.60 | 8.88 | 24.60 | 9.88 | 40.60 | 11.88 | 72.60 |
| a1 | 7.83 | 60.6 | 8.50 | 8.03 | 10.92 | 8.16 | 13.05 | 8.43 | 17.30 | 8.96 | 25.80 |
| a2 | 2.96 | 60.6 | 10.01 | 3.17 | 6.43 | 3.33 | 8.93 | 3.64 | 13.93 | 4.27 | 23.93 |
| a3 | 2.96 | 60.6 | 6.01 | 3.11 | 5.43 | 3.21 | 6.93 | 3.39 | 9.93 | 3.77 | 15.93 |
| a4 | 2.96 | 9.7 | 10.01 | 3.12 | 5.64 | 3.28 | 8.14 | 3.59 | 13.14 | 4.22 | 23.14 |
| a5 | 2.96 | 48.0 | 10.01 | 3.16 | 6.24 | 3.32 | 8.74 | 3.63 | 13.74 | 4.26 | 23.74 |
| a6 | 2.54 | 60.6 | 10.01 | 2.76 | 6.02 | 2.92 | 8.52 | 3.23 | 13.52 | 3.85 | 23.52 |

### Strongest equal-byte arm per endpoint
No two arms have equal bytes, so I compare within the W4 + KIVI-KV4 group a2 / a4 / a5 (the same weights and KV; memory 128K x16: a4 23.14 < a5 23.74 < a2 23.93 GiB) and report the other arms by their own bytes.
- nothink greedy: a5 0.897 (a2 0.867, a4 0.867). a5 - a2 = +0.030 CI [+0.007,+0.057]; a5 - a4 = +0.030 CI [0.000,+0.060].
- nothink sample: a4 0.867 (a2 0.857, a5 0.860); differences within noise (a4 - a5 +0.007 CI [-0.023,+0.037]).
- think 16K: a4 0.807, a2 0.803, a5 0.803; no difference. a4 has no loops (a2 and a5: 8 each, 0 in a4) and the lowest memory of the three.
- LC: all three at 1.00 on all four tasks; a4 has the lowest margin on lk16k (6.38) and lk64k (6.50) vs 7.06 / 7.59 (a2).
- Outside the group: a1 (BF16 weights, 25.80 GiB at 128K x16) is the best on nothink greedy and think (0.907 / 0.847) at 8.96 GiB at 128K x1, but it is not byte-equal to the W4 arms (weights 7.83 vs 2.96 GiB); a3 (KV2, 15.93 GiB) loses 0.137 on think (CI [-0.197,-0.083]) and 0.020-0.027 on nothink; a6 (W3, 23.52 GiB) is lowest on every GSM endpoint (think 0.403, 167 of 300 hit the 16K cap, 39 loops).

### Failure types and real examples
Counts per arm: see the failure column in results/tables.md (above for think). In the think endpoint, accuracy loss goes with the cap rate rather than with wrong numbers: wrong_number falls (a0 9 -> a3 5, a6 3) as cap_open_think rises (43 -> 85, 167); among the items closed with </think>, a3 and a6 close later (see paired tokens above). Wrong LC answers are wrong_record picks of another record, with a negative margin (examples below).
Examples (from results/examples.md, vs a0):
- a1 think win: idx 16, gold 230, arm '230' correct, 9146 tok, </think> at 8649, margin median 3.12; a0 hit the cap at 16384 tok (margin 2.88). a1 loss: idx 78, gold 6, arm cap_open_think 16384 tok (margin 4.25); a0 '6' at 15194 tok.
- a3 think win: idx 77, gold 100, arm '100' in 2205 tok; a0 cap_open_think. a3 think loss: idx 8, gold 45, arm cap_open_think, margin median 3.12, low-margin frac 0.128; a0 '45' at 4965 tok, margin 6.12.
- a3 lk16k loss: s68016-63, gold 'grand ape', arm ' white turtle.' (wrong_record, margin -0.88, gold log p -1.27); a0 correct, margin 2.88.
- a3 mk64k loss: mk68164-23, gold '6470474', arm '1600431.' (margin -0.12, gold log p -0.76); a0 margin 8.38.
- a6 think loss: idx 8, gold 45, arm cap_open_think; a6 mk16k loss: mk68116-42, gold '6760848', arm '9660672.' (margin -0.12); a6 lk64k loss: s68064-36, gold 'rich vole', arm ' dry worm.' (margin -2.00, gold log p -2.26).
- a2, a4, a5 think wins on idx 16 (230): 14938, 11985 and 11071 tokens; a0 hit the cap on that item. Their losses are cap_open_think (a2 idx 24: 16384 tok vs a0 1861 tok, margin 9.00).
Per-step margin / entropy / p(token) traces are in results/raw/gsm/*.traces.npz; per-item rows in results/outputs.jsonl.

## Deviations from the prereg / interpretations (for the pre-launch check)
1. **Model path.** Qwen3.5-4B is not under /SSD/huggingface/Qwen, so I used the legacy copy /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B. E-0054, E-0064 and E-0066 used the same copy.
2. **a1 weights are BF16.** The prereg names no weight quantizer for a1. HybridQuant (E-0054) is a KV + state recipe.
3. **"KV4" in a4, a5 and a6 is read as KIVI KV4,** the same as a2. The prereg's "W4" in a3, a4 and a5 is the same AWQ+GPTQ W4 as a2.
4. **Endpoint 3 count.** "100 items each" is read as 100 per generator per length, so 4 × 100 per arm. If the PI meant 100 per length (50 + 50), the LC cost halves: drop to `--n 50` in launch.sh.
5. **Long-context prefill semantics.** Prefill is chunked in 1024-token calls for memory; each arm keeps its own published semantics:
   - **KIVI arms:** the prompt runs in full precision and is quantized at the prompt end, then after every call. a2, a3 and a5 share one W4 prefill.
   - **a1:** K/V are rounded at write from the first token. The state hook is on only from the last prefill call, as a single-call prefill would do. EF runs from there inside one context.
   - **a4:** PACE positions are counted inside one statequant.apply over the prefill and the answer.
6. **Smoke only:**
   - The think cap was overridden to 2048; the full run uses 16384.
   - The GSM smoke used 2 train items, so the 300 test items stay unseen.
7. **Endpoint 4 is formula-based** with packed-size checks (above), not a residency measurement of the run, because all quantizers run as fake quant. Activations and allocator slack are not counted.
8. **Batching.** Think runs use bs 50 and nothink runs use bs 100, the same for every arm. Batch membership follows the fixed item order. Each item's sampler seed does not depend on its batch.

## Problems / what a fix round needs
None open. Risks for the check:
- The think memory at bs 50 and 16K is estimated, not measured. The cap is 56 GiB; if it is hit, the job fails with an OOM. The runners resume per batch, so lowering `--bs` and relaunching continues where it stopped.
- The GPUs are shared with E-0067 on 2, 3, 5 and 7. The time estimate assumes the same contention as in the smoke.

## Cleanup
- exec_2: deleted nothing; started no background process. Left on purpose: all raw outputs and logs (cited), the two qweights files in /SSD/huggingface/actquant_E-0068 (2 x 7.13 GB; PI may delete now that every run ended).
- **Deleted:** nothing beyond the failed first sanity log, which is kept, renamed and cited (results/logs/E-0068-sanity.try1.log). No temporary folders or caches were created. PYTHONDONTWRITEBYTECODE is set in env.sh. The background wait loop of this call has ended.
- **Kept on purpose:**
  - /SSD/huggingface/actquant_E-0068/qweights/w4.safetensors and w3.safetensors (2 × 7.13 GB): inputs of the full run.
  - results/smoke/ (836 KB): cited by smoke.md, for the audit.
  - results/logs/: every job's log.
  - results/items.json: the locked item draw.
  - results/qweights/*_meta.json: quantization meta.

## Calls (exec_2, 2026-12-09)
Finalized. Appended `supersedes` lines to jobs.jsonl for each replacement run (think-a1-g0, think-a3-g5, think-a4-g7, think-a6-g6, lc-mk16k-g2, lc-lk16k-g5, nothink-a1to6-g0 for nothink a1..a6); changed only the completeness check in code/finalize.sh to accept a superseding `done` run. Ran finalize.sh (ok) and score.py --out verdict.json. Filled this report. Files changed: code/finalize.sh, jobs.jsonl (appended), results/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md, memory.json, finalize.done}, verdict.json, report.md. No GPU used. Code hash after the change: see below.

## Calls (fix round 1, 2026-12-09)
Fixed the 2 issues of launch_1.md, both in code/finalize68.py only: (1) new table "Tokens to </think>, paired by item":
per arm vs a0 and vs a5, jointly closed count, arm/ref closed counts, means on the joint items, gap in tokens ("undefined"
when the joint count is 0; also in metrics.json `paired["think_end_pos|arm|ref"]`), plus arm-only / ref-only closed counts.
(2) The paired table has an `event` column and the discordant headings read "arm-only event / ref-only event" with the
event per metric: correct, hit cap (think_cap), looped (think_loop); arithmetic unchanged. Re-ran finalize68 on the smoke
rows (per_unit 213, outputs 98, problems none; results/smoke/tables.md, metrics.json regenerated; per_unit.jsonl
unchanged in content) and score.py on results/smoke (lock_ok true, no problems). Smoke: a1 vs a0 has 0 jointly closed
items -> gap undefined; item 51 cap row now reads "hit cap, arm-only 0, ref-only 1". New code hash: `45ae158c60efb2663f0d44d3b2766d1c7bbef82f7d80c3bb68e3ab73c955e1cc`.
Changed files: code/finalize68.py, results/smoke/{tables.md,metrics.json,per_unit.jsonl,outputs.jsonl,examples.md}
(regenerated), report.md. No launch; no GPU used; nothing deleted.

## PI note (15:03)
E-0068-think-a4 (queued behind a3 on GPU 1, never started) was ended as `abandoned` and relaunched unchanged on the
idle GPU 7 as E-0068-think-a4-g7 (same command, same code; pid 285802). Outputs land in the same results/raw/gsm.
- PI 15:20: queued (never started) jobs moved to idle GPUs: think-a3 -> GPU 5 (-g5), think-a6 -> GPU 6 (-g6), lc-mk16k -> GPU 2 (-g2), lc-lk16k -> GPU 5 (-g5). think-a1 moved to GPU 2 then killed after ~2 min (E-0067 chain-g2 started its 46 GB HE+ step there: OOM risk; empty output, resumable) and requeued as think-a1-g2b after chain-g2's pid. Old ids carry `abandoned` end lines.
- PI 16:40: GPU 0 was idle ~1.5 h: nothink-a1..a6 waited on nothink-a0's pid, which stayed a zombie (container PID 1 = sleep never reaps; `kill -0` keeps succeeding). Ended as `abandoned`; relaunched as one sequential job E-0068-nothink-a1to6-g0 (same commands) on GPU 0. think-a1-g2b (waiting on E-0067's chain pid, same hazard) ended and relaunched as E-0068-think-a1-g0 on GPU 0.
Code hash after exec_2: `b3675705188d6aa5877d23d29d4fc75aa8aefe16e07149b519554a33bccb3416`
