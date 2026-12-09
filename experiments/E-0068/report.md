status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0068

**Handed over for the pre-launch check. Nothing from the full run has been launched.** Code hash
(`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0068):
`45ae158c60efb2663f0d44d3b2766d1c7bbef82f7d80c3bb68e3ab73c955e1cc` (fix round 1, after launch_1.md). The smoke runners ran on
`5995f490...b41e5`; since then only orchestration files and code/finalize68.py changed (finalize re-run on the smoke outputs, see Calls).
To launch: `bash experiments/E-0068/code/launch.sh` starts 18 detached jobs on gs15 GPUs 0, 1 and 4. When every
run id has a `done` line: `bash experiments/E-0068/code/finalize.sh`, then
`python scripts/score.py experiments/E-0068 --out experiments/E-0068/verdict.json`.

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
- [ ] full run launched (PI, after the pre-launch check)
- [ ] done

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
Full run not launched yet. finalize68.py writes the following:
- tables.md: per arm × endpoint, accuracy, cap / loop / think-closed rates, token counts, tokens to </think> and failure-type counts. For LC: per task × arm, accuracy, wrong_record / malformed / cap, margin and gold log p medians, and accuracy per depth decile.
- tables.md also has paired gaps of every arm vs a0 and vs a5: discordant counts, paired-bootstrap 95% CI and sign-test p.
- examples.md: a win and a loss vs a0 per arm, quoted with their signals.
- Per-step margin, entropy and p(token) traces go to .npz next to the raw rows.

The smoke values are 2 items each and are not results (smoke.md).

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
- **Deleted:** nothing beyond the failed first sanity log, which is kept, renamed and cited (results/logs/E-0068-sanity.try1.log). No temporary folders or caches were created. PYTHONDONTWRITEBYTECODE is set in env.sh. The background wait loop of this call has ended.
- **Kept on purpose:**
  - /SSD/huggingface/actquant_E-0068/qweights/w4.safetensors and w3.safetensors (2 × 7.13 GB): inputs of the full run.
  - results/smoke/ (836 KB): cited by smoke.md, for the audit.
  - results/logs/: every job's log.
  - results/items.json: the locked item draw.
  - results/qweights/*_meta.json: quantization meta.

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
