status: running

# Report E-0091 (revision 6: engines only; the r5 sections below are history, their runs were discarded)

## Rev 6 headline (exec_3, 2026-12-10)
- **Ported:** `code/run91d.py` = run5d.py on engine93 (E-0093; `G.Engine(model, mode='fp' | 'packed')`: packed KIVI 2 / 4 + Hadamard K and V, batch-invariant, own-length rows; W4 = project AWQ table via `G.build_ev` / `arch_of`, unchanged). Same cells, items, seed-91092 order, caps, scorers (score5 / finalize5 unchanged). Env: `code/env_dense6.sh` (E-0093 env.sh). Rows go to `/SSD/actquant_rloop/E-0091/raw6`. K / V buffers are zeroed by engine93 itself.
- **Smoke passed** (results/smoke/smoke.md): 3 arms x 4 items (2 per cell), 12 rows, 0 non-finite values, scorer chain through finalize5 -> per_unit / outputs / metrics / tables; sanity 1910 / 1910; known-answer gap expected +0.600 actual +0.600. `score.py --results results/smoke`: lock_ok, only problem "no predictions block" (measurement prereg, same as r5). The r5 smoke files are in results/smoke/r5_discarded and results/smoke/r5.
- **What runs where:** one detached lane `E-0091-r6-g4` (GPU 4; jobs.jsonl) = `code/lane6.sh 1`: timing items (8 per cell, rerun on engine93) of fp16, w4kv2, w4kv4 in turn -> `code/plan6.py` fixes n from timing only (`results/plan6.json / plan6.md`; the whole-revision budget 15 GPU-h; knap / grid and hybrid arms are budgeted in it from labelled assumptions: knap / grid = slower of w4kv4 / w4kv2 per cell, hybrid = the discarded r5 hybrid90 timing as a reservation only) -> rest units of the 3 uniform arms (batch up to 32, memory-checked, 88 GiB cap). It never finalizes (the other arms are missing).
- **GPU 2 was lost:** it was empty at the start (smoke ran on it) but another process took it (15.9 GB, not mine) before launch. I did not co-locate. A second lane can join any time with `bash code/launch.sh <gpu>` (shares the queues via claim files; joins the rest phase; no new timing).
- **Timing so far (engine93, B = 8, GPU 4 alone):** fp16 cell A 8 items 170 s (r5 engine85: 218 s); cell B at ~190 tok/s (see plan6.md when written).

## Prepared, NOT launched
- **knap5.155 / grid5.155:** `code/launch_knap.sh` (+ `lane6k.sh`) refuses until `code/guard_s6.py` prints PASS. The guard needs E-0093 `results/s6/PASS` (a file nobody has written yet) AND the numeric reading of s6 (unit93x_cuda pass; mixA / mixB B 1 vs 8 / 24 / 128 bitwise; no NaN). The numeric part passes today; the marker file does not exist, so the guard blocks.
- **Finding the PI must decide (not in the prereg's revision 6):** the two picks (E-0062 knap7, E-0023 grid344) are not plain per-layer bits. Knap7 K: 3 bit in 28 layers, 2 bit in 8; groups 32 / 64 / 128; ThinK pruning of K in 34 layers (16-64 channels) and of V in 13 layers; W 2 / 3 / 4 bit per linear. Grid344 is similar (K pruning 25 layers, V pruning 11, group 32 / 64). engine93x `packed` asserts no ThinK pruning and group 128, so they cannot run packed. `run91d.py` therefore uses engine93x mode `fake` (batch-invariant, engine85's fake-quant rule) for these two arms; this was NOT run or smoked. Prereg rev 6 only names the fallback "K / V in {2, 4, 8}" for a failing 3-bit; it does not cover pruning / groups. Smallest fix options: (a) accept `fake` mode for the picks (then they are not "packed" but the same quantization rule), (b) re-search with K / V in {2, 4, 8}, group 128, no pruning.
- **Hybrid arms:** `code/run91h.py` (engine93hp: hyb93hp.EnginePK, W4 packed, KV 2 / 4, PACE48 fake per row; fp via hyb93b) is written but never run or smoked; it exits at once unless E-0093 `results/s8/PASS` exists. `code/launch_hybrid.sh` is a stub. E-0093 step 8 GPU acceptance has not reported; KV16 is not in EnginePK (fp arm uses hyb93b), PACE state is not packed.
- r5 timing outputs stay on disk, labelled r5 and discarded: `/SSD/actquant_rloop/E-0091/raw5*` (not read by rev 6 except the hybrid reservation above).

## How to continue (next call)
1. When the lane ends (`E-0091-r6-g4` end line in jobs.jsonl; log results/logs/E-0091-r6-g4.log): the 3 uniform arms have rows in raw6/dense/{fp16,w4kv4,w4kv2}.jsonl for orders < 8 + n per cell (n in results/plan6.json). Re-running the lane's units is safe (resumable).
2. After E-0093 writes s6 PASS and the PI settles the pruning / group question: `bash code/launch_knap.sh <gpus>`; after E-0093 step 8: smoke `run91h.py`, then hybrid timing / rest.
3. `bash code/finalize.sh` (needs all 8 arms) then `python scripts/score.py experiments/E-0091 --out experiments/E-0091/verdict.json`.

## Calls (rev 6)
- 2026-12-10 exec_3: ported the dense runner to engine93, smoke, launched lane g4; prepared knap / grid / hybrid. Files changed (all inside experiments/E-0091): code/{run91d.py, run91h.py, env_dense6.sh, env_hybrid6.sh, guard_s6.py, plan6.py, lane6.sh, lane6k.sh, launch.sh (replaced), launch_knap.sh, launch_hybrid.sh, smoke6.sh, finalize.sh (r6)}; results/smoke/{smoke.md, per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, score_smoke.out, sanity5.json, known5.json, r5_discarded/}; results/logs/E-0091-r6-*.log; jobs.jsonl; report.md. Outside: /SSD/actquant_rloop/E-0091/{raw6_smoke, raw6}. Nothing outside E-0091 changed.

## Cleanup (rev 6)
- Deleted: code/__pycache__; scratchpad known-answer temp folders. Left on purpose: raw6_smoke (cited), raw6 (the lane writes there), r5 raw folders (discarded, labelled).

---
## History: revision 5 report (discarded runs)
# Report E-0091 (revision 5: cell A = html_to_tsv 2k at 16-24K input, cell B = countdown 8k with ~8K output)

## Headline for the PI (exec_2)
- **Status: running.** The jobs launched at 11:10 UTC are `E-0091-r5-g6` (pid 534661; it started on GPU 6) and `E-0091-r5-g5` (pid 534686).
  - E-0093 started 3 jobs on GPU 5 at 10:38, the same second as my smoke. `E-0091-r5-g5` waits up to 3 h for E-0093's last GPU-5
    job (`E-0093-acc-w4kv2-e93`, timeout 11:38) to write its end line and for GPU 5 to drop below 1 GB, and only then starts.
  Update: that job ended at 11:13, and lane g5 started on the empty GPU 5 at 11:13:10 (first unit: hybrid fp timing).
  - Check at 11:14: the first timing cell (dense fp16, cell A) gave 8 rows, 0 NaN, 2 capped, in 218 s at B = 8.
  - The two lanes share a queue. Both run the timing items (8 per cell x arm) first. A barrier follows, then plan5.py fixes n from
    timing only (results/plan.json / plan.md), then the rest units run, then finalize.sh.
- **engine85 NaN bug hit this design; it is fixed.**
  - In the first dense smoke, 6 of the 8 quantized-arm countdown rows had all-NaN log-probs. Those rows come from the second K / V
    allocation in the process (cell A -> free -> cell B).
  - This is E-0093's finding: engine85's `torch.empty` buffers, with SDPA reading the masked tail.
  - run5d.py now zeroes K / V after every alloc; engine85 itself is unchanged. The re-smoke has 0 NaN rows. finalize labels any NaN
    row `nan_logits`, so such a row is never counted as model output.
- **Expect a cut n.** Early rate on GPU 6: dense fp16 cell A at batch 8 decodes about 89 tok/s. Cell B (9,216-token cap) will cost
  roughly 1-1.5 min per item per arm at batch 8. All 192 remaining countdown items x 8 arms would far exceed 15 GPU-h, so the
  registered rule will cut n (the same fraction f for every cell). The projection uses batch-8 timing, which makes it conservative,
  so the run will likely use less than the budget.

## Items (code/prep5.py -> /SSD/actquant_rloop/E-0091/items/r5_{dense,hybrid}.json; index + sha256 in results/items/r5_info.json)
| model | cell | n | prompt tokens | gold output tokens min / median / max | decode cap (all arms) | websites |
|---|---|---|---|---|---|---|
| Qwen3-8B | A html_to_tsv_2k | 52 | 16,120 - 23,822 | 470 / 1,601 / 3,984 | 3,072 | 15 |
| Qwen3.5-4B | A html_to_tsv_2k | 42 | 16,214 - 23,541 | 434 / 1,585 / 3,958 | 3,072 | 13 |
| Qwen3-8B | B countdown_8k | 200 | 6,548 - 6,551 | 4,652 / 7,706 / 9,680 | 9,216 | - |
| Qwen3.5-4B | B countdown_8k | 200 | 6,751 - 6,754 | 4,797 / 7,932 / 9,964 | 9,216 | - |

- Cell A bin: [16000, 24000) chat-template tokens per model. These are the edges that give the prereg's counts (52 dense; 42 hybrid,
  results/prep/longproc_bins.json "16000-24000").
- Cell A cap: min(3072 = HELMET native 2k cap, ceil(1.5 x 3,984)) = 3,072. Gold outputs above 2,048 tokens can still finish; the
  longest gold (3,984) is above the cap.
- Cell B cap: 9,216 (prereg). Some gold traces (max 9,680 / 9,964) are longer than the cap. A model that follows the reference
  search procedure on those items cannot finish. finalize counts them per arm (`gold>cap`).
- Order: per model x cell, ids sorted, then `random.Random(91092).shuffle`. Positions 0-7 are the timing (pilot) items; 8.. are the
  rest. The timing ids are listed in r5_info.json.
- Smoke items are never in a cell: 2 html_2k items with prompts in [14000, 16000) and 2 countdown_0.5k items.

## Rule that fixes n (written before any timing exists; code/plan5.py, reads only timing.jsonl and jobs.jsonl)
- `t[model, cell, arm]` = measured seconds per timing item (cell wall time / 8). `load` = measured model-ready seconds.
- `N` = cell items - 8.
- `P_full` = sum of N x t + loads. This is conservative, because the rest runs at a larger batch than 8.
- `used` = GPU-seconds of every rev 5 job of E-0091 so far (smoke, plus the lanes up to now).
- `B` = 0.9 x (15 GPU-h - used). The factor 0.9 covers the idle tail of 2 lanes.
- If `P_full` <= B, then n = N. Otherwise f = (B - loads) / (P_full - loads), and n = floor(f x N) per model x cell. The same n is used
  for every arm of a cell, and the same f for all cells.
- Per-unit timeout = 1.5 x the projected unit seconds + 900 s.
- Gaps and orderings use the rest items only. The timing items are reported separately as pilot. If n = 0, no ordering is
  reported.

## How it runs
- `bash code/launch.sh 5 6` starts one detached job per GPU (`E-0091-r5-g5`, `E-0091-r5-g6`). Each job runs code/lane5.sh:
  1. Timing units (8 arm units: dense fp16 / w4kv4 / w4kv2 / knap5.155 / grid5.155; hybrid fp / kv4 / kv2) come from a shared
     flock'd queue. Each unit runs cell A then cell B, 8 items each.
  2. A barrier waits until both lanes have finished timing.
  3. plan5.py writes results/plan.json and plan.md (the first lane writes them; the second leaves them unchanged).
  4. The rest units run from the shared queue, largest first, each with its timeout.
  5. finalize.sh runs.
- Raw rows: /SSD/actquant_rloop/E-0091/raw5/{dense,hybrid}/<arm>.jsonl. The runs are resumable: finished ids are skipped.
- Dense: engine85 unchanged, continuous batching, B <= 24, memory cap 88 GiB.
- Hybrid: E-0090 arm code, HF generate, batch 4 (A) / 16 (B). A batch that runs out of memory is split and retried.

## Milestones
- [x] code written: code/prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py, plan5.py, lane5.sh,
      launch.sh (rev 5), smoke5.sh, finalize.sh (rev 5)
- [x] sanity (CPU): the official scorers on known answers over every cell item of both models pass 1910 / 1910
      (results/smoke/sanity5.json).
  - html: the reference gives F1 1. The first half of the rows gives recall = h/n plus duplicates; the halves are 1 / 0 plus
    duplicates. Empty output gives 0.
  - countdown: the reference gives accuracy 1 and partial 1. The reference cut at 50% gives accuracy 0 and partial in (0, 1). A wrong
    solution gives 0. An unsafe solution text gives 0 without calling eval.
- [x] known-answer contrast through finalize5 (results/smoke/known5.json):
  - cell B gap +0.600 (expected +0.600), finish gap +0.300 (expected +0.300), n 10 (expected 10)
  - cell A gap 0.000 (expected 0.000)
  - pilot rows (arm wrong) stay out of the gap
- [x] GPU smoke (2 items per cell x arm, cap 768; details results/smoke/smoke.md)
  - Runs: hybrid `E-0091-r5-smoke-h-g5`; dense `E-0091-r5-smoke-g5` (discarded: NaN, see headline); dense re-smoke `E-0091-r5-smoke2-g6`
    after the fix.
  - 32 rows through finalize5. `score.py --results results/smoke`: lock_ok true. Its only problem is "no predictions block": this
    prereg is a measurement.
- [x] launched 11:10 UTC: `E-0091-r5-g6` (GPU 6), `E-0091-r5-g5` (GPU 5, waits for E-0093's job to end and the GPU to empty)
- [ ] timing -> plan.json (n) -> rest -> finalize.done
- Code hash (final; smoke and launch ran on it, except where noted in smoke.md):
  `57d220f2d3497b880580ee030baf17d0a1b08165b4807dc39a04ffc574a1271e`

## How to continue (next call)
- **Progress.**
  - `tail results/logs/E-0091-r5-g{5,6}.log`. Lines starting `[lane gN]` mark unit start / end.
  - `/SSD/actquant_rloop/E-0091/raw5/q_{timing,rest}.claimed` list the claimed units.
  - `results/plan.md` holds the n arithmetic once timing is done.
  - Each lane appends its end line to jobs.jsonl.
- **Hard bounds.**
  - Each timing unit has a 3,600 s timeout.
  - The barrier waits at most 4 h.
  - Each rest unit has its own timeout from plan.json (1.5 x projected + 900 s).
- **When both lanes have ended**, finalize.sh has already run (the last lane calls it). If `results/finalize.done` exists, the
  following are complete:
  - results/per_unit.jsonl, outputs.jsonl, metrics.json, tables.md
  - verdict.json (score.py)
  - If finalize.done is missing, results/finalize.out says which arm units are incomplete (for example a timed-out unit). Re-running
    `bash code/finalize.sh` is safe.
- **Still to add at close:**
  - the E-0089 (MATH, dense) and E-0090 (hybrid) arm orderings next to this run's orderings per cell (tables.md "Ordering" lines)
  - the "Breakdown and outputs" section (types, examples with signals) from tables.md / outputs.jsonl
- **To stop.** Kill the lane's bash pid (jobs.jsonl `submitted`) and its python child by exact pid.

## Deviations from the prereg
- **Dense runner zeroes engine85's K / V buffers after each allocation.** This is not a change of the arm's arithmetic. Without it,
  the second allocation in a process returns NaN logits; see the headline.
- **The timing items (pilot) run at batch 8.** The rest runs at dense B <= 24 and hybrid batch 16 (cell B) / 4 (cell A). The plan's
  projection uses the batch-8 seconds per item, so it is conservative.
- **The `used` GPU-h in plan5 counts the GPU-5 lane from its launch time**, including its wait for E-0093. This makes it conservative.
- **Countdown "trace" is defined by content** (`Initial number set` or `|- Try` lines). The '# Search Procedure' header is often
  omitted. The official partial_accuracy still needs the header (official code).
- Countdown scorer guard: the official validator calls `eval()` on the model's equation text. A <Solution> block with any
  character other than digits, `+ - * / = . ( )` and whitespace, or with `**`, is scored 0 without calling eval. On such text the
  official code would either crash (NameError) or compute a power. These items are counted as `unsafe_solution_text`.
- Cell A bin edges are 16000 / 24000 (not 16384), to match the prereg's item counts.

## Calls
- 2026-12-10 exec_1: fetched LongProc and BABILong; inventory; runners and scorers of the set-aside design; partial co-located
  smoke. Files: experiments/E-0091/{code/*, results/prep/*, results/items/info.json, results/smoke/*, results/logs/E-0091-smoke-*.log,
  jobs.jsonl, report.md}; outside: /SSD/huggingface/datasets/E-0091/, /SSD/actquant_rloop/E-0091/{items, raw_smoke}.
- 2026-12-10 exec_p1: tokenizer-only probe p1. Files: code/p1.py, code/p1_report.py, results/probes/*.
- 2026-12-10 exec_2: revision 5 build (cells A / B, seeded order, cap rules, plan rule); CPU sanity and known-answer contrast; GPU
  smoke (NaN found, fixed, re-smoked); launched the 2 lanes.
  - Files changed inside the experiment: code/{prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py,
    plan5.py, lane5.sh, launch.sh (replaced), smoke5.sh, finalize.sh (replaced)}; results/items/r5_info.json;
    results/smoke/{smoke.md, sanity5.json, known5.json, per_unit.jsonl, outputs.jsonl, metrics.json, score_smoke.out, r5/*};
    results/logs/E-0091-r5-*.log; jobs.jsonl; report.md.
  - Outside it: /SSD/actquant_rloop/E-0091/{items/r5_*.json, raw5_smoke, raw5_smoke2, raw5_smoke_comb (symlinks), raw5 (full run)}.
  - Nothing outside the experiment's own folders was changed.

## Breakdown and outputs
(after the run)

## Problems / what a fix round needs
- **GPU 5 is shared with E-0093.** My first smoke ran alongside its 3 jobs and was about 4x slower. The GPU-5 lane waits until the
  GPU is empty. If E-0093 keeps GPU 5 for more than 3 h, the lane gives up (exit 3), and GPU 6 does all units after the barrier's
  4 h wait. The plan still holds.
- **A launch slip, recorded in jobs.jsonl.** The first smoke call was given GPU 5 for both models, so 2 jobs got the same run id
  `E-0091-r5-smoke-g5`. I stopped the hybrid one within 10 s by exact pids (527617, 527622, 527623; a note line is in jobs.jsonl)
  and relaunched it as `E-0091-r5-smoke-h-g5`. smoke5.sh now uses distinct ids.

## Cleanup
- **Deleted:**
  - scratchpad test folders (plan / queue dry runs)
  - code/__pycache__ (byte-compile output, a few KB)
- **Left on purpose:**
  - /SSD/actquant_rloop/E-0091/items/r5_*.json (inputs of the running jobs)
  - raw5 (the running jobs write there)
  - raw5_smoke (hybrid smoke rows are cited; the discarded NaN dense rows are kept as evidence for smoke.md, < 1 MB)
  - raw5_smoke2 (cited)
  - raw5_smoke_comb (symlinks)
- **Left, PI to decide:**
  - /SSD/actquant_rloop/E-0091/items/{dense,hybrid,smoke_*}.json (the set-aside design's items, about 79 MB, made by exec_1;
    nothing in revision 5 reads them)
  - /SSD/actquant_rloop/E-0091/raw_smoke (exec_1's, 192 KB, cited by its calls)
- The stopped smoke processes are defunct entries: PID 1 does not reap them, and they hold no GPU memory.

## Calls (p3 addendum)
- 2026-12-10, exec p3 (CPU only, 0 GPU-h): task-set length probe. Wrote results/probes/p3_tasks.md and p3_stats3.json, code/p3_dl.py, p3_stats.py, p3_stats2.py, p3_stats3.py. No file outside experiments/E-0091 changed. report.md otherwise untouched (status unchanged).
- p3 cleanup: deleted /SSD/actquant_rloop/E-0091/p3dl (about 0.96 GB of downloads). Left: nothing from p3.

## Call 2026-12-10 (exec_4, fix round 7)
- Cause of the rev 6 rest failure: run91d.py read results/plan.json, plan6.py wrote results/plan6.json. Fixed (run91d.py line 23).
- Engines: the 8 timing items per cell stay a separate pilot on engine93 (raw6/dense/timing.jsonl and the rows with engine "e93" and order < 8). The rest of w4kv4 and w4kv2 runs on engine93s (rows labelled engine "e93s"). **fp16 rest stays on engine93 'fp'**: engine93s is packed-only (asserts mode == 'packed'), so it cannot run the BF16 KV arm. n per cell is unchanged from results/plan6.json (A 16, B 72 per arm; plan6.json was projected at the slower engine, 12.52 GPU-h; engine93s should need less).
- Smoke on engine93s: results/smoke/smoke.md (fix round 7 section), job E-0091-r7-smoke-g5, rc 0. Code hash f2639586433ca9a2.
- Launched (after the smoke): E-0091-r7-g4 (GPU 4) and E-0091-r7-g5 (GPU 5), code/lane7.sh, B up to 72, mem 88 GiB; raw rows -> /SSD/actquant_rloop/E-0091/raw6/dense/{arm}.jsonl. Units claimed from queue rest7 (w4kv4, w4kv2, then fp16). status: running. GPU 4 was taken by an E-0095 smoke for a few minutes during this call, so I started the lanes only when it showed 0 MiB.
- Knap / grid arms: not launched (Q-030, wait for E-0094's packed T1 picks). Hybrid arms: not launched (wait for E-0093 step 8 PASS). No finalize yet.
- Files changed: code/run91d.py; new code/smoke7.sh, code/lane7.sh; results/smoke/smoke.md, report.md, jobs.jsonl (via job.sh).
- Cleanup: nothing deleted. Left: raw7_smoke (cited by smoke.md, < 1 MB), raw6 (in use).

## Call 2026-12-10 (exec_5, fix round 8: CUDA OOM in dense cell B)
- **Cause.** engine93s allocates whole 32-row slices (`alloc` pads B up to a multiple of MF). run91d.py sized B = 72 from a per-token KV formula, so the engine really held 96 rows. Measured buffers (probe8.py, bytes per row of engine93s.alloc): w4kv2 351 MiB/row at Tmax 15.5k (96 rows = 33.7 GiB), w4kv4 630 MiB (19.7 GiB per 32). The run still reached 87.9 GiB allocated at step 8500, so the transient workspace was at least 38.9 GiB. I did not find its source; I could not profile it, because GPU 5 was occupied by E-0095 for most of the call. **Lane g4's w4kv4 unit died the same way** (rc 1, cell B 20 of 72 rows done); the brief only named g5.
- **Fix (code/run91d.py).** `fit_B`: allocates one unit, reads the real bytes per row, and counts padded rows. Packed arms: weights + 2.5 x buffers + 4 GiB must fit under cap - 6 GiB (the 2.5 comes from the OOM above and the rest-cell-A peaks, which were +0.5 x buffers). fp arm: the old rule (1.3 x buffers + 10 GiB). If an OOM still happens: free, halve B (in slices), skip the finished item ids and continue the cell (batch invariance: same tokens). Log lines `[e91] fit_B ...` and `cell X B=..`.
- **Chosen B.** w4kv2 cell B: B = 64 (padded 64, buffers 37.2 GiB incl. weights). Smoke (E-0091-r8-smoke-g5, w4kv4 + w4kv2, rc 0, raw8_smoke): B = 32 on both cells, no error. The smoke is a fit_B / OOM-path check only; the OOM-retry branch has not been exercised.
- **Resumed.** E-0091-r8-g5 (GPU 5, code/lane8.sh): w4kv2 cell B (14 of 72 rows were done, 58 remain), then w4kv4 cell B (20 done, 52 remain), reading and appending to raw6/dense/{arm}.jsonl; finished ids are skipped. Launched 14:51 UTC. Status: running. Estimated 1-2 GPU-h (cap 6).
- **Lane g4**: its last unit (fp16, B 13 in A, then ~21 in B by the old formula in the already-running process) is untouched; no unit is left in queue rest7. The old formula for fp16 cell B (exact BF16 rows) leaves 10 GiB + 30 % margin; it has no OOM-retry. If it dies, rerun `lane8.sh` with fp16 (the fixed code applies).
- **GPU 5 co-location.** E-0095 jobs (run95d.py) used GPU 5 three times during this call (27 GB, 15 GB). My probe8 and smoke8 ran while it was occupied (my smoke timings are not clean); I launched the real lane only when it showed 0 MiB. If E-0095 takes GPU 5 again during the lane, both can run out of memory.
- Files changed: code/run91d.py; new code/probe8.py, smoke8.sh, lane8.sh; report.md, jobs.jsonl (via job.sh). Nothing outside E-0091.
- Cleanup: deleted code/__pycache__. Left: raw8_smoke (cited), raw6 (in use). No finalize yet.
