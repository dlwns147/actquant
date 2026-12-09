status: ready        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0070

**Ready for the pre-launch check. Nothing from the full run has been launched.**
- Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0070):
  `f0e4aede186acb77877d663ea71b6ffefde0b65d48472540c23483b128d89e51`. The smoke check ran on this hash.
  run70.py is unchanged since the smoke GPU jobs.
- To launch: `bash experiments/E-0070/code/launch.sh`. It starts 4 detached jobs on GPU 3:
  E-0070-full-4b-main, E-0070-full-4b-w, E-0070-full-2b-main, E-0070-full-2b-w.
- When all four have a `done` line, run `bash experiments/E-0070/code/finalize.sh`, then
  `python scripts/score.py experiments/E-0070 --out experiments/E-0070/verdict.json`.

## Milestones
- [x] **Code written**: code/{env.sh, job.sh, run70.py, clock.py, panel.py, aggregate.py, test_labels.py, known_answer.py,
  sanity.py, repro69.py, smoke_check.sh, launch.sh, finalize.sh}, plus awqgptq61.py (verbatim copy of E-0068's).
  - run70.py extends E-0069's run69.py: lockstep streams, release, KV-rows-only swap and reciprocal, ErrTrack clock.
  - Added: 4B / 2B, the horizon parameter D, the wpert family (in-place swap of the layer-0 W3 linears during
    [0, T_r)), and a main / w process split.
- [x] **Clock** (results/clock.json; E-0070-clock-{2b,4b}). FP stream, 2048 decode steps, 32 E-0069 development
  documents (its first 16 pg19 and first 16 freelaw units).
  - h = median over layer-0 heads of the per-head median (over documents) of the first step at which the propagated
    4-bit state error halves. This is the E-0069 effective-half-life method; no head is censored.

  | model | h (tokens) | D = max(5376, 40h+256) | W20_40 (post-release steps) | W2_5 | W5_10 | W10_20 |
  |---|---|---|---|---|---|---|
  | 4B (decides) | 59.5 | 5376 | [1190, 2380) | [119, 298) | [298, 595) | [595, 1190) |
  | 2B | 124.0 | 5376 | [2480, 4960) | [248, 620) | [620, 1240) | [1240, 2480) |

  2B's h on these 32 docs is 124; E-0069 measured 132 on all 64. The decode horizon is 1024 + 5376 = 6400 steps after
  the 4096-token prefill.
- [x] **Panel frozen** (results/panel.json, token ids in results/panel_ids.pt), built before any verdict stream ran.
  - Eligible = ≥ 10,497 tokens (4096 + 1024 + 5376 + 1).
  - PG-19 test + validation: frame 150 books, 145 eligible, 0 overlap with E-0069, **all 145 in the panel**.
  - FreeLaw (pile-val): frame 5,094 opinions, 33 E-0069 documents excluded, 1,179 long enough to tokenize, 359 eligible.
    **200 drawn** (default_rng(70070)).
  - **Panel: 345 documents.** The 159 eligible FreeLaw documents not drawn are listed in panel.json.
- [x] **W3 layer-0 calibration**: E-0068's AWQ+GPTQ pipeline with `--bits 3 --layers 1`, on 2B and on 4B.
  - Jobs E-0070-w3cal-2b and E-0070-w3cal-4b-r2. The first 4B try hit an OOM while it shared GPU 3 with the clock jobs.
  - 4B layer 0 is bit-identical to layer 0 of E-0068's full W3 run.
  - Relative output error of in_proj_qkv / in_proj_z / out_proj: 4B 0.0052 / 0.0084 / 0.0026; 2B 0.0055 / 0.0101 / 0.0180.
- [x] **Sanity** (results/smoke/smoke.md has the table):
  - The no-op splices are identical, and fp vs fp gives 0.
  - **E-0069 reproduction:** run70 on E-0069's 64 documents gives per-step NLL arrays bit-identical to E-0069's raw.
    The [256, 1024) numbers are equal: pert 0.023553, kvswap 0.007912, recip 0.013060 (diff 0.0).
  - Label unit tests pass 18/18 (WIN, KILL, KILL with negative T, 4 HOLD forms, every carrier label, boundaries).
  - Known-answer contrast passes 3/3: WIN, KILL, and HOLD with negative T on one source.
- [x] **Smoke through the production scorer**: 2 dev documents per model at the full production horizon, all 10
  streams. score.py gives win and kill rows each with a value (0.0, 0.0), `problems: []` and lock_ok true
  (results/smoke/score_out.json).
- [ ] full run launched (by the PI after the pre-launch check)
- [ ] done

## What launch.sh runs (exactly the registered arms and units)
- 345 panel documents × 2 models (4B decides, 2B secondary).
- Streams:
  - fp;
  - pert (layer-0 4-bit RTN state for steps < 1024, then release);
  - kvswap and recip (attention KV rows of steps [0, 1024) swapped at T_r);
  - wpert (layer-0 GDN in_proj_qkv / in_proj_z / out_proj at AWQ+GPTQ W3 g128 for steps < 1024, BF16 after);
  - wkvswap and wrecip.
- Teacher-forced decode of 6400 steps after a 4096-token FP prefill.
- No-op splices run on the first batch of each 'main' job.
- Per model there are two processes. 'main' runs fp, pert, kvswap and recip. 'w' runs fp, wpert, wkvswap and wrecip.
  The fp stream is recomputed in 'w', and aggregate / finalize require it to be bit-identical (it was in the smoke).
- Batch: 4B 16, 2B 24 (env B4 / B2). Per-step arrays go to /SSD/huggingface/actquant_E-0070/full/<model>-<main|w>.
  If a job is interrupted, relaunching the same command resumes from the batch files already written.
- **Cost estimate.** Not measured at these batch sizes: the smoke ran batch 2 with four processes sharing GPU 3.
  - Each document needs 47.1K document-steps per model.
  - At E-0069's measured 0.73 ms per document-step for 2B (batch 32) and the prereg's ×2 for 4B, that is about
    6.8 GPU-h for 4B and 3.4 GPU-h for 2B.
  - **≈ 10 GPU-h, about 10 h of wall time on GPU 3** (the four jobs share it). The cap is 24 GPU-h.
  - Memory projected from the smoke peaks (4B 10.1 GB at batch 2, of which ~8.5 GB is weights): about 20 GB per 4B
    process and 12 GB per 2B process, so ~65 GB on GPU 3.
- finalize.sh checks that all 4 run ids are done, n = 345 per model, the no-op splices are identical, fp is identical
  across processes, the step-0 pert excess is 0, and all six streams are present. It then writes per_unit.jsonl,
  metrics.json and outputs.jsonl, plus finalize.done.

## What aggregate.py computes (registered rule, code/aggregate.py)
- **Per document:** E_x = mean excess NLL over the window, for each stream x. The windows are relative to T_r, in units
  of the model's h.
- **Per model, family (pert / wpert), window and source:**
  - T = mean E_pert.
  - R = T − mean E_kvswap.
  - F_rm = 1 − mean E_kvswap / T.
  - F_car = mean E_recip / T.
  - Intervals: paired bootstrap over documents within source, 10,000 resamples, default_rng(70001), percentile.
- **Labels:**
  - PRICE / NO-PRICE / UNRESOLVED with tau = 0.002.
  - Carrier label DOMINANT-KV / RECURRENT / REDUNDANT / MIXED, only when T lo95 > 0. Otherwise R and mean E_recip are
    reported in nats/token with intervals.
  - NO-TAIL flag.
- **Claim (4B, W20_40, pert):** WIN, KILL or HOLD, including the "priceable but not dominant" note. The W5_10 claim
  table is kept as the revival record.
- **Per-unit rows:**
  - `E_<window>` for every stream, with by {model, source}.
  - verdict_win_flag / verdict_kill_flag (group all, one line per 4B panel document, value = the claim's flag) for
    score.py.
- **Also written:**
  - failure types in W20_40: tokens with excess > 1 / < −1 / > 0.1, argmax flips, flips where the fp margin is < 1,
    mean margins;
  - quoted examples: the worst token in the documents with the largest and smallest E, with NLL, margins and argmax
    of both streams;
  - outputs.jsonl, one line per document and stream.
- Pooled rows over both sources are written as "all (pooled, reported only)". They are never used by a label.

## Breakdown and outputs
No full-run results yet. The smoke readings (n = 2 dev documents, not results) are in results/smoke/smoke.md.
Two quoted smoke examples (4B, W20_40):
- **pert, largest-E document** devpg-111137 (E +0.0096), step 2539. Context "…The clothing\n  for the <DW64" →
  target ">s". NLL fp 1.65 vs pert 2.63; margin 1.38 vs 2.50; both argmax ">".
- **recip, largest-E document**, same document (E +0.0063), step 2540, target " was". NLL fp 1.19 vs 2.24; margin
  0.88 vs 1.50; argmax " was" vs "old".
- **Smoke failure types (4B, W20_40, 2,380 tokens):**

  | stream | argmax flips | tokens with excess > 1 nat |
  |---|---|---|
  | pert | 113 | 6 |
  | kvswap | 67 | 0 |
  | recip | 91 | 6 |
  | wpert | 41 | 0 |

  Nearly every flip is at an fp margin below 1.

## Deviations from the prereg
None of these changes what the win / kill rows compare.
1. **PG-19 text.** Taken from the parquet mirror emozilla/pg19 (test 100 + validation 50 books). Its Gutenberg ids
   were checked equal to deepmind/pg19 data/{test,validation}_files.txt. deepmind/pg19 itself is a script dataset that
   reads from GCS.
   - Downloaded to /SSD/huggingface/datasets/emozilla_pg19 (35 MB) and deepmind_pg19_lists (48 KB).
2. **Window and eligibility.** One window per document = its first 10,497 tokens. The prereg does not fix the
   position. Eligibility adds +1 token for the last teacher-forced target and uses the larger D of the two models; both
   are 5376.
3. **Exclusion.** E-0069's 2 smoke dev documents are excluded as well as its 64 units (33 FreeLaw excluded, not 32).
   PG-19 test / validation books were also checked against E-0069's pile-val Gutenberg texts (0 overlap).
4. **Smoke dev documents** are 2 pile-val "Gutenberg (PG-19)" documents outside the frame. E-0069's own dev
   documents are only 6,145 tokens and cannot hold the horizon.
5. **4B model path.** 4B is not under /SSD/huggingface/Qwen (brief), so it is read from the legacy copy
   /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (site notes). 2B is read from /SSD/huggingface/Qwen/Qwen3.5-2B.
6. **Lockstep.** Realised as sequential streams of one batch with deep-copied snapshots at T_r, as in E-0069.
   Each model is split into two processes, and the fp stream recomputed in the second process is checked bit-identical.
7. **wpert.**
   - The "layer-0 GDN linears" are in_proj_qkv, in_proj_z and out_proj. in_proj_a / in_proj_b stay BF16 by the
     E-0068 / E-0061 recipe.
   - At T_r only the weights return to BF16. Layer 0's recurrent / conv state is **not** restored: the prereg says
     "BF16 after" and names no state release for wpert.
   - Calibrated with `--layers 1`, which is identical to layer 0 of a full sequential run (checked for 4B).
8. **Clock.** Measured over 2048 decode steps, the length of E-0069's documents. "Median" means the median over heads
   of the per-head median over documents (E-0069's 'emed').
9. **Bootstrap generator.** A fresh default_rng(70001) for every model × family × window × source, so no value
   depends on the order of computation.
10. **No-op splices** are compared over the first 256 steps after T_r, on the first batch of each 'main' job.
    Identical snapshots give identical continuations from then on.
11. **Raw per-step arrays** of the full run are written outside the project (/SSD/huggingface/actquant_E-0070/full).
    results/raw_pointer.txt points to them.

## Problems / what a fix round needs
- The full-run cost and memory at batch 16 / 24 are projections, not measurements (see above).
  - If a job OOMs: relaunch the same run id command with a smaller B4 / B2 only on a fresh output folder. Resume needs
    the same batch size.
- E-0070-w3cal-4b failed with an OOM while it shared GPU 3 with the clock runs. It was rerun as E-0070-w3cal-4b-r2
  (rc 0).
- run70.py gained `--arms` while E-0070-repro69-2b was running. That job had already loaded the module, so it ran its
  start revision ffa0da6b. Its result is bit-identical to E-0069.

## Calls
- 2026-12-09 · exec_1:
  - Created report.md.
  - Wrote all code in code/.
  - Ran the clock (E-0070-clock-2b / -4b), the layer-0 W3 calibration (E-0070-w3cal-2b, -4b failed OOM, -4b-r2), the
    E-0069 reproduction (E-0070-repro69-2b) and the smoke (E-0070-smoke-{4b,2b}-{main,w}). All final runs rc 0.
  - Froze the panel, ran the label tests and the known-answer contrast, and ran score.py on the smoke.
  - Status ready. GPU use on GPU 3: about 0.6 GPU-h (16:26–16:57 wall).
  - Files: experiments/E-0070/{report.md, jobs.jsonl, code/*, results/{clock.json, clock_raw/, panel.json,
    panel_ids.pt, dev_ids.pt, qweights/, sanity/, smoke/, logs/}}.
  - No project file outside experiments/E-0070 was changed.
  - Outside the project: /SSD/huggingface/datasets/emozilla_pg19 and deepmind_pg19_lists (downloads), and
    /SSD/huggingface/actquant_E-0070/qweights/{2b,4b}/w3_L1.safetensors (328 MB). results/qweights/*/w3_L1.safetensors
    are symlinks to them.

## Cleanup
- **Deleted:**
  - results/smoke/ka_raw_* (3 × 6.5 MB), ka_out_* (3 × 0.3 MB) and ka_clock.json: synthetic known-answer data. The
    outcome stays in known_answer.json.
  - The scratch debug aggregate and the doc-id lists in the session scratchpad (~60 KB).
- **Moved:** results/qweights/*/w3_L1.safetensors (328 MB) went to /SSD/huggingface/actquant_E-0070/qweights. Symlinks
  stay at the old paths.
- **Kept on purpose:**
  - results/clock_raw (8.6 MB): the clock evidence.
  - results/sanity/repro69_raw (2.4 MB): the reproduction evidence.
  - results/smoke/raw_* (1.2 MB): the smoke streams.
  - panel_ids.pt (28 MB) and dev_ids.pt: the exact token ids that launch.sh uses.
  - The PG-19 downloads: the panel's source text.
  - Logs and jobs.jsonl.
- **Processes:** none running. GPU 3 is back at 0 MiB.
