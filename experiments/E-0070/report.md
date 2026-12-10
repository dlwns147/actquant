status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0070

**Ready for the pre-launch check (after fix round exec_3 for launch_2's 2 issues). Nothing from the full run has
been launched.**
- Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0070):
  `6afec839decbee009b324e0826e3c9c6587f73eb7418e0d5ef9639e795e5f300`.
  - The exec_3 re-smoke GPU runs are E-0070-smoke3-{4b,2b}-{main,w} (all rc 0). They ran on the current run70.py.
  - The smoke check, known-answer and unit tests ran on this hash.
- **launch_2 fixes (exec_3):**
  1. **Eligibility is 10,496 tokens.** The final decode step has no target, and its NLL is NaN. The panel was
     regenerated: same 345 documents, same draw, and ids equal to the old ids[:, :10496]. No document has exactly
     10,496 tokens.
  2. **No-op gate before any verdict row.** Every tested document must have finite, identical NLL and argmax over
     the full 256-step window, and the reference must be finite too. Otherwise aggregate.py exits 2 and writes no
     per_unit.jsonl / metrics.json, and finalize.sh fails. Four known-answer gate cases (NaN, mismatch, NaN in both
     streams, short window) each exit 2 with nothing written.
- To launch: `bash experiments/E-0070/code/launch.sh`. It refuses to start if GPU 3 has ≥ 1 GiB in use. Otherwise it
  starts two detached chains on GPU 3, each running its jobs **one after the other**:
  - chain-4b: E-0070-full-4b-main, then E-0070-full-4b-w (batch 32);
  - chain-2b: E-0070-full-2b-main, then E-0070-full-2b-w (batch 48).
  At most one 4B and one 2B process run at once.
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
  - Eligible = ≥ 10,496 tokens (4096 + 1024 + 5376). exec_1 / exec_2 used 10,497; that was corrected in exec_3.
    See the exec_3 milestone.
  - PG-19 test + validation: frame 150 books, 145 eligible, 0 overlap with E-0069, **all 145 in the panel**.
  - FreeLaw (pile-val): frame 5,094 opinions, 33 E-0069 documents excluded, 1,179 long enough to tokenize, 359 eligible.
    **200 drawn** (default_rng(70070)).
  - **Panel: 345 documents.** The 159 eligible FreeLaw documents not drawn are listed in panel.json.
  - **Refrozen in exec_2** (launch_1 issue 2). The exec_1 inventory dropped every opinion shorter than 2 × L characters
    before counting tokens. Now the tokenizer length test runs on all 5,061 in-frame opinions (5,094 minus E-0069's 33).
    - **360 eligible** (exec_1: 359). The one added document is freelaw-39738; it was not drawn.
    - Because n changed, the seed-70070 draw changed: 32 FreeLaw documents left the panel and 32 others entered it.
      The other 168 FreeLaw documents and all 145 PG-19 books are unchanged, with identical token ids on all 313
      shared documents.
    - Still 145 + 200 = 345 documents; 160 eligible FreeLaw documents were not drawn.
    - No verdict stream had run on either panel. The exec_1 draw is kept as results/panel_v1_exec1.json.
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
- [x] **exec_2 fix round** (launch_1 issues 1–4): memory probe and two-chain schedule, panel refrozen, aggregate
  pricing / revival / fractions fixed, unit tests 29/29, known-answer 4/4, re-smoke through score.py (details below
  and in results/smoke/smoke.md).
- [x] **exec_3 fix round** (launch_2 issues 1–2):
  - **Eligibility 10,496.**
    - run70 scores steps 0..S−2; the final step S−1 has NaN NLL, and margin / argmax are still recorded.
    - clock.json's field was rewritten by code/elig_v3.py (old value kept as min_tokens_eligible_exec1).
    - Panel regenerated (results/panel_v3_diff.txt):
      - counts identical (PG-19 145 / 145 eligible; FreeLaw 360 eligible, 200 drawn);
      - doc list, order and eligible_not_drawn identical;
      - panel_ids [345, 10496] equals the old [:, :10496] exactly; dev_ids likewise.
  - **Sanity gate in aggregate.py, before any file is written** (full window, finite and identical, every tested
    document).
    - finalize.sh passes --expect_n / --expect_streams, re-checks the gate, and removes the verdict rows on failure.
    - Known-answer 4/4 plus gate cases 4/4; label tests 25/25 PASS.
  - **Re-smoke** (E-0070-smoke3-*, GPU 3, rc 0, 17:13–17:35 wall):
    - gate_pass on both models; no-op identical over all 256 steps (0 non-finite); fp equal across processes;
      final-step NLL NaN.
    - score.py: problems [], lock_ok true; win / kill rows 0.0 / 0.0 (n 2).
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
- Teacher-forced decode of 6400 steps after a 4096-token FP prefill. Each document has 10,496 tokens, so the last
  step (6399) has no target and its NLL is NaN. No window reaches it: the last window ends at post-release step 4960
  (2B), that is, decode step 5984.
- No-op splices run on the first batch of each 'main' job.
- Per model there are two processes. 'main' runs fp, pert, kvswap and recip. 'w' runs fp, wpert, wkvswap and wrecip.
  The fp stream is recomputed in 'w', and aggregate / finalize require it to be bit-identical (it was in the smoke).
- Batch: 4B 32, 2B 48 (fixed in launch.sh). Per-step arrays go to /SSD/huggingface/actquant_E-0070/full/<model>-<main|w>.
  If a job is interrupted, rerunning its command with the same batch size and output folder resumes from the batch
  files already written.
- **Schedule and memory, measured (launch_1 issue 1).** E-0070-memprobe ran on GPU 3 alone with code/mem_probe.py
  (results/memprobe/*.json; table in results/smoke/smoke.md).
  - Method: run70's own prefill / splice / decode on real panel documents. It rebuilds the largest cache set one batch
    holds (base + two T_r snapshots + the live cache at 10,496 rows) and decodes the last 40 steps.
  - Process peaks (nvidia-smi, incl. CUDA context): **4B batch 32: 46,330 MiB; 2B batch 48: 31,360 MiB.** At every
    batch size the peak is the 4,096-token prefill; the decode-time cache set stays below it.
  - Each chain runs its two jobs in sequence, so the worst case is one 4B plus one 2B process: **77,690 of 97,887 MiB
    (95.6 GiB), margin 19.7 GiB.**
  - Chaining: each chain is one detached script that runs `WAIT=1 bash code/job.sh ...` twice. job.sh waits on its own
    child; it never polls a pid. Each job still writes its own launch / submitted / end lines.
  - Self-test with dummy jobs (scratch jobs file): stage 2 started at stage 1's end second, and the rc values 1 and 0
    were recorded.
- **Cost estimate** (from the probe's solo ms per doc-step: 4B 1.06 at the start of decoding and 1.48 at the end,
  mean ≈ 1.27; 2B 0.46 / 0.57, mean ≈ 0.52).
  - Each process decodes 23,552 steps per document (fp 6400 + perturbed 6400 + two splices 5376 each).
  - The 4B chain is about 2 × 352 × 23,552 × 1.27 ms ≈ 5.8 h; 352 is 11 batches of 32.
  - The 2B chain is about 2 × 384 × 23,552 × 0.52 ms ≈ 2.6 h; 384 is 8 batches of 48, the last one with 9 docs.
  - Running both at once slows each by an amount not yet measured. **Expect ≈ 6–8 h of wall time on GPU 3, ≈ 6–8 GPU-h**
    (cap 24).
- finalize.sh checks that all 4 run ids are done and removes any old finalize.done.
  - aggregate.py then runs the **sanity gate before writing anything**:
    - the no-op splices are finite and identical (NLL and argmax) over all 256 steps for every tested document, and
      the reference is finite;
    - fp is identical across processes;
    - the pert step-0 excess is 0;
    - fp is finite before the final step;
    - n = the panel size (345);
    - all six streams are present.
  - On a failure, aggregate.py writes no per_unit.jsonl / metrics.json / outputs.jsonl, only sanity_failed.json, and
    exits 2, which stops finalize.
  - finalize re-checks the written sanity block and deletes the verdict rows if that check fails. Only then does it
    write finalize.done.

## What aggregate.py computes (registered rule, code/aggregate.py)
- **Per document:** E_x = mean excess NLL over the window, for each stream x. The windows are relative to T_r, in units
  of the model's h.
- **Per model, family (pert / wpert), window and source:**
  - T = mean E_pert.
  - R = T − mean E_kvswap.
  - F_rm = 1 − mean E_kvswap / T.
  - F_car = mean E_recip / T.
  - Intervals: paired bootstrap over documents within source, 10,000 resamples, default_rng(70001), percentile.
- **Labels** (exec_2, launch_1 issues 3–4):
  - PRICE / NO-PRICE / UNRESOLVED with tau = 0.002 and the NO-TAIL flag: **only at W20_40**. The other windows get
    pricing = None and no_tail = None.
  - Carrier label DOMINANT-KV / RECURRENT / REDUNDANT / MIXED, at every window, only when T lo95 > 0.
  - When T lo95 ≤ 0, **F_rm and F_car are omitted** from the output. R (paired removal) and C (mean reciprocal excess)
    are reported in nats/token with their intervals.
- **Claim:** WIN, KILL or HOLD, including the "priceable but not dominant" note. Computed only at W20_40
  (`claim_W20_40`); the 4B pert claim decides.
- **Revival flag** (`revival_W5_10`): 1 iff both sources have T lo95 > 0 and DOMINANT-KV at W5_10. It is computed
  directly from those intervals and labels, with no pricing floor. It is reported per model and family; the 4B pert
  flag is `metrics.json: revival_W5_10`.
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
2. **Window and eligibility.** One window per document = its first 10,496 tokens (4096 + 1024 + 5376, the registered
   count; exec_3). The prereg does not fix the position. The final decode step has no target and is scored by no
   window. Eligibility uses the larger D of the two models; both are 5376. (exec_1 / exec_2 used 10,497. The
   regeneration left the panel unchanged.)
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
    Identical snapshots give identical continuations from then on. exec_3: every one of the 256 steps must be finite
    and identical for every tested document, and this gates every verdict row.
11. **Raw per-step arrays** of the full run are written outside the project (/SSD/huggingface/actquant_E-0070/full).
    results/raw_pointer.txt points to them.
12. **Panel refrozen in exec_2** (see Milestones). The rule is unchanged: tokenizer eligibility, then the seed-70070
    draw. The exec_1 inventory had applied a character pre-filter, which the prereg does not have. The draw was redone
    before any verdict stream ran.

## Problems / what a fix round needs
- Memory at the production batch sizes is measured; the wall time of the two chains running together is an estimate
  (see above).
  - If a job OOMs (for example, if another user takes memory on GPU 3): rerun that job's command with a smaller batch
    only on a fresh output folder. Resume needs the same batch size.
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

- 2026-12-09 · exec_2 (fix round after launch_1, 4 issues):
  - Measured memory and speed at production batch sizes on GPU 3 (E-0070-memprobe, rc 0, 77 s).
  - Rewrote launch.sh as two sequential chains. Refroze the panel without the character pre-filter.
  - Fixed aggregate.py: pricing and claim only at W20_40, the W5_10 revival flag, fractions omitted when T lo95 ≤ 0.
  - Extended the unit tests (29/29) and the known-answer contrast (4/4, case C extended, case D added), then re-ran
    the smoke scorer.
  - Status ready, not launched. GPU use ≈ 0.02 GPU-h.
  - Files: experiments/E-0070/{report.md, jobs.jsonl, code/{aggregate.py, panel.py, test_labels.py, known_answer.py,
    job.sh, launch.sh, finalize.sh, mem_probe.py (new)}, results/{panel.json, panel_ids.pt, dev_ids.pt (rewritten,
    same 2 documents), panel_v1_exec1.json (new), memprobe/ (new), sanity/test_labels.json, smoke/{smoke.md,
    known_answer.json, metrics.json, per_unit.jsonl, outputs.jsonl, aggregate_out.json, score_out.json,
    code_hash.txt}, logs/{E-0070-memprobe.log, E-0070-panel-v2.log}}}.
  - No file outside experiments/E-0070 was changed.

- 2026-12-09 · exec_3 (fix round after launch_2, 2 issues):
  - Set eligibility to 10,496: the final decode step has no target. Regenerated the panel (unchanged draw).
  - Added a full-window no-op sanity gate before any verdict row is written, and hardened finalize.sh.
  - Added 4 gate cases to the known-answer contrast. Re-ran the unit tests and the smoke (E-0070-smoke3-*) and
    score.py.
  - Status ready, not launched. GPU use ≈ 0.37 GPU-h (GPU 3, 17:13–17:35, four smoke processes at once).
  - Files: experiments/E-0070/{report.md, jobs.jsonl, code/{run70.py, clock.py, aggregate.py, finalize.sh,
    known_answer.py, smoke_check.sh, elig_v3.py (new)}, results/{clock.json (eligibility field), panel.json,
    panel_ids.pt, dev_ids.pt, panel_v3_diff.txt (new), sanity/test_labels.json, smoke/{smoke.md, known_answer.json,
    metrics.json, per_unit.jsonl, outputs.jsonl, aggregate_out.json, score_out.json, code_hash.txt, raw_*}},
    logs/{E-0070-panel-v3.log, E-0070-smoke3-*.log}}}.
  - No file outside experiments/E-0070 was changed.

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
- exec_2 deleted:
  - the exec_1 copy of panel_ids.pt (28 MB), whose draw is kept as results/panel_v1_exec1.json;
  - the scratchpad known-answer raw data (28 MB) and the chain self-test files (20 KB).
- exec_3 deleted:
  - results/smoke/raw_{4b,2b}-{main,w} of exec_1 (1.2 MB). The smoke3 runs replaced them in the same folders; a
    stale batch0.npz would have been resumed instead of recomputed.
  - results/panel_v2_exec2.json: identical to the new panel.json except L. The comparison is kept in
    results/panel_v3_diff.txt.
  - Scratchpad copies of the v2 panel_ids / dev_ids (29 MB) and the known-answer synthetic data (~50 MB).
  - Kept: the old smoke logs (results/logs/E-0070-smoke-*.log), cited by the exec_1 smoke section.
- **Processes:** none running. GPU 3 is back at 0 MiB (exec_3 end).

## Score and breakdown (PI, 2026-12-10 02:26 UTC): HOLD (computed hold; audit_1 pass, auditor hold)
4B decides, window 20-40 layer-0 half-lives, nats/token [95%]:
| source | tail T | KV-removable R | F_rm | F_car | pricing | carrier |
|---|---|---|---|---|---|---|
| PG-19 (145) | .0069 [.0058, .0081] | .0056 [.0045, .0066] | .80 [.74, .86] | .68 [.61, .74] | PRICE | DOMINANT-KV |
| FreeLaw (200) | .0060 [.0043, .0075] | .0041 [.0021, .0056] | .68 [.46, .80] | .52 [.33, .64] | PRICE | MIXED (dominance unresolved) |
2B (secondary): PRICE and DOMINANT-KV on both. W3 weight arm on layer 0: no tail on 4B. At 5-10 half-lives both 4B sources
are DOMINANT-KV. Output signal: 4.3% argmax flips in the window, 98% of them where the FP margin is < 1.
Against published work (audit): no published number is comparable (different endpoint).
