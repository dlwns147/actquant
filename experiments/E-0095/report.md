status: done        # full run: lanes A (q35_4b), B (q35_2b, q3_4b awqonly), par-C (q3_17b, GPU 0), par-D (q3_4b awqclipstd, GPU 7), guard; see "Parallel second models"

# Report E-0095
Code hash (inside experiments/E-0095: find code -type f | sort | xargs sha256sum | sha256sum): d19c64cf6f4de4b72dbf91461dc12a3dc42b1fac781a4b55e5652e35a65365a3

## Milestones
- [x] code written: code/awqclip95.py (E-0086's awqclip76.py + clip counts per type), build.sh, gsm95.py + arms95.py (hybrid runner = E-0086's gsm76 with weights-only arms), engine95.py + run95d.py (dense runner = engine93 fp mode), job95.sh / waitgpu.sh (lanes), smoke.sh, smoke2.sh, check95d.py, pilot.sh, pilot95.py, full.sh, launch.sh, finalize.sh, finalize95.py, sanity95.py
- [x] builds: 8 W4 g128 builds (awqonly = --clip none, awqclipstd = --clip std) for q35_4b, q35_2b, q3_4b, q3_17b under /SSD/huggingface/actquant_E-0095/qweights (jobs E-0095-build-hyb 880 s, E-0095-build-dense2 ~13 min; build metas in results/qweights/*.json)
- [x] sanity (results/sanity.json; table in results/smoke/smoke.md): clip counts per type match the rule in all 4 models, awqonly has 0 clipped linears
- [x] smoke through the production runners and scorer (results/smoke/smoke.md, score_smoke.json: problems [], lock_ok true), known-answer contrast matches (-0.5)
- [x] timing pilot (first 8 items per cell, both arms, bs 8): jobs E-0095-pilot-hyb (running on GPU 1 at the time of writing; q35_4b awqonly think 8 items: 567 s, 15822 steps, 50582 tokens) and E-0095-pilot-dense (still waiting for an empty GPU: none was empty). Pilot raw: results/pilot/raw/<model>/<arm>
- [ ] full run: launched (lanes E-0095-full-A, E-0095-full-B); finalize pending
- [ ] done

## Next step (nothing re-invokes this call)
1. When both pilot jobs have an end line in jobs.jsonl: `source code/env.sh; python code/pilot95.py` writes results/pilot/pilot.md (wall, tokens, tok/s per cell; paired discordance of ours vs awqonly on the 8 items; attainable half-widths for n = 300 / 200 / 150). Copy its numbers into this report ("Pilot") BEFORE the full run (prereg).
2. Decide n per model (prereg: all 300 unless the 20 GPU-h projection is exceeded; my a-priori estimate from E-0086's ~3 h per 4B arm: 4B 2 arms ~6 GPU-h, 2B ~4, dense 4B ~2-3, 1.7B ~1.5-2, i.e. ~14-15 GPU-h at n = 300) and write results/n_per_model.json, e.g. {"q35_4b": 300, "q35_2b": 300, "q3_4b": 300, "q3_17b": 300}.
3. `bash code/launch.sh` (two lanes E-0095-full-A: q35_4b then q3_17b; E-0095-full-B: q35_2b then q3_4b; each waits for ONE empty GPU, so at most 2 GPUs), then `bash code/finalize.sh` and `python scripts/score.py experiments/E-0095 --out experiments/E-0095/verdict.json`.
BF16 arms (prereg arm 0) are not in the lanes: the decision table uses awqonly vs ours only; q35_4b BF16 think / nothink rows exist from E-0086 (E-0068 a0, same runtime); BF16 for the other 3 models would cost ~2-4 GPU-h more and only enter if the PI wants it.

## Pilot
PILOT (code/pilot95.py, results/pilot/pilot.md; 8 items per cell, bs 8):

# E-0095 timing pilot (first 8 items per cell, bs 8)

| model | arm | endpoint | n | wall s | gen tokens | tok/s | cap rate | acc |
|---|---|---|---|---|---|---|---|---|
| q35_4b | awqonly | nothink_greedy | 8 | 23 | 2895 | 125 | 0.00 | 0.875 |
| q35_4b | awqonly | think_sample | 8 | 568 | 50582 | 89 | 0.00 | 1.000 |
| q35_4b | awqclipstd | nothink_greedy | 8 | 21 | 2979 | 139 | 0.00 | 1.000 |
| q35_4b | awqclipstd | think_sample | 8 | 422 | 56044 | 133 | 0.00 | 1.000 |
| q35_2b | awqonly | nothink_greedy | 8 | 25 | 4899 | 194 | 0.25 | 0.625 |
| q35_2b | awqonly | think_sample | 8 | 477 | 102664 | 215 | 0.62 | 0.375 |
| q35_2b | awqclipstd | nothink_greedy | 8 | 25 | 4174 | 169 | 0.25 | 0.625 |
| q35_2b | awqclipstd | think_sample | 8 | 424 | 117453 | 277 | 0.75 | 0.250 |
| q3_4b | awqonly | nothink_greedy | 8 | 14 | 2556 | 185 | 0.00 | 0.875 |
| q3_4b | awqonly | think_sample | 8 | 109 | 18350 | 169 | 0.00 | 1.000 |
| q3_4b | awqclipstd | nothink_greedy | 8 | 22 | 2802 | 128 | 0.00 | 0.875 |
| q3_4b | awqclipstd | think_sample | 8 | 297 | 22492 | 76 | 0.00 | 1.000 |
| q3_17b | awqonly | nothink_greedy | 8 | 22 | 2882 | 131 | 0.12 | 0.625 |
| q3_17b | awqonly | think_sample | 8 | 160 | 25523 | 159 | 0.00 | 0.875 |
| q3_17b | awqclipstd | nothink_greedy | 8 | 17 | 2847 | 166 | 0.00 | 0.750 |
| q3_17b | awqclipstd | think_sample | 8 | 132 | 20878 | 158 | 0.00 | 0.875 |

## paired discordance, think, ours (awqclipstd) vs awqonly, and attainable 95% half-width 1.96*sqrt(d/n)

| model | pilot n | ours-only / awqonly-only | d (pilot) | hw n=300 | hw n=200 | hw n=150 | hw n=300 at d=0.10 | hw n=300 at d=0.20 |
|---|---|---|---|---|---|---|---|---|
| q35_4b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |
| q35_2b | 8 | 0 / 1 | 0.125 | 0.040 | 0.049 | 0.057 | 0.036 | 0.051 |
| q3_4b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |
| q3_17b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |

NO HARM needs the lower bound of (ours - awqonly) above -0.05: with a true difference near 0 this needs a half-width below 0.05, i.e. d below 0.0007 * n (n = 300: d < 0.19; n = 200: d < 0.13).

Reading (facts): think discordance in the pilot is 0 / 8 for q35_4b, q3_4b, q3_17b and 1 / 8 (awqonly-only) for q35_2b; the half-width at n = 300 is 0.036 at d = 0.10 and 0.051 at d = 0.20, NO HARM needs d < 0.19 at n = 300. With 8 items the discordance is not measured; the dense NO HARM can clear -0.05 only if the true discordance is < ~0.19 at n = 300 (not established by the pilot; stated before the full run as the prereg requires: if the final intervals do not clear, only the counterexample rows (2B HARM, dense HARM) are decisive). q35_2b caps 62 - 75 % of think completions at 16K in the pilot (floor effects likely).
Cost projection (a-priori from the pilot tok/s and E-0086's ~3 h per 4B arm): q35_4b ~6 GPU-h, q35_2b ~4-5, q3_4b ~3, q3_17b ~2; ~15-17 GPU-h plus ~2 GPU-h pilot, under the 20 GPU-h cap; n is therefore kept at 300 (results/n_per_model.json). If the running lanes pass ~18 GPU-h, the cap is binding and a later call must cut.
 so far (q35_4b awqonly, 8 items, bs 8): nothink greedy 1K 23 s (2895 tokens, 656 steps); think 16K 567 s (50582 tokens, 15822 steps, 36 ms / step). Dense engine95 at B = 2: ~90 tok/s (22 ms / step) on a smoke run; dense speed at B = 24 not measured yet.

## Against published work
none (internal comparison).

## Calls
- 2026-12-10 · exec_1: wrote the code above, ran the 8 builds, sanity, smoke (+ a fix round: engine93 path in env.sh, dtype log for GDN states, engine95-vs-HF check), launched the pilot lanes, wrote launch.sh / finalize.sh / finalize95.py; files changed: only inside experiments/E-0095/ (code/, results/, jobs.jsonl, report.md); outside: /SSD/huggingface/actquant_E-0095/qweights (builds, 38 GB), /SSD/actquant_rloop/E-0095/triton (triton cache).

- 2026-12-10 · exec_2: ran pilot95.py, wrote results/n_per_model.json (300 each), changed code/job95.sh (lane GPU lock kept until the job's memory shows on its GPU, max 10 min, instead of a fixed 120 s) and a comment in code/waitgpu.sh (selection unchanged: no compute process and < 1 GiB, twice 20 s apart, flock between lanes), launched code/launch.sh. Only files inside experiments/E-0095. finalize / tables not run yet (lanes still running).

## Breakdown and outputs
(pending the full run; finalize95.py writes tables.md with per model x arm x endpoint: acc, cap rate, loop, tokens mean / median, </think> position, margin / entropy medians, failure types; paired ours - awqonly with bootstrap CI and the HARM / NO HARM / UNRESOLVED call per model; examples.md with 5 ours-capped / awqonly-finished items per model.)
Smoke-level facts only: results/smoke/tables.md (2 items; ours = a synthetic copy).

## Deviations from the prereg
1. Builds are sequential (E-0086's awqclip76 procedure): layer i is calibrated on the outputs of the already-quantized layers < i, so awqonly and awqclipstd differ not only in the clipped tensors but also, from layer 1 on, in the unclipped ones (their inputs differ). The prereg's sanity line "the two W4 builds differ exactly in the clipped tensors" holds only for layer 0 (checked: unclipped types equal, clipped types different). Same procedure as E-0086's builds.
2. GDN recurrent state is native fp32 (conv state bf16), not BF16; both are unquantized, as in E-0068 a0 / E-0086's runtime. Logged in info.json "dtypes" and smoke.md. KV is bf16.
3. Dense runner: sampler = the same E-0064 sampler definition (per-item torch Generator, seed 64000 + idx, T 1.0, top-k 20, top-p .95, inverse CDF) applied to engine95 logits, but the dense model's logits differ from the hybrids', so streams are shared across the two arms of a model, not across models. Dense signals: margin / entropy / ptok computed as in gsm76 (raw top1-top2, entropy of softmax(logits / T), probability of the emitted token under the warped distribution).
4. Endpoints: nothink greedy 1K and think sampled 16K only (the prereg's endpoints); E-0086's extra nothink sampled run is not repeated. Hybrid batch 50 (nothink 100), dense continuous batching B = 24 (4B KV memory), pilot bs 8.
5. The dense 4B hybrid-vs-HF check diverges at token 29 on a 0.25-logit near-tie (smoke.md).

## Problems / what a fix round needs
- GPUs: none empty at call time; each lane waits (waitgpu.sh, flock so lanes do not pick the same GPU; a first version raced and picked GPU 6 twice: E-0095-build-dense was killed by pid and relaunched as E-0095-build-dense2, see its end line in jobs.jsonl).
- No dense thinking completion finished within the 2048-token smoke; finished dense think scoring is checked on pilot rows (pilot95 / finalize95 read them).

## Cleanup
Deleted: results/smoke/raw_hyb_run1 (smoke rows of the pre-dtype-log code, small), results/sanity_part.json, code/__pycache__. Left on purpose: /SSD/huggingface/actquant_E-0095/qweights (38 GB: the 8 builds; the full run loads them), /SSD/actquant_rloop/E-0095/triton (triton cache used by the dense lanes), results/smoke/fin_raw (known-answer input, cited in smoke.md), all logs and jobs.jsonl. Detached jobs still running: E-0095-pilot-hyb, E-0095-pilot-dense (needed; end by themselves).

## Parallel second models (call exec_3, 2026-12-10)
- Smoke (2 items, think cap 256 + nothink, bs 24) on the new GPUs: GPU 0 q3_17b awqonly rc 0, GPU 7 q3_4b awqclipstd rc 0; outputs and logs in results/smoke/par/ (no scorer run: same runners as the full run).
- State at the call: lane B had already left q35_2b (both arms done) and was running q3_4b awqonly (think phase, GPU 3); lane A was running q35_4b awqclipstd (GPU 1). So the split differs from "second models start on GPU 0 / 7":
  - **E-0095-par-C** (GPU 0, `code/full.sh q3_17b`): both q3_17b arms, same code / items / settings. Replaces lane A's second model.
  - **E-0095-par-D** (GPU 7, `runm.sh q3_4b awqclipstd ... --first 300 --bs 24`): the q3_4b awqclipstd arm only. q3_4b awqonly stays with lane B (its raw dir is being written by it), so no raw dir has two writers.
  - **E-0095-par-guard** (`code/par_guard.sh`, pid in jobs.jsonl): SIGSTOPped the two lanes' `full.sh` shells (pids 608423, 610986) so they cannot start another cell; their running python children continue. When A's q35_4b awqclipstd python (648992) / B's q3_4b awqonly python (651008) exits, the guard SIGKILLs the stopped shell. Lane A and B then end with rc 137 in jobs.jsonl (the end line comes after the real work finished; not a failure of the cells). Lane files read by the running lanes were not edited.
- finalize needs: q35_4b, q35_2b (lanes A, B), q3_4b awqonly (B) + awqclipstd (D), q3_17b (C). The `code/finalize.sh` run ids list should include E-0095-par-C / -D.
- New files: code/par_lane.sh, code/par_guard.sh, results/smoke/par/, results/logs/E-0095-par-*.log. No project code outside E-0095 changed.
- Observed after 1 min: par-C ~860 tok/s, par-D ~690 tok/s.

## Calls (exec_3)
2026-12-10: smoked 2 items on GPU 0 and 7, launched par-C, par-D and the guard; files: report.md, jobs.jsonl, code/par_lane.sh, code/par_guard.sh, results/smoke/par/, results/logs/E-0095-par-*.log.

## Cleanup (exec_3)
Removed the two /tmp gpu lock dirs. Left on purpose: results/smoke/par (cited above), the guard (runs until the two lane children exit; needed so lanes A/B never start their second models).

## Finalize (call exec_4, 2026-12-10)
- Cell check (code/count_check.py): all 16 (model, arm, endpoint) cells have 300 items (results/n_per_model.json), no duplicate ids. full-A / full-B rc 137 = guard kills after their last cell; finalize.sh run-id list now: full-A, full-B (done or the planned kill), par-C, par-D (done). finalize.sh ran, results/finalize.done written.
- verdict.json (score.py, lock_ok true, problems []): verdict "promote"; win row acc_think qwen35_2b ours - awqonly = -0.083, CI [-0.14, -0.027], below -0.05: met (i.e. HARM on qwen35_2b).
- Decision table (paired bootstrap, ours - awqonly, n 300):

| model | endpoint | ours | awqonly | diff | 95% CI | ours-only / awqonly-only | decision |
|---|---|---|---|---|---|---|---|
| qwen35_4b | think | 0.810 | 0.767 | +0.043 | [+0.000, +0.090] | 31 / 18 | NO HARM |
| qwen35_4b | nothink | 0.897 | 0.880 | +0.017 | [-0.010, +0.043] | 12 / 7 | - |
| qwen35_2b | think | 0.353 | 0.437 | -0.083 | [-0.140, -0.027] | 29 / 54 | HARM |
| qwen35_2b | nothink | 0.677 | 0.717 | -0.040 | [-0.090, +0.010] | 21 / 33 | - |
| qwen3_4b | think | 0.930 | 0.930 | +0.000 | [-0.023, +0.023] | 6 / 6 | NO HARM |
| qwen3_4b | nothink | 0.847 | 0.833 | +0.013 | [-0.020, +0.050] | 17 / 13 | - |
| qwen3_1.7b | think | 0.873 | 0.887 | -0.013 | [-0.043, +0.017] | 8 / 12 | NO HARM |
| qwen3_1.7b | nothink | 0.757 | 0.757 | +0.000 | [-0.043, +0.043] | 24 / 24 | - |

  No model is "unresolved". Full table with tokens, margins, entropy, failure types: results/tables.md.
- Failure split, think 16K (results/lenbins.md, by output-length bin): the loss on qwen35_2b is all cap / unfinished: ours capped 193/300 (0.643; 189 open think, 4 after think) vs awqonly 163/300 (0.543); wrong answers among finished 1 vs 6; accuracy among finished: ours 106/107, awqonly 131/137. qwen35_4b: capped 53 ours vs 62 awqonly; finished wrong 4 vs 8. Qwen3 dense models: no caps; wrong answers only (qwen3_4b 21 vs 21; qwen3_1.7b 38 vs 34); wrong answers concentrate in the 4000-16000 bins for both arms.
- 2B floor-risk note: qwen35_2b think is near the floor in both arms (accuracy 0.35 / 0.44, cap 0.64 / 0.54, loop rate 0.23 / 0.17, median tokens 16384 for both); the arm difference there is a difference in how many items finish within 16K, not in answer correctness among finished. nothink 1K has cap 0.097 / 0.093 and diff -0.040 (CI includes 0).
- Examples where the arms disagree (3+ per model, with margin / entropy): results/examples.md (ours capped, awqonly finished; for qwen35_4b e.g. idx 314: ours capped at 16384 with margin median 3.75, awqonly finished in 1330 tokens with margin median 9.75).
- Blind audit packet: /SSD/actquant_rloop/E-0095/audit_packet (prereg, code, verdict.json with --blind redaction, per_unit, metrics, tables, examples, outputs, smoke.md; no report).
- Gap: examples.md has 5 ours-capped / awqonly-finished items for qwen35_4b and qwen35_2b only; the qwen3_4b and qwen3_1.7b sections are empty because those models have no capped think items. The 3-examples-per-model request is NOT met for them; arm-disagreement items for them are in results/per_unit.jsonl (6 / 6 and 8 / 12 discordant items) but were not quoted.

## Calls (exec_4)
2026-12-10: verified cell counts, edited code/finalize.sh (run-id list), added code/count_check.py and code/lenbins.py, ran finalize.sh and score.py; files changed: code/finalize.sh, code/count_check.py, code/lenbins.py, results/{per_unit.jsonl,metrics.json,tables.md,lenbins.md,outputs.jsonl,examples.md,finalize.done}, verdict.json, report.md. Nothing outside experiments/E-0095 except the audit packet folder.

## Cleanup (exec_4)
Deleted code/__pycache__. Left on purpose: /SSD/actquant_rloop/E-0095/audit_packet (for the audit), /SSD/huggingface/actquant_E-0095/qweights (38 GB builds, delete when no more runs need them), triton cache, raw results (144 MB) cited by finalize.
