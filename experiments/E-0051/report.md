status: done           # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0051

Pre-launch hand-over after the exec_9 fix round (launch_3.md issues 1-4). Code hash
`aaffe4cf7167a033a71daa057a8b274e0aebcf16f351dc6dace1d372e3264a8e` (`find code -type f | sort | xargs sha256sum |
sha256sum` in experiments/E-0051; = code_rev of the smoke7 launches). (1) J now follows the project's eval_loss path in
both modes: prefill L - 512, then the last 512 tokens in 4 stride-128 chunks (all 512 aligned predictions kept); the
packed cache got a stride update (E-0048's refuses chunks) that mirrors the fake's _update_stride and attends with sdpa
over the dequantised packed cache. J smoke E-0051-smoke7-qwen3 / -llama (gpu1, rc 0): packed J is bit-identical to fake
on all 6 windows (per-token JSD max |diff| 0.0). On this path the packed GEMV decode kernel is not exercised by J (only
by json / niah generation). (2)-(4) finalize.py: sanity cfg merge, strict JSON everywhere, zero common items ->
undefined + incomplete; plus five other unguarded paths (results/smoke/smoke.md, exec_9). Known-answer contrast PASS,
29 / 29 checks (new K10 zero common items; strict-JSON check on every case). Full run: `bash code/launch.sh` (not
launched), then `bash code/finalize.sh`.

## Milestones
- [x] code written: run51.py, prep_inputs.py, finalize.py, packed_ext.py (exec_2); csrc/packed3.cu, packed3.py,
      hqq_bitpack_ref.py, unit51.py (exec_3, D-038); job.sh (exec_4); launch.sh, finalize.sh, known_answer.py (exec_5)
- [x] inputs prepared (E-0051-prep-gs15, rc 0): llama.pt / qwen3.pt (outside the project: results/inputs/POINTER.md),
      cfgs.json (8 Qwen3 + 12 Llama configurations), manifest.json; exec_6: json_kv rebuilt to fit 16K (prep_inputs.py
      --json_only, results/logs/E-0051-prep-json16k.log, rc 0)
- [x] exec_6 fixes of launch_1 issues 1-6 (list in results/smoke/smoke.md "exec_6 changes")
- [x] sanity test: unit51.py on GPU (E-0051-unit6-gpu, gpu0, rc 0): A-D pass
- [x] smoke through the production scorer (E-0051-smoke4-qwen3 gpu0 / -llama gpu1, rc 0); finalize.py; score.py;
      known-answer contrast PASS (K0-K6, incl. the score.py path on a scratch copy with a predictions block)
- [x] exec_7: J = all 512 positions (run51.py); J smoke re-run E-0051-smoke5-qwen3 (gpu0) / -llama (gpu1), rc 0;
      finalize.py, score.py, known-answer contrast re-run (PASS)
- [x] exec_8: finalize.py c1 unevaluable on nonfinite mean J, c2 finite ratio for every expected configuration x
      corpus, c4 incl. sanity / row nonfinite values; run51.py phase_sanity records nonfinite values; known-answer
      K7-K9 added; smoke re-finalized (no GPU run)
- [x] exec_9: stride-128 J path in both modes (run51.py mode_logits; packed_ext.py PackedCacheX stride update);
      finalize.py sanity merge / strict JSON / zero common items (+5 other guards); known-answer K9 exact shape, K10,
      strict JSON; J smoke E-0051-smoke7-llama, -qwen3 (gpu1, rc 0); finalize.py, score.py, known-answer PASS (29)
- [ ] full run launched (by the PI after the check: `bash code/launch.sh`)
- [ ] done

## Smoke result (results/smoke/)
score.py output (`python scripts/score.py experiments/E-0051 --results results/smoke`): verdict "none", lock_ok true,
problems ["no ```predictions block with rows in prereg.md"], checks [] (expected: PI decision 2). finalize.py's acceptance
(results/smoke/acceptance.json; the same values are the 24 "acceptance" rows of per_unit.jsonl):

| model | c0 complete | c1 rank gov | c1 rank wiki | c2 \|rel J\| <= 2% (all 512 positions) | c3 json | c3 niah | c4 no error / NaN |
|---|---|---|---|---|---|---|---|
| qwen3 (1 cfg) | pass | pass (1 cfg) | pass (1 cfg) | pass: gov 0.00%, wiki 0.00% (bit-identical) | pass | pass | pass |
| llama (2 cfgs) | pass | pass (tau 1.0) | pass (tau 1.0) | pass: 0.00% on all 4 (bit-identical) | pass | pass | pass |

n = 1 window per corpus and 2 json / 2 niah items per configuration in the smoke. J rows come from E-0051-smoke7-*
(exec_9, stride-128 path, --phases j); sanity, json and niah rows from E-0051-smoke4-* (exec_6; generation code unchanged since).

Known-answer contrast (results/smoke/known_answer.txt, all 29 checks PASS; K7-K10 and the strict-JSON check are
described in smoke.md exec_8 / exec_9): K1 packed J x 1.05 -> rel_diff +0.0500, c2
fails; K2 one json item 1 -> 0 at n = 2 -> diff_pp -50.0, c3 fails; K3 reordered J -> tau_b -1, c1 fails; K4 one missing
packed row -> llama incomplete, every llama criterion fails, no finalize.done; K5 tie in fake broken by packed -> c1
fails; K6 packed := fake -> all pass and score.py (scratch copy with a predictions block) gives promote; K0 (unchanged
smoke) -> both models' rows 1.0, met.

## Launch plan (code/launch.sh, unchanged)
3 detached shards, one gs15 GPU each, chosen at launch among GPUs with no process and < 1 GB used (the script exits
without launching if fewer than 3 are free): E-0051-full-qwen3 (8 configurations), E-0051-full-llama-a (b2_*,
b3_g32_*: 6), E-0051-full-llama-b (b3_g128_*, b4_*: 6). Full item counts (run51.py defaults: gov 16 x 8K, wiki 32 x
2K, json_kv 200 x <= 16,344 + 40, niah 100 x 32,752 + 16), both modes per configuration. Estimate from the exec_7 smoke: 35-50
min per configuration (the exec_9 stride J is faster than the single-token J: ~3 s vs ~30 s per configuration and
window pair in the smoke, so this is an upper bound) -> 12-17 GPU-h (budget 20); wall ~5-7 h (Qwen3 shard), ~3.5-5 h (Llama shards).
finalize.sh: finalize.py --cfgs_json results/inputs/cfgs.json --expect 'qwen3=all;llama=all' --n_items
gov=16,wiki=32,json=200,niah=100; results/finalize.done only when every expected configuration has every expected item
in both modes (exit 4 otherwise).

## Breakdown and outputs (full run; results/breakdown.md, acceptance.json; audit_1 pass, verdict unscorable: engineering, no predictions rows)
Result (PI, 12-09): all four acceptance criteria pass on both models, all 20 configurations. J (JSD gov 8K / wt2 2K):
packed = fake on every one of 491,520 paired positions (rel 0%; but the J path is prefill + stride-128 SDPA over the
dequantised packed cache: it does not exercise the single-token GEMV kernel, which changed top-1 in 1 of 20 sanity
checks). Rankings by J identical (tau 1.0) on gov and wiki, both models. Exact match: |packed - fake| <= 1 pp per
configuration, 0 flipped separated pairs (Llama json 38 / niah 9 separated; Qwen3 json 23, niah 0 of 28 eligible: NIAH
ranking untested on Qwen3); 5 of 40 paired 95% intervals reach -3 / +3 pp (beyond the 1.5 pp point tolerance).
Outputs: generated text diverges often while scores tie — json 472 / 2400 items (Llama) and 465 / 1600 (Qwen3) diverge,
niah 4 / 1200 and 61 / 800; a different decode path changes the token sequence, rarely the extracted answer.
Cost: generation time packed / fake 0.94 (Llama json) to 1.09 (Qwen3 json); peak memory 1-3.5 GiB lower (Qwen3 47.7 vs
51.2 GiB at NIAH 32K). Packed may replace fake for J-based scoring and allocation ranking at these settings; for
generation-based endpoints expect item-level churn (~20-30% of json outputs) with unchanged means.

| model | configuration | metric (ctx) | n | fake | packed | packed - fake | rel / 95% CI (pp) | diverged items | s fake / packed | peak GiB f / p |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | b2_g128_t0 | jsd_gov (8192) | 16 | 0.03060 | 0.03060 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 34.9 |
| llama | b2_g128_t0 | jsd_wt2 (2048) | 32 | 0.03682 | 0.03682 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b2_g128_t0 | json_exact (16384) | 200 | 0.37000 | 0.37000 | +0.00000 | [-2.0, +2.0] | 76 | 468 / 420 | 33.7 / 32.0 |
| llama | b2_g128_t0 | niah_exact (32768) | 100 | 0.97000 | 0.96000 | -0.01000 | [-3.0, +0.0] | 2 | 268 / 260 | 37.6 / 34.1 |
| llama | b2_g128_t1 | jsd_gov (8192) | 16 | 0.03604 | 0.03604 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 34.9 |
| llama | b2_g128_t1 | jsd_wt2 (2048) | 32 | 0.03853 | 0.03853 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b2_g128_t1 | json_exact (16384) | 200 | 0.30000 | 0.29500 | -0.00500 | [-1.5, +0.0] | 75 | 486 / 453 | 33.7 / 32.0 |
| llama | b2_g128_t1 | niah_exact (32768) | 100 | 0.96000 | 0.96000 | +0.00000 | [+0.0, +0.0] | 1 | 284 / 277 | 37.6 / 34.1 |
| llama | b2_g32_t0 | jsd_gov (8192) | 16 | 0.01096 | 0.01096 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 35.0 |
| llama | b2_g32_t0 | jsd_wt2 (2048) | 32 | 0.01272 | 0.01272 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b2_g32_t0 | json_exact (16384) | 200 | 0.94000 | 0.94000 | +0.00000 | [+0.0, +0.0] | 14 | 468 / 424 | 33.7 / 32.1 |
| llama | b2_g32_t0 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 1 | 269 / 261 | 37.6 / 34.3 |
| llama | b2_g32_t1 | jsd_gov (8192) | 16 | 0.01671 | 0.01671 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 35.0 |
| llama | b2_g32_t1 | jsd_wt2 (2048) | 32 | 0.01731 | 0.01731 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b2_g32_t1 | json_exact (16384) | 200 | 0.93000 | 0.93500 | +0.00500 | [+0.0, +1.5] | 24 | 487 / 458 | 33.7 / 32.1 |
| llama | b2_g32_t1 | niah_exact (32768) | 100 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 0 | 283 / 276 | 37.6 / 34.3 |
| llama | b3_g128_t0 | jsd_gov (8192) | 16 | 0.00380 | 0.00380 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 35.1 |
| llama | b3_g128_t0 | jsd_wt2 (2048) | 32 | 0.00531 | 0.00531 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b3_g128_t0 | json_exact (16384) | 200 | 0.98000 | 0.99000 | +0.01000 | [+0.0, +2.5] | 35 | 465 / 445 | 33.7 / 32.2 |
| llama | b3_g128_t0 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 268 / 263 | 37.6 / 34.5 |
| llama | b3_g128_t1 | jsd_gov (8192) | 16 | 0.01079 | 0.01079 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 35.1 |
| llama | b3_g128_t1 | jsd_wt2 (2048) | 32 | 0.01096 | 0.01096 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b3_g128_t1 | json_exact (16384) | 200 | 0.99500 | 0.99500 | +0.00000 | [+0.0, +0.0] | 39 | 484 / 478 | 33.7 / 32.2 |
| llama | b3_g128_t1 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 284 / 279 | 37.6 / 34.4 |
| llama | b3_g32_t0 | jsd_gov (8192) | 16 | 0.00174 | 0.00174 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 35.3 |
| llama | b3_g32_t0 | jsd_wt2 (2048) | 32 | 0.00203 | 0.00203 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b3_g32_t0 | json_exact (16384) | 200 | 0.99500 | 0.99500 | +0.00000 | [+0.0, +0.0] | 36 | 467 / 438 | 33.7 / 32.3 |
| llama | b3_g32_t0 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 268 / 263 | 37.6 / 34.6 |
| llama | b3_g32_t1 | jsd_gov (8192) | 16 | 0.00853 | 0.00853 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 35.3 |
| llama | b3_g32_t1 | jsd_wt2 (2048) | 32 | 0.00785 | 0.00785 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b3_g32_t1 | json_exact (16384) | 200 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 44 | 486 / 470 | 33.7 / 32.3 |
| llama | b3_g32_t1 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 283 / 278 | 37.6 / 34.6 |
| llama | b4_g128_t0 | jsd_gov (8192) | 16 | 0.00085 | 0.00085 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 35.3 |
| llama | b4_g128_t0 | jsd_wt2 (2048) | 32 | 0.00114 | 0.00114 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b4_g128_t0 | json_exact (16384) | 200 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 37 | 464 / 425 | 33.7 / 32.3 |
| llama | b4_g128_t0 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 268 / 260 | 37.6 / 34.6 |
| llama | b4_g128_t1 | jsd_gov (8192) | 16 | 0.00786 | 0.00786 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 35.3 |
| llama | b4_g128_t1 | jsd_wt2 (2048) | 32 | 0.00716 | 0.00716 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b4_g128_t1 | json_exact (16384) | 200 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 29 | 483 / 457 | 33.7 / 32.3 |
| llama | b4_g128_t1 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 283 / 276 | 37.6 / 34.6 |
| llama | b4_g32_t0 | jsd_gov (8192) | 16 | 0.00049 | 0.00049 | +0.00000 | +0.00% | 0 | 8 / 9 | 38.1 / 35.5 |
| llama | b4_g32_t0 | jsd_wt2 (2048) | 32 | 0.00054 | 0.00054 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b4_g32_t0 | json_exact (16384) | 200 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 37 | 466 / 427 | 33.7 / 32.4 |
| llama | b4_g32_t0 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 269 / 262 | 37.6 / 34.8 |
| llama | b4_g32_t1 | jsd_gov (8192) | 16 | 0.00753 | 0.00753 | +0.00000 | +0.00% | 0 | 9 / 10 | 38.1 / 35.5 |
| llama | b4_g32_t1 | jsd_wt2 (2048) | 32 | 0.00672 | 0.00672 | +0.00000 | +0.00% | 0 | 4 / 4 | 35.0 / 33.8 |
| llama | b4_g32_t1 | json_exact (16384) | 200 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 26 | 485 / 463 | 33.7 / 32.4 |
| llama | b4_g32_t1 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 284 / 278 | 37.6 / 34.8 |
| qwen3 | band_5.155_01 | jsd_gov (8192) | 16 | 0.08538 | 0.08538 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.6 |
| qwen3 | band_5.155_01 | jsd_wt2 (2048) | 32 | 0.10782 | 0.10782 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.155_01 | json_exact (16384) | 200 | 0.12500 | 0.13000 | +0.00500 | [+0.0, +1.5] | 103 | 545 / 603 | 47.4 / 45.6 |
| qwen3 | band_5.155_01 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 7 | 378 / 360 | 51.2 / 47.7 |
| qwen3 | band_5.155_02 | jsd_gov (8192) | 16 | 0.09096 | 0.09096 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.6 |
| qwen3 | band_5.155_02 | jsd_wt2 (2048) | 32 | 0.11674 | 0.11674 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.155_02 | json_exact (16384) | 200 | 0.27000 | 0.27000 | +0.00000 | [+0.0, +0.0] | 62 | 546 / 601 | 47.3 / 45.6 |
| qwen3 | band_5.155_02 | niah_exact (32768) | 100 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 6 | 379 / 361 | 51.2 / 47.7 |
| qwen3 | band_5.155_03 | jsd_gov (8192) | 16 | 0.08989 | 0.08989 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.6 |
| qwen3 | band_5.155_03 | jsd_wt2 (2048) | 32 | 0.11733 | 0.11733 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.155_03 | json_exact (16384) | 200 | 0.10500 | 0.10000 | -0.00500 | [-1.5, +0.0] | 104 | 544 / 595 | 47.3 / 45.6 |
| qwen3 | band_5.155_03 | niah_exact (32768) | 100 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 7 | 377 / 358 | 51.2 / 47.6 |
| qwen3 | band_5.762_00 | jsd_gov (8192) | 16 | 0.04974 | 0.04974 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.7 |
| qwen3 | band_5.762_00 | jsd_wt2 (2048) | 32 | 0.05699 | 0.05699 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.762_00 | json_exact (16384) | 200 | 0.53500 | 0.54500 | +0.01000 | [+0.0, +2.5] | 57 | 541 / 592 | 47.3 / 45.6 |
| qwen3 | band_5.762_00 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 15 | 376 / 357 | 51.2 / 47.8 |
| qwen3 | band_5.762_01 | jsd_gov (8192) | 16 | 0.05242 | 0.05242 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.7 |
| qwen3 | band_5.762_01 | jsd_wt2 (2048) | 32 | 0.06329 | 0.06329 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.762_01 | json_exact (16384) | 200 | 0.56000 | 0.56500 | +0.00500 | [+0.0, +1.5] | 67 | 542 / 594 | 47.3 / 45.6 |
| qwen3 | band_5.762_01 | niah_exact (32768) | 100 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 10 | 376 / 357 | 51.2 / 47.7 |
| qwen3 | band_5.762_02 | jsd_gov (8192) | 16 | 0.04699 | 0.04699 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.6 |
| qwen3 | band_5.762_02 | jsd_wt2 (2048) | 32 | 0.05956 | 0.05956 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | band_5.762_02 | json_exact (16384) | 200 | 0.57000 | 0.58000 | +0.01000 | [-1.0, +3.0] | 49 | 541 / 591 | 47.3 / 45.6 |
| qwen3 | band_5.762_02 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 6 | 375 / 356 | 51.2 / 47.7 |
| qwen3 | knap7 | jsd_gov (8192) | 16 | 0.03922 | 0.03922 | +0.00000 | +0.00% | 0 | 10 / 11 | 51.9 / 48.5 |
| qwen3 | knap7 | jsd_wt2 (2048) | 32 | 0.06929 | 0.06929 | +0.00000 | +0.00% | 0 | 5 / 5 | 49.3 / 48.1 |
| qwen3 | knap7 | json_exact (16384) | 200 | 0.99000 | 0.99000 | +0.00000 | [+0.0, +0.0] | 10 | 538 / 584 | 47.3 / 45.5 |
| qwen3 | knap7 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 5 | 373 / 353 | 51.2 / 47.5 |
| qwen3 | s0le6 | jsd_gov (8192) | 16 | 0.03688 | 0.03688 | +0.00000 | +0.00% | 0 | 9 / 10 | 51.9 / 48.5 |
| qwen3 | s0le6 | jsd_wt2 (2048) | 32 | 0.07279 | 0.07279 | +0.00000 | +0.00% | 0 | 4 / 5 | 49.3 / 48.1 |
| qwen3 | s0le6 | json_exact (16384) | 200 | 0.97500 | 0.97500 | +0.00000 | [+0.0, +0.0] | 13 | 534 / 573 | 47.3 / 45.5 |
| qwen3 | s0le6 | niah_exact (32768) | 100 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 5 | 369 / 348 | 51.2 / 47.6 |


## Deviations from the prereg
- 3-bit packing: HQQ pack_3bit_32 layout along the head dim (D-038), 3.25 bits / code at D = 128 (not 3.0); same
  codes and dequantised values as fake (checked bit for bit). Allowed by the prereg ("or a new implementation").
- J reference: FP16 (torch.float16) since exec_6 (bf16 before; the exec_5 smoke values are superseded).
- json_kv prompts: fitted to 16,384 - 40 tokens since exec_6 (exec_5's were 16,835-17,363).
- Llama ThinK V pruning: supported by the packed path, so no setting is recorded as missing.
- Inputs (llama.pt / qwen3.pt) are read from /SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/
  results/inputs (outside the project, > 50 MB); tf5 code is the experiment's own copy
  /SSD/actquant_rloop/E-0051/nas/actquant/search_tf5 (identical model/, quant/, utils/, evaluator.py to
  /SSD/actquant_rloop/work/search_tf5, which lacks save/awq_table needed by Qwen3's AWQ table).

## Problems / what a fix round needs
- **Fixed (exec_9), launch_3.md issue 1, J update path:** J now uses 4 stride-128 chunks in both modes (the project's
  eval_loss). Fact for the PI: on this path packed and fake J are bit-identical in the smoke (both attend with sdpa;
  packed over its dequantised codes; the smoke's logits are bit-identical, i.e. the dequantised cache equals the fake's
  here), so the J
  criteria (c1, c2) test packing / unpacking of the cache, not the packed decode kernel; the kernel enters the verdict
  only through json / niah (c3) and sanity's decode1 logits.
- **Fixed (exec_9), launch_3.md issues 2-4** and five other unguarded None / NaN paths in finalize.py (list in
  results/smoke/smoke.md exec_9).
- **Superseded by exec_9 — Resolved by the PI (exec_7 brief), J positions:** the project's J definition wins: stride 128 is the 128-token chunk
  size, ALL 512 last positions are scored. run51.py's stride-128 position selection (exec_6) is reverted; the registered
  J value is the all-512 mean. Remaining difference, unchanged: packed decode is single-query (`assert t == 1`,
  packed_ext.py decode_forward), so the 512 answer tokens are fed one at a time in both modes, not in 4 chunks of 128
  as search_tf5 utils/eval.py eval_loss does; the scored positions are the same.
- **Resolved by the PI (exec_7 brief), score.py:** no predictions block — E-0051 is an engineering experiment; its
  acceptance is results/acceptance.json from finalize.py (as E-0048). score.py's verdict "none" is expected; no change.
- **Fixed (exec_8), launch_2.md issues 1-3:** NaN mean J -> c1 unevaluable + c4 fail naming the configuration
  (acceptance.json still written); zero / undefined fake J -> listed c2 failure; nonfinite sanity values -> c4. Known
  answers K7-K9 pass. Open: run51.py's new sanity fields are untested on GPU (additive code; an exception there would
  be caught per phase and fail c4 visibly, not silently).
- (exec_5) jobs.jsonl: the launch / submitted lines of E-0051-smoke2-* carry host 5db169831d83 (hard-coded in the old job.sh);
  the container is now 163f1ef530de — a correction "note" line was appended; job.sh now records `hostname -s`.

## Calls
- 2026-12-09 exec_1 / exec_2: inputs prepared on gs15 (Slurm CPU partitions drained); code written; first CPU unit
  test failed on a V unpack bug (fixed); exec_2 stopped by the PI to add D-038.
- 2026-12-09 exec_3: HQQ-layout 3-bit pack / unpack for K and V and the packed3 decode kernels; CPU unit test
  E-0051-unit3-cpu. Files: code/csrc/packed3.cu, code/packed3.py, code/hqq_bitpack_ref.py, code/unit51.py,
  code/gpu_queue.sh (new); code/packed_ext.py (changed); results/smoke/smoke.md, report.md, jobs.jsonl.
- 2026-12-09 exec_4: GPU unit test E-0051-unit4-gpu (all checks passed, rc 1 on writing the JSON), E-0051-unit5-gpu
  (rc 0, PASS A-D); Qwen3 / Llama smokes failed at start (inputs missing at the new path); killed by the container
  recreation. Files: code/job.sh (new), code/packed_ext.py, code/run51.py, code/unit51.py (changed).
- 2026-12-09 exec_5: marked E-0051-smoke-qwen3 / -llama abandoned; located the inputs outside the project; fixed
  job.sh paths and host; E-0051-smoke2-* (rc 0, but outputs written under search_tf5 because run51.py chdirs before
  writing a relative --out; deleted); fixed run51.py (absolute --out / --inputs); E-0051-smoke3-* rc 0; finalize.py +
  score.py on the smoke; known-answer contrast; launch.sh / finalize.sh. Files: code/run51.py, code/job.sh (changed);
  code/launch.sh, code/finalize.sh, code/known_answer.py, results/inputs/POINTER.md, results/smoke/{smoke.md,
  per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md, finalize.done, finalize_out.txt,
  score_out.txt, known_answer.txt, raw/E-0051-smoke3-*}, results/logs/E-0051-smoke{2,3}-*.log (new); report.md,
  jobs.jsonl. Nothing outside experiments/E-0051 changed except the deletion below.

- 2026-12-09 exec_6: fix round on launch_1.md issues 1-6. FP16 reference + stride-128 selection + length asserts
  (run51.py); json_kv fitted to 16K, /NAS paths fixed, --json_only (prep_inputs.py; inputs rebuilt outside the project);
  expected-id completeness, tie-aware c1, acceptance rows for score.py (finalize.py); finalize.sh arguments; K0-K6
  contrast incl. score.py on a scratch copy (known_answer.py). Re-ran E-0051-unit6-gpu (gpu0), E-0051-smoke4-qwen3
  (gpu0), E-0051-smoke4-llama (gpu1), all rc 0. Files: code/run51.py, code/prep_inputs.py, code/finalize.py,
  code/finalize.sh, code/known_answer.py (changed); results/inputs/manifest.json, results/smoke/{smoke.md,
  per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md, finalize.done, finalize_out.txt,
  score_out.txt, known_answer.txt, unit51_cuda.json, raw/E-0051-smoke4-*} (rewritten / new),
  results/logs/E-0051-{unit6-gpu,smoke4-qwen3,smoke4-llama,prep-json16k}.log (new); report.md, jobs.jsonl. Outside
  the project: /SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/results/inputs/{llama.pt, qwen3.pt,
  manifest.json} (json part rebuilt). Nothing else outside experiments/E-0051 changed.

- 2026-12-09 exec_7: J reverted to all 512 positions (run51.py); finalize.py INFO merge across runs of one
  configuration; known_answer.py J mutations on the smoke5 rows. Ran E-0051-smoke5-qwen3 (gpu0) / E-0051-smoke5-llama
  (gpu1) --phases j, rc 0; finalize.py, score.py, known_answer.py on the smoke. Files: code/run51.py, code/finalize.py,
  code/known_answer.py (changed); results/smoke/{smoke.md, per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json,
  breakdown.md, finalize.done, finalize_out.txt, score_out.txt, known_answer.txt} (rewritten),
  results/smoke/raw/E-0051-smoke5-* (new), results/smoke/raw/E-0051-smoke4-*/*/rows.jsonl (J rows removed),
  results/logs/E-0051-smoke5-{qwen3,llama}.log (new); report.md, jobs.jsonl. Nothing outside experiments/E-0051 changed.

- 2026-12-09 exec_8: fix round on launch_2.md issues 1-3 (NaN / undefined values): finalize.py (c1 unevaluable +
  c4 on nonfinite mean J; c2 finite ratio for every expected configuration x corpus; c4 reads sanity and row nonfinite
  values), run51.py phase_sanity (nonfinite list), known_answer.py (K7-K9). No GPU job. finalize.py, score.py,
  known_answer.py on the smoke. Files: code/finalize.py, code/run51.py, code/known_answer.py (changed);
  results/smoke/{smoke.md, per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md, finalize.done,
  finalize_out.txt, score_out.txt, known_answer.txt} (rewritten); report.md. Nothing outside experiments/E-0051 changed.

- 2026-12-09 exec_9: fix round on launch_3.md issues 1-4. run51.py mode_logits = prefill + 4 stride-128 chunks;
  packed_ext.py PackedCacheX.update / _update_stride (new methods); finalize.py (sanity merge, strict JSON via jclean /
  allow_nan=False, zero common items -> undefined + incomplete, fv() / fnum() guards, finite rel_diff, finite CI in c3
  separation); known_answer.py (K9 exact record shape, K10, strict-JSON check, LJ = smoke7); job.sh
  PYTHONDONTWRITEBYTECODE=1. Ran E-0051-smoke6-llama / -qwen3 (gpu1, rc 0; outputs deleted, re-run after the job.sh
  change) and E-0051-smoke7-llama / -qwen3 (gpu1, rc 0); finalize.py, score.py, known_answer.py on the smoke. Files:
  code/run51.py, code/packed_ext.py, code/finalize.py, code/known_answer.py, code/job.sh (changed);
  results/smoke/{smoke.md, per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md, finalize.done,
  finalize_out.txt, score_out.txt, known_answer.txt} (rewritten), results/smoke/raw/E-0051-smoke7-* and
  results/logs/E-0051-smoke{6,7}-{llama,qwen3}.log (new); report.md, jobs.jsonl. Nothing outside experiments/E-0051
  changed. (A concurrent records commit 70fb3a3 by another session included these code edits mid-call.)

## Cleanup
- Deleted (exec_5): /SSD/actquant_rloop/E-0051/nas/actquant/search_tf5/results/ (stray E-0051-smoke2 outputs, < 1 MB);
  results/smoke/raw/E-0051-smoke2-* (empty folders); the known-answer copy in the session scratchpad (the script
  removes it).
- Left on purpose: /SSD/actquant_rloop/E-0051 (3.0 GB: inputs llama.pt / qwen3.pt, the tf5 copy with the AWQ table,
  JIT kernel builds in build/, HF cache in hf/) — the full run needs it; delete when E-0051 closes.
  (exec_6: results/smoke/raw/E-0051-smoke3-* deleted, superseded by smoke4.) code/unit_cpu.py, cpu_gs15.sh,
  prep_gs15.sh, gpu_queue.sh (superseded, cited by earlier jobs.jsonl lines). No process of this call is running.
- Deleted (exec_6): results/smoke/raw/E-0051-smoke3-* (264 KB, superseded by smoke4 on the fixed code);
  code/__pycache__ (144 KB, bytecode written at import); the known-answer scratch copies (the script removes them); two
  scratchpad notes. Left on purpose: results/smoke/raw/E-0051-smoke4-* (cited by smoke.md and finalize.done);
  /SSD/actquant_rloop/E-0051 (inputs, tf5 copy, kernel builds; the full run needs it). No process of this call is running.
- Deleted (exec_7): results/smoke/raw/E-0051-smoke4-*/*/j_{gov,wiki}.npz (6 files, ~96 KB) and the 12 J rows in
  their rows.jsonl (superseded by smoke5's all-512 J); code/__pycache__; the known-answer scratch copy and a breakdown
  copy in the session scratchpad. Left on purpose: results/smoke/raw/E-0051-smoke4-* (sanity / json / niah rows, cited by
  finalize.done) and -smoke5-* (J); /SSD/actquant_rloop/E-0051 (the full run needs it). No process of this call is
  running.
- Deleted (exec_8): code/__pycache__ (88 KB, from the syntax check); the known-answer scratch copies and output copy
  in the session scratchpad. Left on purpose: everything listed above for the full run. No process of this call is
  running.
- Deleted (exec_9): results/smoke/raw/E-0051-smoke5-* (144 KB with the smoke6 raw, superseded by smoke7's stride J);
  results/smoke/raw/E-0051-smoke6-* (same code as smoke7, rerun for a stable hash); code/__pycache__; the scratchpad
  finalize test output and known-answer copies. Left on purpose: results/smoke/raw/E-0051-smoke4-* (sanity / json /
  niah) and -smoke7-* (J), cited by finalize.done; logs of smoke5 / smoke6 (cited by jobs.jsonl);
  /SSD/actquant_rloop/E-0051 (the full run needs it). No process of this call is running (the four job shells are
  exited; defunct entries only).
