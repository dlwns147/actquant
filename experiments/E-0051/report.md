status: ready        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0051

Pre-launch hand-over after the exec_6 fix round (launch_1.md: ok_to_launch false, 6 issues). Code hash
`aa401c4685ab19b7ed439486e80b9238dc65634bc839c045371f465c9923c675` (`find code -type f | sort | xargs sha256sum |
sha256sum` in experiments/E-0051). Unit test and smoke re-run on this code (results/smoke/smoke.md); known-answer
contrast PASS. Full run: `bash code/launch.sh` (not launched), then `bash code/finalize.sh`.
**Read Problems first**: the brief's stride-128 position selection is not the project's J protocol, and with it c2 already
fails on the smoke (the all-512 J passes).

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
- [ ] full run launched (by the PI after the check: `bash code/launch.sh`)
- [ ] done

## Smoke result (results/smoke/)
score.py output (`python scripts/score.py experiments/E-0051 --results results/smoke`): verdict "none", lock_ok true,
problems ["no ```predictions block with rows in prereg.md"], checks [] (see Problems). finalize.py's acceptance
(results/smoke/acceptance.json; the same values are the 24 "acceptance" rows of per_unit.jsonl):

| model | c0 complete | c1 rank gov | c1 rank wiki | c2 \|rel J\| <= 2% (stride-128 positions) | c2 on all 512 positions (reported only) | c3 json | c3 niah | c4 no error / NaN |
|---|---|---|---|---|---|---|---|---|
| qwen3 (1 cfg) | pass | pass | pass | **fail**: s0le6 gov +2.83% (wiki +0.98%) | gov -0.07%, wiki -0.10% | pass | pass | pass |
| llama (2 cfgs) | pass | pass (tau 1.0) | pass (tau 1.0) | **fail**: b2_g128_t1 wiki +7.93%, b3_g32_t1 wiki -3.29% (gov +0.84%, +0.04%) | max \|.\| 0.94% (b2_g128_t1 gov) | pass | pass | pass |

n = 1 window per corpus in the smoke. The 4-position J: position 0 is the prefill logit (identical in both modes), so
the per-window value moves with 3 tokens; e.g. llama/b2_g128_t1 wiki_00 per-position JSD fake [1.8e-5, 0.0124, 0.0802,
0.0130] vs packed [1.8e-5, 0.0127, 0.0872, 0.0141].

Known-answer contrast (results/smoke/known_answer.txt, all PASS): K1 packed J x 1.05 -> rel_diff +0.0500, c2 fails;
K2 one json item 1 -> 0 at n = 2 -> diff_pp -50.0, c3 fails; K3 reordered J -> tau_b -1, c1 fails; K4 one missing
packed row -> llama incomplete, every llama criterion fails, no finalize.done; K5 tie in fake broken by packed -> c1
fails (argsort identity would have passed); K6 packed := fake -> all pass and score.py (scratch copy with a predictions
block) gives promote; K1-K3 through score.py -> hold, the llama breakdown names c1_rank and c2_rel_J.

## Launch plan (code/launch.sh, unchanged)
3 detached shards, one gs15 GPU each, chosen at launch among GPUs with no process and < 1 GB used (the script exits
without launching if fewer than 3 are free): E-0051-full-qwen3 (8 configurations), E-0051-full-llama-a (b2_*,
b3_g32_*: 6), E-0051-full-llama-b (b3_g128_*, b4_*: 6). Full item counts (run51.py defaults: gov 16 x 8K, wiki 32 x
2K, json_kv 200 x <= 16,344 + 40, niah 100 x 32,752 + 16), both modes per configuration. Estimate from the smoke: 35-50
min per configuration -> 12-17 GPU-h (budget 20); wall ~5-7 h (Qwen3 shard), ~3.5-5 h (Llama shards).
finalize.sh: finalize.py --cfgs_json results/inputs/cfgs.json --expect 'qwen3=all;llama=all' --n_items
gov=16,wiki=32,json=200,niah=100; results/finalize.done only when every expected configuration has every expected item
in both modes (exit 4 otherwise).

## Breakdown and outputs (smoke only, 1 gov / 1 wiki / 2 json / 2 niah per configuration)
| model | configuration | metric (ctx) | n | fake | packed | packed - fake | rel / 95% CI (pp) | diverged items | s fake / packed | peak GiB f / p |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | b2_g128_t1 | jsd_gov (8192) | 1 | 0.02162 | 0.02180 | +0.00018 | +0.84% | 1 | 13 / 15 | 32.0 / 31.2 |
| llama | b2_g128_t1 | jsd_wt2 (2048) | 1 | 0.02642 | 0.02851 | +0.00209 | +7.93% | 1 | 13 / 15 | 30.6 / 30.4 |
| llama | b2_g128_t1 | json_exact (16384) | 2 | 0.00000 | 0.00000 | +0.00000 | [+0.0, +0.0] | 0 | 5 / 5 | 33.7 / 32.0 |
| llama | b2_g128_t1 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 1 | 6 / 6 | 37.6 / 34.1 |
| llama | b3_g32_t1 | jsd_gov (8192) | 1 | 0.00550 | 0.00550 | +0.00000 | +0.04% | 1 | 14 / 17 | 32.0 / 31.3 |
| llama | b3_g32_t1 | jsd_wt2 (2048) | 1 | 0.00305 | 0.00295 | -0.00010 | -3.29% | 1 | 13 / 16 | 30.6 / 30.4 |
| llama | b3_g32_t1 | json_exact (16384) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 1 | 5 / 5 | 33.7 / 32.3 |
| llama | b3_g32_t1 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 6 / 6 | 37.6 / 34.6 |
| qwen3 | s0le6 | jsd_gov (8192) | 1 | 0.03150 | 0.03239 | +0.00089 | +2.83% | 1 | 19 / 22 | 45.6 / 44.7 |
| qwen3 | s0le6 | jsd_wt2 (2048) | 1 | 0.06443 | 0.06506 | +0.00063 | +0.98% | 1 | 18 / 22 | 44.2 / 44.0 |
| qwen3 | s0le6 | json_exact (16384) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 5 / 6 | 47.3 / 45.5 |
| qwen3 | s0le6 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 7 / 7 | 51.2 / 47.6 |

J rows are the stride-128 positions (4 per window); all-512 means (fake / packed): llama b2_g128_t1 gov 0.03300 / 0.03331,
wiki 0.03297 / 0.03316; b3_g32_t1 gov 0.00641 / 0.00640, wiki 0.00519 / 0.00519; qwen3 s0le6 gov 0.04062 / 0.04059, wiki
0.05825 / 0.05819. FP16 reference logits: 0 non-finite.

Outputs counted (results/smoke/outputs.jsonl, 18 item pairs): J windows: fake and packed top-1 differ on 6-10 of 512
tokens per window (first divergence at step 6-162; fake top-1/top-2 margin there 0.0-0.19 logits, i.e. near ties);
per-token JSD max abs difference 0.007-0.084. Generation: 12 items, exact match identical in all 12 pairs; 2 pairs
diverge in text (llama/b2_g128_t1 niah_001 at step 3, llama/b3_g32_t1 json_001 at step 34, after the value), 10 are
token-identical. Failure type seen: wrong value, in both modes alike (llama/b2_g128_t1 json_000 and json_001: one
wrong UUID group each). With the 16K-fitted prompts llama/b2_g128_t1 json is 0 / 2 in both modes (was 1 / 2 on the
longer exec_5 prompts). Packed decode is 15-23% slower per J window and uses 0.2-3.6 GiB less peak memory.

Examples (quoted from outputs.jsonl):
- Same correct value, identical tokens — qwen3/s0le6 json_000, answer `b3e9af49-6a53-5b02-a8e4-367b073957b7`: fake
  and packed `b3e9af49-6a53-5b02-a8e4-367b073957b7".\nOkay, let me try` (exact 1, no divergence).
- Same wrong value in both modes — llama/b2_g128_t1 json_000, answer `b3e9af49-6a53-5b02-a8e4-367b073957b7`: both
  `b3e9af49-6a6b-5b02-a8e4-367b073957b7"\n\nHere is the Python code to extr…` (exact 0, token-identical).
- Same correct value, continuation diverges — llama/b2_g128_t1 niah_001, answer 8259640: fake `8259640.\n\nWhat is the
  name of the tower building…`, packed `8259640. However, this number is not mentioned in the provided text.` (both
  exact 1); divergence at step 3, top-2 logits fake 16.375 / 16.375 (tie), packed 16.375 / 16.25.
- Divergence after the value — llama/b3_g32_t1 json_001: both `b265e6ac-5765-8cb1-11b3-ea26807b60c4"…` (exact 1),
  first divergence at step 34, top-2 logits fake 22.25 / 22.25 (tie), packed 22.375 / 22.25.
No item where one mode is right and the other wrong occurred in the smoke.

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
- **stride 128 (launch_1 issue 2) — PI decision needed.** The brief (and launch_1.md) read "last 512 tokens, stride
  128" as a selection of stride-128 positions; run51.py now does that (positions 0 / 128 / 256 / 384 of the 512, 4
  tokens per window; 64 gov + 128 wiki tokens per configuration). In the project's own J code (search_tf5
  utils/eval.py eval_loss, lines 507-560: prefill_prompt + last_tokens = 512 + stride = 128) "stride" is the chunk
  size: the prompt is prefilled, the 512 answer tokens are fed through the cache in 4 chunks of 128, and all 512
  positions are scored. That protocol cannot run in packed mode as built: E-0048's / packed_ext.py's packed decode is
  single-query (`assert t == 1`, code/packed_ext.py decode_forward), so run51.py feeds the answer one token at a time in
  both modes and keeps all 512 positions (value_all512, per_unit metric jsd_*_all512). On the smoke the 4-position J
  fails c2 for both models (|rel J| up to 7.93%) while the all-512 J stays within 0.94%. Smallest fixes, for the PI:
  (a) keep the stride selection (as now); (b) make the registered value the all-512 mean (one line in run51.py, rows
  already carry both); (c) implement a multi-query (128-token chunk) packed attention so the project's chunked
  protocol runs in both modes. Decode-only J differs from the project's chunked J in either case.
- score.py cannot evaluate this prereg as written (launch_1 issue 4): its only criteria source is a ```predictions block
  in prereg.md (scripts/score.py rows_of), which this prereg lacks, so it returns verdict "none", checks []. finalize.py
  now writes the registered criteria as per_unit rows (metric "acceptance", group = model, unit = criterion or
  criterion x configuration x corpus / task, value 1 / 0); a prereg revision adding
  ```predictions
  - {role: win, metric: acceptance, group: qwen3, direction: above, threshold: 0.999}
  - {role: win, metric: acceptance, group: llama, direction: above, threshold: 0.999}
  ```
  makes score.py decide exactly the registered criteria (shown on a scratch copy: K6 promote, K1-K4 hold / not met).
  Executors may not edit the prereg; the PI handles it.
- score.py cannot evaluate this prereg: it has no ```predictions block, so there are no win / kill rows
  (problem "no ```predictions block with rows in prereg.md"). The acceptance is finalize.py's acceptance.json.
  If the PI wants score.py to judge, the prereg needs a revision with a predictions block (the executor may not edit it).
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
