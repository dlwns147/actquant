status: running      # exec_6 fix round in progress (launch_1 issues)        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0051

Pre-launch hand-over. Code hash `b3d4bb7b125b34ff67855b1ebe3a932cc47bcaa66e5fbd29b9feab07e1122fe4`
(`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0051). Smoke passed on this code (details:
results/smoke/smoke.md). Full run: `bash code/launch.sh` (not launched), then `bash code/finalize.sh`.

## Milestones
- [x] code written: run51.py, prep_inputs.py, finalize.py, packed_ext.py (exec_2); csrc/packed3.cu, packed3.py,
      hqq_bitpack_ref.py, unit51.py (exec_3, D-038); job.sh (exec_4); launch.sh, finalize.sh, known_answer.py (exec_5)
- [x] inputs prepared (E-0051-prep-gs15, rc 0): llama.pt / qwen3.pt (110 MB, outside the project:
      results/inputs/POINTER.md), cfgs.json (8 Qwen3 + 12 Llama configurations), manifest.json
- [x] sanity test: unit51.py on GPU (E-0051-unit5-gpu, rc 0): A-D pass (HQQ 3-bit pack bit-identical, codes /
      dequant == fake for 2/3/4 bit, whole cache bit-identical incl. ThinK + Hadamard, qk3 / pv3 kernels rel <= 7e-7)
- [x] smoke through the production scorer (E-0051-smoke3-qwen3 / -llama, rc 0): finalize.py acceptance all true;
      score.py run (no win / kill rows: the prereg has no predictions block, see Problems); known-answer contrast PASS
- [ ] full run launched (by the PI after the check: `bash code/launch.sh`)
- [ ] done

## Smoke result (results/smoke/)
score.py output (`python scripts/score.py experiments/E-0051 --results results/smoke`): verdict "none", lock_ok true,
problems ["no ```predictions block with rows in prereg.md"], checks []. The acceptance (prereg's 4 rows per model)
is computed by finalize.py -> results/smoke/acceptance.json:

| model | c1 rank gov | c1 rank wiki | c2 \|rel J\| <= 2% (worst) | c3 json | c3 niah | c4 no error / NaN |
|---|---|---|---|---|---|---|
| qwen3 (1 cfg) | pass (1 cfg) | pass (1 cfg) | pass (0.07%) | pass | pass | pass |
| llama (2 cfgs) | pass (tau 1.0) | pass (tau 1.0) | pass (0.89%, b2_g128_t1 gov) | pass | pass | pass |

Known-answer contrast (results/smoke/known_answer.txt): packed J x 1.05 -> rel_diff +0.0500 on both corpora and c2
fails; one json item 1 -> 0 at n = 2 -> diff_pp -50.0 and c3 fails; packed J reordered -> tau_b -1, c1 fails. PASS.

## Launch plan (code/launch.sh)
3 detached shards, one gs15 GPU each, chosen at launch among GPUs with no process and < 1 GB used (brief: at most 3;
the script exits without launching if fewer than 3 are free): E-0051-full-qwen3 (8 configurations),
E-0051-full-llama-a (b2_*, b3_g32_*: 6), E-0051-full-llama-b (b3_g128_*, b4_*: 6). Full item counts (run51.py
defaults: gov 16 x 8K, wiki 32 x 2K, json_kv 200 x ~16.9K, niah 100 x 32,752), both modes per configuration.
Each shard writes results/full/<run_id>/ and its jobs.jsonl lines via code/job.sh.
Time estimate from the smoke (per item and mode: J window 13-22 s at batch 1, json 2.5-3 s, niah 3-3.5 s): 35-50 min
per configuration -> 12-17 GPU-h in all (budget 20); wall time ~5-7 h (Qwen3 shard), ~3.5-5 h (Llama shards).
finalize.sh: finalize.py --raw results/full --out results --expect_cfgs 20 (writes results/finalize.done with the
run ids only when all 20 configurations are present).

## Breakdown and outputs (smoke only, 1 gov / 1 wiki / 2 json / 2 niah per configuration)
| model | configuration | metric (ctx) | n | fake | packed | packed - fake | rel / 95% CI (pp) | diverged items | s fake / packed | peak GiB f / p |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | b2_g128_t1 | jsd_gov (8192) | 1 | 0.03315 | 0.03344 | +0.00029 | +0.89% | 1 | 13 / 15 | 32.0 / 31.2 |
| llama | b2_g128_t1 | jsd_wt2 (2048) | 1 | 0.03297 | 0.03315 | +0.00018 | +0.54% | 1 | 13 / 15 | 30.6 / 30.4 |
| llama | b2_g128_t1 | json_exact (16384) | 2 | 0.50000 | 0.50000 | +0.00000 | [+0.0, +0.0] | 1 | 5 / 5 | 34.0 / 32.2 |
| llama | b2_g128_t1 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 1 | 6 / 6 | 37.6 / 34.1 |
| llama | b3_g32_t1 | jsd_gov (8192) | 1 | 0.00653 | 0.00653 | -0.00001 | -0.10% | 1 | 13 / 16 | 32.0 / 31.3 |
| llama | b3_g32_t1 | jsd_wt2 (2048) | 1 | 0.00529 | 0.00529 | +0.00000 | +0.04% | 1 | 13 / 16 | 30.6 / 30.4 |
| llama | b3_g32_t1 | json_exact (16384) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 5 / 5 | 34.0 / 32.4 |
| llama | b3_g32_t1 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 6 / 6 | 37.6 / 34.6 |
| qwen3 | s0le6 | jsd_gov (8192) | 1 | 0.04051 | 0.04049 | -0.00002 | -0.06% | 1 | 19 / 22 | 45.6 / 44.7 |
| qwen3 | s0le6 | jsd_wt2 (2048) | 1 | 0.05840 | 0.05836 | -0.00004 | -0.07% | 1 | 18 / 22 | 44.2 / 44.0 |
| qwen3 | s0le6 | json_exact (16384) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 5 / 6 | 47.5 / 45.6 |
| qwen3 | s0le6 | niah_exact (32768) | 2 | 1.00000 | 1.00000 | +0.00000 | [+0.0, +0.0] | 0 | 7 / 7 | 51.2 / 47.6 |

Outputs counted (results/smoke/outputs.jsonl, 18 item pairs): J windows: fake and packed top-1 differ on 6-10 of 512
scored tokens per window (first divergence at step 6-162; fake top-1/top-2 margin at the divergence 0.0-0.19 logits,
i.e. near ties); per-token JSD max abs difference 0.008-0.084. Generation: 12 items, exact match identical in all 12
pairs; 2 pairs diverge in text (both llama/b2_g128_t1), 10 are token-identical. Failure type seen: 1 wrong value
(llama/b2_g128_t1 json_001, in both modes). Packed decode is 15-23% slower per J window and uses 0.2-3.6 GiB less peak.

Examples (quoted from outputs.jsonl):
- Same result, identical tokens — qwen3/s0le6 json_000, answer `b3e9af49-6a53-5b02-a8e4-367b073957b7`: fake and
  packed both `b3e9af49-6a53-5b02-a8e4-367b073957b7".\nOkay, let me try` (exact 1); chosen-token margins
  fake [8.0, 14.12, 18.5], packed [8.0, 14.25, 18.5].
- Same wrong value in both modes, text diverges later — llama/b2_g128_t1 json_001, answer
  `b265e6ac-5765-8cb1-11b3-ea26807b60c4`: both modes `b265e6ac-5765-8cb1-11f6-ae7d3e5f9e4"` (exact 0); first divergence
  at step 37 (after the value), top-2 logits at the divergence fake [22.5 (id 12435), 22.375 (id 512)], packed
  [22.5 (id 512), 22.5 (id 12435)] — a near tie swapped.
- Same correct value, continuation diverges — llama/b2_g128_t1 niah_001, answer 8259640: fake `8259640.\n\nWhat is the
  name of the tower…`, packed `8259640. However, this number is not mentioned…` (both exact 1); divergence at step 3,
  fake top-2 logits 16.375 / 16.375 (tie), packed 16.375 / 16.25.
No item where one mode is right and the other wrong occurred in the smoke.

## Deviations from the prereg
- 3-bit packing: HQQ pack_3bit_32 layout along the head dim (D-038), 3.25 bits / code at D = 128 (not 3.0); same
  codes and dequantised values as fake (checked bit for bit). Allowed by the prereg ("or a new implementation").
- Llama ThinK V pruning: supported by the packed path, so no setting is recorded as missing.
- Inputs (llama.pt / qwen3.pt) are read from /SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/
  results/inputs (outside the project, > 50 MB); tf5 code is the experiment's own copy
  /SSD/actquant_rloop/E-0051/nas/actquant/search_tf5 (identical model/, quant/, utils/, evaluator.py to
  /SSD/actquant_rloop/work/search_tf5, which lacks save/awq_table needed by Qwen3's AWQ table).

## Problems / what a fix round needs
- score.py cannot evaluate this prereg: it has no ```predictions block, so there are no win / kill rows
  (problem "no ```predictions block with rows in prereg.md"). The acceptance is finalize.py's acceptance.json.
  If the PI wants score.py to judge, the prereg needs a revision with a predictions block (the executor may not edit it).
- jobs.jsonl: the launch / submitted lines of E-0051-smoke2-* carry host 5db169831d83 (hard-coded in the old job.sh);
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

## Cleanup
- Deleted (exec_5): /SSD/actquant_rloop/E-0051/nas/actquant/search_tf5/results/ (stray E-0051-smoke2 outputs, < 1 MB);
  results/smoke/raw/E-0051-smoke2-* (empty folders); the known-answer copy in the session scratchpad (the script
  removes it).
- Left on purpose: /SSD/actquant_rloop/E-0051 (3.0 GB: inputs llama.pt / qwen3.pt, the tf5 copy with the AWQ table,
  JIT kernel builds in build/, HF cache in hf/) — the full run needs it; delete when E-0051 closes.
  results/smoke/raw/E-0051-smoke3-* (264 KB; cited by smoke.md and finalize.done). code/unit_cpu.py, cpu_gs15.sh,
  prep_gs15.sh, gpu_queue.sh (superseded, cited by earlier jobs.jsonl lines). No process of this call is running.
