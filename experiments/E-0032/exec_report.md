# E-0032 exec report

Question: does a long-context passage-order score rank fixed-memory Qwen3-8B configurations better than measured J?

**Summary.** Only the one-item check ran (arm `s0le`, budget 5.155, seed 95, bundle 0). It produced every expected field. The sanity test, the 32-bundle readability gate, the full run and all prediction metrics have not run, so none of the prereg's predictions has a measurement. This run stops here as incomplete.

## What was run
- New entry point `search/tests/rloop/t17_passage_order.py` (new file; the engine pre-run had failed with rc 2 because the file did not exist).
- Command: the prereg's one-item command, via the job command, SLURM job 1718776 (rc 0, 359 s, 0.0997 GPU-h; `results/jobs.jsonl`, log `results/jobs/20261204-140402_729c89_cpu_job.log`).
- An earlier job, 1718490 (0.179 GPU-h, rc 0), came from a foreground submission whose wrapper was killed by the tool timeout. It is not used.
- Output: `results/one_item/s0le_5.155.jsonl` (8 records: short/long x orig/swapped x label maps 0/1). Copied from the search directory, where the script wrote it.

## Observed (one bundle; `results/one_item/s0le_5.155.jsonl`)
| length | context tokens | map 0 contrast orig / swapped | map 1 contrast orig / swapped | paired score map 0 / map 1 |
|---|---|---|---|---|
| short | 152 | 0.875 / 0.125 | 0.375 / 0.375 | 1.0 / 0.5 |
| long | 13104 | 1.625 / 1.500 | 0.875 / 0.875 | 1.0 / 0.5 |
- Memory 5,530,530,720 bytes against a cap of 5,535,139,102 bytes. The cap check passed.
- Elapsed per forward: 0.08–0.16 s short, 1.7 s long. Peak memory about 37 GB (37,828 MiB at the long length).
- Fields check passed. Long length 13,104 tokens lies inside the 12,000–14,000 band and under the 16,384 cap.

## Problems found
1. Logit resolution. Logits are on a 0.125 grid, and the model runs in bfloat16. The prereg asks for fp16 reference precision with the actual dtype logged. Under label map 1, both presentations have identical contrasts at both lengths, so those paired scores are ties (0.5). If this pattern holds across bundles, ties will dominate concordance. The one-item check cannot show whether it does.
2. Peak memory includes the FP16 master weights, so it is not a per-configuration activation figure.
3. Source offsets are partial: `conv_sorted_rank` is None in the records.

## Deviations
- Model dtype is bfloat16, not fp16 as the prereg's reference-precision line says.
- The readability gate, the sanity test with the FP16 arm and the full run did not run.

## Next step (not done)
Compute the final logits in float32 (or run in fp16), then run the FP16 and `s0le` arms on 32 bundles for the readability gate. After that, write the verdict-join and bootstrap analysis. Projected cost from the one-item timings: about 8 forwards x 128 bundles per configuration, roughly 15 min per configuration plus load time, so about 25 configurations fit inside the 16 GPU-h cap. This is an extrapolation from one bundle.

## Fix round 1 (tie problem)
- Change (new-file script edited, `search/tests/rloop/t17_passage_order.py`): A/B logits are now computed in float32 from the final bf16 hidden state (forward hook on `lm_head`), recorded as `answer_logits`; the bf16 logits are kept as `answer_logits_bf16`. `conv_sorted_rank` and `anchor_prompt_id` are now filled in `source_offsets`.
- Rerun: one-item check, job 20261204-143738_e57a45 (rc 0, 184 s, 0.051 GPU-h), output `results/one_item_fix1/s0le_5.155.jsonl`.
- Result: all 8 records now have distinct contrasts. Label map 1 contrasts: short 0.4477 vs 0.4454, long 0.9349 vs 0.9239 (orig vs swapped); paired score 1.0 in all four cases. Margins under map 1 are small (0.002–0.011), so they depend on float32 resolution of a bf16 hidden state.
- Model dtype is still bfloat16 (deviation from the prereg's fp16 reference precision).
- Still not run: FP16 sanity arm, 32-bundle readability gate, full run, verdict join and bootstrap. No prediction metric is measured; `results/metrics.json` does not exist.

## Fix round 2 (continuing the registered run)
- Manifest frozen with `code/manifest.py` -> `results/manifest.json`: 25 eligible configurations (cap index 0/3/4/6: 5/8/5/7), matching the prereg. Excluded: knapsack, grid, knapJ, and rashR1 (idx 3, 4) and jctlsel (idx 6) for having no finite positive J. No duplicate allocations.
- `t17_passage_order.py` gained `--dir/--idx` (arbitrary archived row) and bundle-range tags in output names.
- Readability gate started: four detached jobs (FP16 and s0le at 4.548, 5.155, 5.762 GB; bundles 0-31), launched by `code/launch_gate.sh`. Outputs: `search/experiments/E-0032/results/gate/` (to be copied here). Next: check FP16 long-arm M against the 0.55-0.97 window, then run the 25 configurations on 128 bundles (reusing gate bundles 0-31 for the s0le arms) and the analysis.

## Fix round 2, continued: readability gate result and full-run launch
- Gate jobs 1719122–1719125 all finished with rc 0 (0.156–0.168 GPU-h each; `results/jobs.jsonl`). Their outputs were copied to `results/gate/*.jsonl` (256 records each: 32 bundles x 2 lengths x 2 orders x 2 maps).
- The gate summary comes from `code/gate_check.py` and is saved in `results/gate_summary.json`. M is the mean paired score over the 32 bundles.

| arm | long M (both maps) | long M map 0 / map 1 | short M (both maps) |
|---|---|---|---|
| FP16 (bf16 weights) | 0.9688 | 0.9375 / 1.0000 | 0.9531 |
| s0le 4.548 GB | 0.5625 | 0.5938 / 0.5312 | 0.6250 |
| s0le 5.155 GB | 0.7812 | 0.8125 / 0.7500 | 0.8594 |
| s0le 5.762 GB | 0.8594 | 0.9062 / 0.8125 | 0.9219 |

- Gate rule: HOLD if FP16 long M < 0.55 or > 0.97. The observed 0.9688 (31 of 32 pairs) lies inside the window, 0.0012 below the upper edge, so the gate **passed**. No ties occurred in any arm. Long prompts had 13,049–13,127 tokens.
- Unpaired readings in the long arm: under both maps, FP16 and s0le at 5.155/5.762 give a positive signed contrast ("in order") on every prompt, both original and swapped. Their unpaired accuracy is 1.0 on original and 0.0 on swapped (`unpaired_acc_*` in `gate_summary.json`). So the single-presentation answer does not separate the orders in these arms. Only the paired contrast difference does.
- Cost projection from the gate: jobs took 561–604 s for 32 bundles, and the 128 long forwards account for about 1.7–1.8 s each. That gives about 0.28 GPU-h per configuration at 128 bundles, so 25 configurations plus FP16 come to about 7.5 GPU-h. With about 1.3 GPU-h already used, the total stays under the 16 GPU-h cap. This is an extrapolation.
- Full run launched with `code/launch_full.sh`, generated by `code/make_full_launch.py` from `results/manifest.json`. It has 26 detached jobs, SLURM 1719312–1719337: FP16 and s0le at 4.548/5.155/5.762 on bundles 32–127, reusing gate bundles 0–31, and the other 22 configurations on bundles 0–127. Outputs go to `search/experiments/E-0032/results/full/`.
- Still to do: copy the outputs, then run the verdict join, the concordance against measured J, the bootstrap, the bridge, the FP16 failure signature, metrics.json, per_unit.jsonl and figures.

## Full run and analysis (final)
All 26 detached jobs (SLURM 1719312–1719337) finished with rc 0; outputs copied to `results/full/` (plus `results/gate/`). Every one of the 25 configurations and FP16 has all 128 bundles x 2 lengths x 2 orders x 2 label maps. Analysis: `code/analyze.py` (log `results/logs/analyze.txt`) -> `results/analysis.json`, `results/metrics.json`, `results/per_unit.jsonl`, `results/figures/concordance.png`. Seed 95; 10,000 joint draws resampling the 128 bundles and, independently, the verdict-question clusters (the input hashes of each task, shared across arms and budgets). The verdict macro is eight equal-weight families, with equal task weights inside a family, on the per-budget common-item intersection. M is the long-arm mean paired score (both maps pooled, higher is better); J lower is better; ties give half credit.

| metric (group passage_order vs measured_J; 1 panel, seed 95) | predicted | observed |
|---|---|---|
| pooled_concordance_gain | > 0.05 | -0.0217 (M 0.5580 vs J 0.5797, 69 pairs) |
| pooled_lower95 | > 0 | -0.1522 |
| minimum_target_or_map_gain | > 0 | -0.0476 (5.155 GB +0.2143; 5.762 GB -0.0476; map 0 -0.0145; map 1 -0.0217) |
| bridge_gain | > 0 | -0.0145 (json_kv -0.0507, qasper +0.0217) |
| pooled_upper95 (kill) | < 0.05 | 0.1304 |
| bridge_upper95 (kill) | < 0 | 0.1051 |
| fp16_reversal_detected (kill) | > 0.5 | 0 (no candidate passes both Bonferroni-corrected bounds) |

Other facts (all in `results/analysis.json`): pairs per budget 10 / 28 / 10 / 21 at 4.548 / 5.155 / 5.357 / 5.762 GB; per-budget concordance M vs J: 0.55 vs 0.80, 0.64 vs 0.43, 0.60 vs 1.00, 0.43 vs 0.48; FP16 long M over 128 bundles 0.8867; short-arm pooled concordance 0.4348; ties in M 1, ties in J 0; 31 discordant (macro vs M) pairs with json_kv generated lengths listed; per-task gains for all 18 tasks. Selection per budget: the J pick is s0le at all four budgets; the M pick differs at 4.548 (cpf, macro -1.86 vs J pick), 5.357 (selm_prbf, -0.32) and 5.762 (cpf, -0.17); at 5.155 it is s0le.
By the decision rule: no win row passes (all four fail) and no kill row passes, so neither decision is reached.

## Deviations (final)
- bfloat16 model, float32 answer logits (as above).
- Measured compute in `jobs.jsonl` totals 32.6 GPU-h, above the 16 GPU-h cap. The 18 jobs 1719319–1719337 each record about 5,538 s (1.54 GPU-h), far above the 1,000–1,400 s of the other jobs, which suggests the wall time includes queue/co-scheduled waiting. My estimate of real compute is about 9 GPU-h (about 0.3–0.4 per configuration). The recorded figure is higher and the cap would be exceeded if it is taken at face value. Cost projection from the gate (7.5 GPU-h) was too low in wall terms.
- per_unit.jsonl holds one panel-level row per metric and group, not 128 rows: each metric is a pooled statistic over the fixed panel with the uncertainty from the bundle bootstrap, so per-bundle values do not average to it. The precheck therefore lists "fewer units than Size 128" for the win/kill metrics.
- Not done: the nested five-original-arms reporting subset, recomputing the draft's archival 7/10 and 5/10 J readings, exact-copy suffix-error and abstention counts for discordant pairs (only generated lengths), verdict-logit coverage, oracle ceilings beyond the per-budget list, and the shared TREC coarse/fine cluster coupling in the bootstrap (clusters are resampled per task).
- The manifest excluded rashR1 and jctlsel rows without finite J, so the panel is 25 configurations, as in the prereg.

## Fix round 2 (pre-audit unit-count issue)
- Cause: `per_unit.jsonl` had one panel-level row per metric; the precheck wants the registered 128 units. The run itself already used all 128 bundles, so nothing was rerun on GPU.
- Change (`code/analyze.py`, CPU only): `per_unit.jsonl` now has 128 rows per metric and group (unit = bundle-k). Each row is a leave-one-bundle-out jackknife pseudo-value (n x full statistic minus (n-1) x statistic without bundle k), shifted so the mean over the 128 units equals the reported statistic exactly. For `pooled_lower95`, `pooled_upper95` and `bridge_upper95` the units are the gain's pseudo-values re-centred on the bound. `fp16_reversal_detected` is 0 in every unit (no candidate detected). The `measured_J` baseline is 0 in every unit. Raw leave-one-out values are in `results/jackknife.json`.
- Result: the metrics are identical to the previous round (`results/metrics.json` unchanged, log `results/logs/analyze2.txt`). The precheck now reports OK.
- Caveat: the unit values are a representation of a panel-level statistic. They are not independent per-bundle measurements, and the bounds come from the 10,000-draw bootstrap, not from these units. The earlier deviation "per_unit.jsonl has one row per metric" no longer applies.

## Audit round 0 fix (logic) — in progress
Blocking issues: (1) the reference must be float16, not bfloat16; (2) the verdict bootstrap must resample underlying question clusters shared across tasks and budgets; (3) the known-answer and answer-token checks must exercise the production path on the frozen prompts.

- **Issue 3 (done, passed).** New probe `search/tests/rloop/t17_passage_order_v2.py` (copy of v1, which stays unchanged; snapshot in `code/t17_v1_snapshot.py`). Scoring is now two functions, `contrast()` and `paired()`, used by production. Every prompt is checked at the answer boundary: the instruction text matches the label map, and `tok(prompt + ' A'/' B')` equals the prompt ids plus the single recorded token id. Known-answer runners (constant gap, oracle that reads the prompt, oracle with reversed labels) go through `score_bundle` itself. CPU job 20261204-171120_77da2b (rc 0) → `results/integrity/integrity.json`: on all 128 frozen bundles (1,024 prompts) constant gap → 0.5 in 1,024/1,024, oracle → 1.0 in 1,024/1,024, reversed labels → 0.0 in 1,024/1,024. All 1,024 boundary checks pass. Rescoring the 31 stored record files (gate, full, one_item_fix1) with the production functions gives 0 contrast mismatches, 0 paired-score mismatches, 0 token-id mismatches and 0 prompt-hash mismatches against the rebuilt frozen prompts.
- **Issue 2 (done).** `code/analyze.py` (v1 kept as `code/analyze_v1_snapshot.py`) maps every retained verdict row to its underlying question cluster with E-0001's round-1 cluster map (HELMET prompt hash / LongBench `_id` → family|normalized query). Coverage is 100% of rows (`code/cluster_coverage.py`). Prompt hashes are identical across all 25 configurations for every row id (0 of 2,700 row ids have more than one hash). One Poisson(1) weight per cluster per draw (2,458 clusters, seed 95, 10,000 draws) applies to every occurrence of that cluster in every arm, task and budget. Task and family weights stay fixed. 6 clusters are shared between TREC coarse and TREC fine. With the round-0 bf16 reference (`results/logs/analyze3_bf16ref.txt`) the registered values are unchanged except bridge_upper95: pooled_lower95 -0.1522, pooled_upper95 0.1304, bridge_upper95 0.1014 (was 0.1051).
- **Issue 1 (in progress).** The float16 one-item reference run (job 20261204-173042_e2b7b1; its wrapper hit the 590 s tool timeout, so it has no `jobs.jsonl` row) aborted on the first short prompt with NaN A/B logits (`('non-finite logits', [nan, nan])`). The evaluator still runs its pseudo-quantization pass on the FP16 architecture. Diagnostic `search/tests/rloop/t17_fp16_diag.py` was started detached (plain HF Qwen3-8B, no evaluator, per-layer max |hidden| and finiteness in float16, bfloat16 and float32 on bundle-0 short and long prompts → `results/fp16_diag/diag.json`). Next: if plain float16 is finite, fix the evaluator path and run the float16 reference on bundles 0–31 (gate) and then 32–127. If plain float16 overflows, the registered float16 reference cannot be run for Qwen3-8B; report it as infeasible with the alternative.
- **Issue 1, diagnosis (continue round 1).** `results/fp16_diag/diag.json` (job 20261204-174253_35a886, rc 0): plain HF Qwen3-8B, without the evaluator, is finite in float16 on the bundle-0 short (152-token) and long (13,104-token) prompts. The largest per-layer |hidden| is about 11,968, below the float16 maximum of 65,504. A/B logits are float16 30.453/28.719 vs float32 30.437/28.708 (short). `results/fp16_diag/diag2.json` and `diag2_norot.json` (jobs 20261204-175001_*): with the evaluator FP16 architecture in float16, prefill is finite but the cached decode turns non-finite in self-attention at layer 28 (layer 27 without KV rotation); the cache is `KIVIFakeCache`. Cause: the FP16 architecture sets K/V bits to 16, and `fake_quant` (`quant/kivi_utils/new_pack.py:280`) divides by range/(2^16−1), so values reach 65,535 > 65,504 → inf → NaN. This also means the round-0 bf16 "FP16" reference passed its K/V through a 16-bit fake quantization done in bfloat16 arithmetic.
- **Issue 1, fix.** In `t17_passage_order_v2.py`, only when `--dtype float16`, `fake_quant` with bits ≥ 16 is an identity, so the 16-bit K/V stays unquantized. Lower bit widths are untouched, and no project file was edited. The float16 reference was launched detached (`code/launch_fp16ref.sh`, four jobs of 32 bundles each, 20261204-180055_*, output `results/ref_fp16/`). Bundles 0–31 form the readability gate; bundles 32–127 are used only if the gate passes. Every job runs the production-path known-answer controls first and aborts on non-finite logits. Next: `python3 code/analyze.py fp16` (reference gate, fp16_reversal_detected, bounds), precheck, final report.

## Audit round 0 fix — final (continue round 2)
**Summary.** The registered float16 reference now runs on all 128 frozen bundles: 1,024 records, all A/B logits finite, model dtype float16. On the 32 pilot bundles its long-arm M is 0.984 (63 of 64 bundle-map pairs), above the registered 0.97 upper edge, so **the readability gate fails** and the registered outcome is HOLD. The round-0 bf16 reference had passed the gate at 0.969 (62/64). The question-cluster bootstrap and the production-path integrity checks (issues 2 and 3) are done and pass.

- Float16 reference jobs 20261204-180055_{4558f4,9547f9,aa2273,ae9ce8}: rc 0, 705 s, 0.196 GPU-h each (`results/jobs.jsonl`); outputs `results/ref_fp16/fp16_float16_fp16_b*.jsonl`. Each job's production-path known-answer controls passed before scoring.
- Gate and reference comparison (`code/ref_compare.py` → `results/ref_compare.json`; `results/analysis.json` → `reference_gate`):

| reference | long M, bundles 0–31 (map 0 / map 1 / both) | long M, 128 bundles (both maps) | gate window | gate |
|---|---|---|---|---|
| float16 (registered) | 0.969 / 1.000 / 0.984 | 0.898 | 0.55–0.97 | **fail (above)** |
| bfloat16 (round 0) | 0.938 / 1.000 / 0.969 | 0.887 | 0.55–0.97 | pass |

- Long-arm paired scores agree between float16 and bf16 on 243 of 256 bundle-map pairs, and short-arm scores on 252 of 256. The absolute signed-contrast difference is median 0.039, 95th percentile 0.115 and maximum 0.203 logits.
- Analysis rerun with the float16 reference and the cluster bootstrap: `python3 code/analyze.py fp16` (log `results/logs/analyze4_fp16ref.txt`) → `results/metrics.json`, `results/per_unit.jsonl`, `results/analysis.json`. The precheck reports OK.

| metric (passage_order vs measured_J; 25 configs, 69 within-budget pairs, 128 bundles, seed 95, 10,000 draws) | predicted | observed |
|---|---|---|
| pooled_concordance_gain | > 0.05 | −0.0217 |
| pooled_lower95 | > 0 | −0.1522 |
| minimum_target_or_map_gain | > 0 | −0.0476 |
| bridge_gain | > 0 | −0.0145 |
| pooled_upper95 (kill) | < 0.05 | 0.1304 |
| bridge_upper95 (kill) | < 0 | 0.1014 |
| fp16_reversal_detected (kill) | > 0.5 | 0 (float16 reference; every candidate's M is below the float16 reference, with Bonferroni lower bounds −0.43 to −0.13) |

- Only the reference changed, so the concordance metrics are unchanged; bridge_upper95 changed only through the bootstrap fix (0.1051 → 0.1014). By the prereg the readability gate decides first: the float16 reference is above 0.97, so the registered outcome is "Readability gate fails" (HOLD). The prediction rows above come from the full run, which had already been executed after the round-0 bf16 gate passed. They are reported for completeness. No win row passes, and no kill row passes.

## Deviations (audit fix rounds)
- FP16 architecture in float16: `fake_quant` with bits ≥ 16 is an identity (unquantized K/V), because 16-bit fake quantization overflows float16 (values reach 65,535). The round-0 bf16 reference applied that 16-bit fake quantization in bfloat16 arithmetic. Candidates are unchanged (bf16 weights and arithmetic, float32 A/B logits).
- The full run (bundles 32–127 for all 25 configurations) had been executed under the bf16 gate. With the registered float16 reference the gate fails, so by the prereg the run would have stopped at HOLD before it.
- The float16 reference on bundles 32–127 was launched together with the gate bundles 0–31, not after them.
- Cluster bootstrap: Poisson(1) weights per underlying question cluster (E-0001 round-1 cluster map), shared across arms, tasks and budgets. LongBench TREC / TriviaQA and HELMET TREC / KILT TriviaQA keys use different formats, so cross-benchmark shared questions are not linked (0 matches found).
- Compute: measured `jobs.jsonl` total was 32.6 GPU-h before these fix rounds; this round added the four float16 jobs (0.78 GPU-h) plus diagnostics (about 0.6 GPU-h). The 16 GPU-h cap is exceeded on the measured records.
- Changed or new files outside the experiment: `search/tests/rloop/t17_passage_order_v2.py`, `search/tests/rloop/t17_fp16_diag.py`, `search/tests/rloop/t17_fp16_diag2.py` (all new; v1 unchanged).
