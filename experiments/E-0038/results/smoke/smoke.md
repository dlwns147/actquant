# E-0038 smoke

## Sanity test (engine smoke 12-04, smoke.json)
| check | expected | actual | tolerance |
|---|---|---|---|
| plant test max error | 0 | 7.8e-16 | 1e-6 |
| identity patch margin change | 0 | 0.0 | exact |
| repeat-forward noise | 0 | 0.0 | exact |
| byte / role-count equality of a matched pair | equal | equal | exact |

## Production-scorer smoke: E-0038-smoke-verdict1 (slurm 1749352, A100-80GB)
- 1 json_kv item through `tests/rloop/e0013_score2.py` via `code/run_verdict.sh` (with HF_DATASETS_TRUST_REMOTE_CODE=1),
  then `code/analyze.py --partial`.
- Stamps: START 1796629368, EXIT 0 1796631235 (1,867 s wall incl. model load), end line in jobs.jsonl: done, rc 0.
- analyze: `ANALYZE n 1 missing 1325 macro 0.0 bounds 0.0 0.0 win False kill True`; json_kv item correct for both
  arms, 100 generated tokens, first-token margin 13.375, n_output_differs 0.
- `python scripts/score.py experiments/E-0038 --results results/smoke`: verdict "kill", problems [], lock_ok true;
  win row macro_delta_lower_pp value 0.0 (not met), kill row macro_delta_upper_pp value 0.0 (met); by task / cap present.
- Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0038):
  `fe6efaac0d4cbc0f79f523fa4cc29b75b3be4f828cdfb306a968c6108d9bc1d0` (same code used by the full run).
- PASS.

## Fix round 2 (12-07, audit_1 class D): rerank_v2 + objective smoke
- Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `79d5cdb9e6b3433b89021bca88cc7e4d7ea4fdad97efb8e5e712eb7b33619924`
  (code/rerank_v2.py, code/launch.sh new; launch.sh gained an optional EXCL variable before E-0038-smoke-obj-v2b).
- E-0038-rerank-v2 (slurm 1749861, CPU): rank phase rc 0. E-0038-smoke-obj-v2 (slurm 1749970, L40S n85): rank phase
  re-run with the naming fix (rank_v2 rewritten, same picks), then the objective phase died with
  `RuntimeError: CUDA error: uncorrectable ECC error encountered` (hardware, node n85). Not a code failure.
- Rank-phase checks (results/rank_v2/rank.json): all_score_sources_same_signature true (asserted for all 1,914 edges),
  all_bytes_equal true, all_counts_equal true, all_under_cap true, dependency_picks_unchanged true, hold false.
- Objective smoke: E-0038-smoke-obj-v2b (slurm 1749974, L40S, --exclude=n85), re-evaluates one endpoint that already has a
  record: dep7, expected JSD 0.03370386466849595 (results/objective/objective.jsonl, 12-04, L40S), tolerance 1e-5 abs.
  Actual: PENDING (queue, Priority) at the end of this call.

## gs15 / tf5 port (12-09): objective smoke + lock and contrast known answers
Platform: gs15 container, RTX PRO 6000 Blackwell (GPU 7), torch 2.11.0+cu128, transformers 5.26.0, sdpa, tf5 tree
`/SSD/actquant_rloop/E-0038/search_tf5` (code identical to the fresh clone `/SSD/actquant_rloop/work/search_tf5`, `diff -rq`
excluding .git/save/__pycache__ is empty; it differs only in `save/awq_table/...` -> `/SSD/actquant_rloop/assets/nas/...`, which the
fresh clone lacks: its `save` link points at a missing `../search/save`).

### E-0038-smoke-obj-tf5 (pid 5005, gs15 GPU 7, START 1796759239, EXIT 0 1796759321, 82 s; log results/logs/E-0038-smoke-obj-tf5.log)
| check | expected | actual | tolerance | result |
|---|---|---|---|---|
| repeat-forward determinism on gs15 (dep7, 2 repeats, 16 windows) | equal | 0.03392798430286348 both, per-window equal | exact | pass |
| dep7 JSD vs the 12-04 L40S / tf4.51 record | 0.03370386 | 0.03392798 (+2.24e-4, +0.66 %) | 1e-5 abs | **fail -> platform shift** |
| top-1 agreement with teacher (dep7) | — | 0.8630 | — | recorded |
| peak memory / time per endpoint | — | 31.97 GiB, 21.9 s (teacher 21.4 s) | — | recorded |
| lock known answers (known_answer_lock.json) | A dep2/matv2_5/False, B dep2/dep2/True, C dep2/HOLD/True | identical | exact | pass |
Consequence (deviation): gs15 records are not interchangeable with the L40S records, so every candidate of both arms
(incumbent, dep0-7, matv2_1/5/7 = 12 endpoints) is re-measured on gs15 and `lock_tf5.py` uses gs15 records only.

### Finalize path smoke (CPU, `code/smoke_finalize_tf5.sh`, log results/smoke/smoke_finalize_tf5.log), 2 real json_kv items
- Identical-pick path (lock B): `ANALYZE n 2 missing 0 macro 0.0 bounds 0.0 0.0 win False kill True` -> results/smoke/{per_unit.jsonl,metrics.json,outputs.jsonl,analysis/}.
- `python scripts/score.py experiments/E-0038 --results results/smoke` (results/smoke/score_tf5.txt): verdict kill, problems [],
  win row macro_delta_lower_pp value 0.0 (not met), kill row macro_delta_upper_pp value 0.0 (met), by task present.
- **Known-answer contrast** (lock A, dep2 vs matv2_5, planted matched file: item 1 matched score 0, item 2 equal; dependency 1, 1):
  per-item D-M = [+100, 0] pp -> registered difference (dependency minus matched) expected macro +50 pp, bootstrap bounds
  [0, 100]; actual macro 50.0, bounds [0.0, 100.0], identical_picks False -> pass (sign and size as the formula predicts).
- Full-data check of the new `--panel_from_verdict` path with the 12-04 lock: n 1326, missing 0, per_unit.jsonl byte-identical
  (sorted) to the 12-07 finalize output.
- Old 12-07 smoke outputs moved to results/smoke/v1_1207/.
- Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `bac2095a0e9c7c5123bad802e457bfcbbeba4570de0255960227a55d6f44ac0b`.
- PASS.

## Fix round 3 (12-09, exec_7; launch_1.md ok_to_launch false) — smokes re-run on the new code
Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `6f26b20f0944f9bf948f096656b76d4aeb46449203391b8b06b900ff410b5f95`.
Changes: analyze.py decision rows = per-task components of the registered bootstrap bounds (mean over the 6 units = the bound),
per-item deltas moved to metric `item_delta_pp`, `--panel`, input_sha256 pairing assert; run_verdict.sh rewritten (gs15, reads
lock_tf5/cfgs.json); new rebuild_panel.py; finalize.sh (pipefail, both modes, provenance hash check); launch.sh (full path);
smoke_finalize_tf5.sh (7 checks).

### E-0038-smoke-obj-tf5-r3 (pid 7540, gs15 GPU 5, START 1796767860, EXIT 0 1796767942, 82 s; log results/logs/E-0038-smoke-obj-tf5-r3.log)
| check | expected | actual | tolerance | result |
|---|---|---|---|---|
| dep7 JSD, repeat 0 / 1 (gs15, tf5) | 0.03392798430286348 (exec_6 smoke) | 0.03392798430286348 / 0.03392798430286348 | exact | pass |
| lock known answers A / B / C | dep2/matv2_5/False, dep2/dep2/True, dep2/HOLD/True | identical | exact | pass |

### Verdict + finalize path (CPU, `code/smoke_finalize_tf5.sh`, log results/smoke/smoke_finalize_tf5.log): SMOKE_FINALIZE_ALL_PASS
| # | case | expected | actual | result |
|---|---|---|---|---|
| 1 | identical lock B, 2 real json_kv items -> `score.py --results results/smoke` | kill, win 0, kill 0, problems [] | kill, 0.0, 0.0, [] (results/smoke/score_tf5.txt) | pass |
| 2 | **known-answer contrast** lock A, planted matched (item 1 D=1 M=0, item 2 D=M=1) -> `score.py --results results/smoke/ka` | deltas [+100, 0] pp, macro +50, bounds [0, 100]; score.py win value 0 (not met), kill value 100 (not met), verdict **hold** | macro 50.0, bounds [0.0, 100.0]; win 0.0, kill 100.0, hold, problems [] (results/smoke/ka/score.txt) | pass |
| 3 | lock B (dep2 = 12-04 arch hash), full 1,326 real outputs: run_verdict.sh -> finalize.sh | mode reuse_identical, n 1,326, finalize.done, kill 0/0 | as expected, problems [] (results/smoke/fin_reuse/) | pass |
| 4 | lock A (distinct) run_verdict.sh on gs15 | rc 3 VERDICT_BLOCKED, blocked.json, no provenance | rc 3: "HELMET data dir /NAS/SJ/HELMET (utils/helmet.py HELMET_DIR) missing or empty" (panel rebuilt fine) | pass |
| 5 | lock A, provenance scored_gs15, planted: dependency = real 1,326 outputs, matched = same items all score 0 | macro = mean task acc of dep2 = 74.5852 pp; score.py win/kill values = bounds.json lower/upper | macro 74.58521870286576; bounds [72.8507, 76.3198]; score.py win 72.8507, kill 76.3198, promote, problems [] | pass |
| 6 | provenance matched arch hash != lock | finalize fails, no finalize.done / verdict.json | rc 1, neither file | pass |
| 7 | matched kilt_nq file missing (analyzer fails) | finalize rc 4, no finalize.done / verdict.json | rc 4, `221 panel items without output: kilt_nq`, neither file | pass |
- Panel rebuild (`code/rebuild_panel.py`, registered merge of results/panel/part_<task>.jsonl): 1,326 items, byte-equal to the 599
  complete lines of the truncated restored results/panel/panel_items.jsonl (21:56, not ours, untouched); all 1,326 prompt
  hashes equal the input_sha256 of the existing verdict outputs; cluster sets identical.
- PASS (code hash above).

## Fix round 4 (12-09, exec_8; launch_2.md) — code hash 2673cd6d765bd0b07d13195456006effeab3ebd74a0105ae9a0ffba5650d4391
All three smokes below ran on this hash (`find code -type f | sort | xargs sha256sum | sha256sum` inside experiments/E-0038).

### A. Objective smoke E-0038-smoke-obj-tf5-r7 (gs15 GPU 5, pid 20853, rc 0, 135 s) — `code/smoke_tf5.sh`, check `results/smoke/obj_tf5/smoke_check.json`
dep7, complete-window objective (all 16,383 next-token positions per window, per-block single prefill), first 2 windows, 2 repeats.
| check | expected | actual | tol | pass |
|---|---|---|---|---|
| repeat-forward (repeat 0 vs 1, per-window JSD) | equal | equal | exact | yes |
| positions per window | 16,383 | 16,383, 16,383 | exact | yes |
| teacher repeat-forward max abs dlogit | 0 | 0.0 | exact | yes |
| identity JSD (jsd_tok(x, x), max over 512 real positions) | 0 | 2.87e-8 | 1e-6 | yes (float32 rounding) |
| last block, OLD floored JSD vs the exec_7 gs15 last-512 record (same computation as the reference) | 0.0060979872941970825, 0.10416533797979355 | identical (abs diff 0.0, 0.0) | 1e-9 | yes |
| window 1 last block, NEW JSD vs diagnostic jsd_new(S_fresh, T_ref) | 0.10464169085025787 | 0.1046416938996621 (diff 3.0e-9: float64 vs float32 mean) | 1e-7 | yes |
| lock known answers A (distinct), B (identical), C (HOLD), D (last-512 records refused: rc != 0, no lock) | as planted | as planted | exact | yes |
Values: complete-window JSD 0.028330, 0.096394 (windows 1, 2 of 16); last-512 (new formula) 0.006120, 0.104642.
Timing: 21.5 s per window, so the full run takes about 70 min for 12 endpoints (`projected_full_run_min` 70.3). GPU peak 42.1 GiB.
Teacher RAM: 5.0 GB per window, about 80 GB for 16.
Superseded runs (same check, earlier code): r4 (512-token running-cache chunks; killed by the executor after 8 windows, rc 143);
r5 (the deep-copy teacher; failed: last-512 0.00224 / 0.02295 vs 0.00610 / 0.10417); r6 (failed only on the 1e-9 tolerance of the
new-vs-diagnostic check, 3.0e-9). Diagnostic E-0038-diag-last512 (rc 0, `results/smoke/diag_last512.json`): the deep copy taken
before ev.sample changes after it (max abs dlogit 23.875). The full-length teacher equals the logits_to_keep teacher (0.0). The
student shows no state carried between calls (0.0). On window 1, old JSD 0.104165 vs new 0.104642.

### B. Verdict-stage smoke E-0038-smoke-verdict-tf5-r3 (GPU 5, pid 21686, rc 0, 176 s) — `code/smoke_verdict_tf5.sh`, `results/smoke/verdict_tf5_check.json`
Distinct lock `obj_tf5/known_answer/lock_A` (dependency dep2 00658932…, matched matv2_5 01ceb626…). run_verdict.sh mode scored_gs15,
HELMET copy /SSD/actquant_rloop/E-0038/HELMET, 1 item per task (E0038_M=1), 6 tasks, 2 configs. Expected: 12 rows, the same prompt
for both arms and equal to the 12-04 panel prompt, generated tokens > 0. Actual: all true (pass).
| task | gold | dep2 gs15 (score, out, ntok, top-1 margin) | matv2_5 gs15 | dep2 A100 12-04 |
|---|---|---|---|---|
| json_kv | da5f3737-… | 1, ' da5f3737-…', 100, 13.25 | 1, same, 100, 13.75 | 1, same text, 100, 13.375 |
| kilt_nq | 2016 | 0, ' 2019', 6, 4.375 | 0, ' 2019', 6, 5.25 | 0, ' 2019', 6, 4.5 |
| kilt_triviaqa | Gerald Ford | 0, ' James A. Garfield', 6, 3.875 | 0, same, 6, 4.25 | 0, same, 6, 3.75 |
| kilt_hotpotqa | Radcliffe College | 1, same, 4, 9.625 | 1, same, 4, 9.75 | 1, same, 4, 9.5 |
| icl_banking77 | 38 | 1, ' 38', 4, 13.938 | 1, ' 38', 4, 14.562 | 1, ' 38', 4, 14.0 |
| icl_clinic150 | 74 | 1, ' 74', 4, 13.375 | 1, ' 74', 4, 14.125 | 1, ' 74', 4, 13.25 |
For all 6 items, the gs15 dep2 text equals the A100 text. The margins differ by up to 0.375 (platform). Per item 1-5 s per config,
plus 11-22 s setup per task. Projected full verdict: 221 x 2 configs x 6 tasks, about 1.5-2.5 h on one GPU.
Earlier attempts (code before this hash): -tf5 (rc 1: evaluator init loads gov_report, offline, not cached), -tf5-r2 (rc 1: hub kernels offline).

### C. Finalize-path smoke (CPU, `code/smoke_finalize_tf5.sh`, `results/smoke/smoke_finalize_tf5.log`): 7/7 pass
ident (score.py: kill, win 0.0 / kill 0.0, problems []); known-answer contrast (planted +50 pp: macro 50.0, bounds [0, 100], score.py
win 0.0, kill 100.0, verdict hold); reuse (1,326 real outputs: kill 0/0); blocked (E0038_HELMET_DIR missing -> rc 3); distinct
(planted matched = 0: macro 74.585 = dep2's mean task accuracy, score.py values = bounds [72.851, 76.320], promote); hash guard (rc 1);
pipefail guard (rc 4).
- PASS (code hash above).
