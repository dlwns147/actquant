# E-0137 smoke (calls exec_2 + exec_3, 12-16; current code hash 7a8c8ccfb2339a5aed0675b621f487744005cd3cc5333f80d122eba571dca674; exec_2 hash was b89f7f092ba6d8d39485a250f9c0e1f7d5dd0b852870ed18165e4fc5a6e1786a, see "Fix round 3" at the end)
All steps below ran on this code (smoke.sh gpu, smoke.sh check, ref_compare.py). GPUs gs15 0 (arena), 1 / 2 (reference rows), 5 / 7 (production smoke rows), each at 0 MiB before launch, released after. ~0.1 GPU-h.

## Smoke (production rows, issue 6: bin labels corrected)
2 items x seed 0 x {D93, G93}, cap 1024: **algebra|1013 = 2-4K** (n_in 89) and **precalculus|631 = 12-16K** (n_in 102) (frozen A0 bins in e137_smoke2.json; the exec_1 text had these reversed). Both arms EXIT 0; all 4 rows hit the 1024 cap (value 0, expected at this cap); analyzer + finalize path ran on them (results/smoke/per_unit.jsonl, verdict_record.json; diff 0, verdict 'defeat' = upper bound ≤ 0 on a degenerate all-zero sample, not informative).

## Arena / gating peak (issue 1; results/smoke/arena.json, arena_{K3D93,K3G93,K}.json)
Packed engine (E-0126 engine98y, K3 g128 KV via arms126 rows K3D93 / K3G93 / K), one 2,048-token request each (n_in 51 + forced 1,997 generated, stops disabled), RTX PRO 6000, sdpa:
| arm | plan loaded by the engine (E126_SPLAN) | sha256 | resident state | state bytes/row (store slice) | arena bytes @2,048 | KV bytes/token |
|---|---|---|---|---|---|---|
| D93 | /SSD/actquant_rloop/E-0128/p12/plans/plan_K3D93.pt | 1f55d24c6f0ad7ab…dd7b (= file on disk) | packed GGA codes uint8 + fp16 aux + PW queue (FP8 uint8 + fp32 scales); 20 width-32 heads kept fp32 in aux | 20,004,096 (arg 20,004,192) | 45,759,888 | 6,656 |
| G93 | /SSD/actquant_rloop/E-0136/plans/plan_G20.pt | 8bfdfe8bc9d7b293…9364 (= file on disk) | same codec; no width-32 heads | 19,998,208 (arg 19,998,304) | 45,754,000 | 6,656 |
| K3 (fp32 state, KIVI K3) | none | – | fp32 recurrent state in HF cache | 0 (fp32 recurrent state 50,331,648 B per row counted in the arena) | 73,924,752 | 6,656 |
Arena per row = slice allocation delta of one slice (/MF 32: KV arena codes + rings + state codes/aux/PW queues, 42,024,336 B for D) + decode scratch SS/SO (2,162,688 B) + conv state (1,572,864 B; bf16 x len 4 x 24 GDN layers, from conv1d weight shape; allocated at join, analytic) (+ fp32 recurrent state for K3). Persistent buffers per row for D (bytes): KV ak 6,815,744 / av 6,815,744 / ring wk 4,194,304 / wv 4,194,304; state codes 6,103,040 (uint8) / aux 12,279,040 (fp16) / PW qp 786,432 + qv 786,432 (uint8) / qps 24,576 + qvs 24,576 (fp32); full lists in arena.json "buffers". KV bytes per token = (arena(16,384) − arena(2,048)) / 14,336 = 6,656, linear at 3,072 … 17,408 (checked). D heads by bit width: 16:328, 8:281, 6:95, 4:37, 2:7, 32:20; G: 16:341, 8:424, 6:3.
Gating peak at n_in + n_gen = 8,100: 86.0 MB (D and G, per decision cases); on the E-0128 p12 rows: D 89.16, G 92.75 MB (ledger report column 91.28 / 94.88: gating is 2.1 MB below the ledger; dev-to-held-out error 0 here because the known-answer rows are the dev rows; the real run's errors are in verdict_record.json dev_to_heldout). Memory gate on those rows: D ≤ 96 ✓, G ≥ D − 3 ✓.

## Reference match (issue 2; results/smoke/ref_compare.json, pu_{D93,G93}ref.jsonl)
Same items (algebra|1168 n_in 34, algebra|770 n_in 51 from fresh120_p12; both 2-4K), seed 0, cap 16384, same worker e137acc.sh / run131.py (v125-fq) / plans / state-bytes args as the p12 rows, vs the existing acc12 rows pu_D93 / pu_G93 (src acc12/D93_pm.jsonl, G93_pm.jsonl):
| arm | item | n_in new/old | n_gen new/old | value new/old | cap hit | same tokens (common prefix) |
|---|---|---|---|---|---|---|
| D93 | algebra|1168 | 34/34 | 1263/1115 | 1/1 | no/no | no (265) |
| D93 | algebra|770 | 51/51 | 1112/1069 | 1/1 | no/no | no (135) |
| G93 | algebra|1168 | 34/34 | 1613/1819 | 1/1 | no/no | no (265) |
| G93 | algebra|770 | 51/51 | 1007/668 | 1/1 | no/no | no (97) |
Input token counts, plans, kv K3, state bytes args (20,004,192 / 19,998,304), GPU type (RTX PRO 6000), scorer and gold answers are identical; both rows of each item are correct with the same final boxed answer. Token trajectories diverge (batch of 2 rows vs the 120-row p12 batch changes bf16 sums; known from E-0128: resumed/changed batches change gen_ids), so n_gen differs: this is a same-answer, same-score reference, not a bitwise one. A rerun of the same 2-row batch reproduced the previous 2-row run exactly (n_gen 1263/1112/1613/1007 both times). Stored bytes: the worker's state-bytes arg equals the registered plan bytes; the packed engine's per-row store is 96 B (D) / 96 B (G) lower (20,004,096 / 19,998,208). Model revision / dtype: q35_4b_w4awqclipstd_bf16 in both. Backend: arena run sdpa; accuracy path = vLLM fake-quant run131.
Scored contrast through the production path (finalize.sh FIN_MODE=ref, 2 items x 1 seed): D−G = 0.0 pt (all four rows correct), verdict 'defeat' (upper bound 0 ≤ 0 on a degenerate sample: with zero variance the registered rule returns defeat; a note for the PI, not changed). results/smoke/ref/verdict_record.json.

## Sanity / known-answer (E-0128 p12 rows through finalize.sh, results/smoke/ka/)
Expected D−G = +4.6 pt; actual **+4.583 pt**, tolerance ±0.1: PASS (D 78.75 %, G 74.17 %; one-sided bounds [+1.875, +7.50]; verdict accept; gating peaks D 89.16 / G 92.75 MB, ledger 91.28 / 94.88 MB).

## Decision cases (through finalize.sh, results/smoke/cases/decision_cases.json; synthetic rows on the 240 frozen items x 4 seeds, n_in 100, n_gen 8000; gating arena from results/smoke/arena.json)
| case | expected | actual (finalize exit) |
|---|---|---|
| a D>G clear | accept | accept (0) |
| b D<G clear | defeat | defeat (0) |
| c equal | unconfirmed | unconfirmed (0) |
| d gating D 97.0 MB (> 96; arena +11 MB both arms, ledger args unchanged) | unconfirmed (memory) | unconfirmed (memory) (0) |
| e gating G 80.0 vs D 86.0 (< D − 3; G arena −6 MB, ledger unchanged) | unconfirmed (memory) | unconfirmed (memory) (0) |
| f one G seed missing for 10 items | incomplete | incomplete (5) |
| g small gap (+1.35, lower −2.08) | unconfirmed | unconfirmed (0) |
| h known +20 pt | accept, diff within 3 SE of 20 | accept, +19.9 (0) |
| i ledger would fail (D state +12 MB) but gating passes | accept (ledger is report-only) | accept (0) |
| j whole G arm missing | no verdict, exit 4 | exit 4, no verdict_record |
| k G missing 10 items (all seeds) | incomplete | incomplete (5) |
All 11 pass (exec_2); 20 cases in exec_3, see the end.

## Production scorer
scripts/score.py experiments/E-0137 --results results/smoke: verdict none, problem "no ```predictions block with rows in prereg.md" (the locked prereg has none; results/smoke/score.out). The registered verdict is results/verdict_record.json written by finalize.sh (analyze137.py), as the prereg's "Verdict of record" says. per_unit.jsonl rows carry metric / group / unit / value / split / by{arm, bin, budget}; ran_on is in the worker rows (pu_*.jsonl: RTX PRO 6000).

## Fix round 3 (call exec_3, 12-16; code hash 3bbe58b70adf0301033a8adefc6fce83a188e44bef897e43c3c4a07c1784a03e) — launch_2 issues 1-3
Re-run on this code: `smoke.sh gpu` (arena x3 on GPU 0, reference rows on 1/2, production smoke rows on 5/7; all EXIT 0; one earlier gpu run failed in arena137.py's new resident check (a dict was indexed as a list) and was rerun after the fix), `smoke.sh check` (ref_inputs + ref_compare, finalize on smoke / ref / known-answer rows, decision_cases.py, score.py). After the gpu step only ref_inputs.py (strip quotes of the logged model path), smoke.sh (push step, FIN_OUT dirs) and decision_cases.py (mkdir as eco_user) changed; the check step ran on them. Numbers of the GPU rows are unchanged from exec_2 (arena D 45,759,888 / G 45,754,000 / K3 73,924,752 B; KV 6,656 B/token; known-answer +4.583 pt).
**Issue 1 (reference inputs; results/smoke/ref_inputs.json, ref_compare.json, ref/acc_*ref.log).** `ref_inputs.py` builds, per side and arm, the input token ids with the run131.py builder (`tok(apply_chat_template(user, add_generation_prompt, enable_thinking=True), add_special_tokens=False)`) from the side's items file and the same tokenizer dir, hashes them (sha256 of the json id list) and reads dtype / kv dtype / model path / revision / vLLM version from each run's own vLLM engine-config log line (new: gs15 logs137/acc_<arm>ref.log, copied to results/smoke/ref/; old: logs12/p12acc_<arm>.log). **The E-0128 p12 side stored no input hash: its ids are regenerated here from fresh120_p12.json with the same builder and tokenizer** (the stored prompt_len of every p12 row is checked against the regenerated length). `ref_compare.py` now fails (exit 1) unless each pair has the same ids hash, same n_in = stored prompt_len, dtype torch.bfloat16 on both sides, same model path, kv dtype, vLLM version. Result: 4/4 pairs OK.
| arm | item | n_in new/old | input-ids sha256 new / old | ids | dtype new / old | kv dtype | runtime |
|---|---|---|---|---|---|---|---|
| D93 | mathtrain|algebra|1168 | 34/34 | bb09aecf24710eaa… / bb09aecf24710eaa… | same | torch.bfloat16 / torch.bfloat16 | auto / auto | vLLM 0.35.0 / 0.35.0 |
| D93 | mathtrain|algebra|770 | 51/51 | 8ef5e4159424cb29… / 8ef5e4159424cb29… | same | torch.bfloat16 / torch.bfloat16 | auto / auto | vLLM 0.35.0 / 0.35.0 |
| G93 | mathtrain|algebra|1168 | 34/34 | bb09aecf24710eaa… / bb09aecf24710eaa… | same | torch.bfloat16 / torch.bfloat16 | auto / auto | vLLM 0.35.0 / 0.35.0 |
| G93 | mathtrain|algebra|770 | 51/51 | 8ef5e4159424cb29… / 8ef5e4159424cb29… | same | torch.bfloat16 / torch.bfloat16 | auto / auto | vLLM 0.35.0 / 0.35.0 |
Checkpoint (both sides: /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16 -> /SSD/huggingface/actquant/q35_4b_w4awqclipstd_bf16; engine revision=None): config.json sha256 ddc63e1c717afa86…, model.safetensors.index.json sha256 76407b29346b197c…, tokenizer.json 5f9e4d4901a92b99…, chat_template a4aee8afcf2e0711…, shards model.safetensors-00001-of-00002.safetensors 5329398720 B mtime 1797089280, model.safetensors-00002-of-00002.safetensors 3990429440 B mtime 1797089283 (all mtimes Dec 12, before the Dec 15 p12 runs; the old run's own checkpoint bytes were not hashed at that time, so identity on the old side = same path, unchanged since Dec 12). Both sides ran run131.py (sha256 8705aaf1b3715f2f…, mtime Dec 15 09:49, before the p12 runs), which hard-codes LLM(dtype=bfloat16, mamba_ssm_cache_dtype=float32, attention TRITON_ATTN); the stored bytes per value against the budget are the state-bytes args 20,004,192 / 19,998,304 for both sides (same as the exec_2 table). Scorer output and token paths: table above (unchanged).
**Issue 2 (resident layout; results/smoke/arena.json fields `resident`, `resident_check_pass`, `resident_layout_sha256`, `calib_tokens`).** arena137.py reads the layout from the LIVE engine: `eng.state_store.lay[j].heads` = (bits, code offset, aux offset, code bytes, aux elements) per head, and the shapes / dtypes of the live slice tensors `slice.state['S'][j]` (codes uint8, aux fp16). It checks (i) live per-layer per-head bits == the frozen plan's bit lists (layer and head order), (ii) the live bits histogram == the plan histogram, (iii) per layer sum(code bytes) == codes.shape[-1] and sum(aux elems) == aux.shape[-1], (iv) n_in + forced n_gen == 2,048. Results: D93 pass, resident histogram {2: 7, 4: 37, 6: 95, 8: 281, 16: 328, 32: 20}, resident state bytes/row 18,382,080 (codes + 2 x aux elements, excluding PW queues), layout sha256 5d68e61fa548004f…; G93 pass, {6: 3, 8: 424, 16: 341}, 18,376,192, 612ff7d2a04493fd…; K3 (dense fp32, no plan) pass. `code/frozen_plans.json` holds the frozen plan paths and sha256 (1f55d24c…dd7b, 8bfdfe8b…9364, equal to the files on gs15 today). analyze137.py now exits 8 (no verdict_record, finalize.sh exits 4) unless, for D93 and G93, arena_row, plan path and plan sha256 equal the frozen ones, `resident_check_pass` is true and the resident block has pass true and a layout hash, calib_tokens == 2,048 == requested, and kv_slope_linear_check is true; the verdict record carries both resident hashes. finalize.sh also deletes the remote verdict_record/per_unit before each analysis, so a stale verdict cannot be copied.
**Issue 3 (finalize full mode).** finalize.sh full branch now: removes finalize.done first; exits 10 if the jobs file or any of the 8 raw-row copies fails, 11 if the outputs generator fails (`set -e` inside the container), 12 if the outputs copy or pointer write fails, 13 if a required output (per_unit, verdict_record, outputs, jobs file, 8 raw rows) is missing, 5 if verdict incomplete; finalize.done is written last. Test hooks (FIN_ACC, FIN_E, FIN_RES, FIN_FORCE_FAIL, FIN_ARENA_SRC) default to the real run.
**Decision cases (results/smoke/cases/decision_cases.json): 20/20 pass through finalize.sh** (a-k as before; l plan sha256 != frozen, m resident check missing, m2 resident check failed, n calibration 1,024 tokens, p KV slope check failed: all exit 4, no verdict_record, stderr 'ARENA REFUSED: …'; o0 full mode on synthetic 8-file rows: exit 0 + finalize.done + verdict accept; o1 forced raw-row copy failure: exit 10, no finalize.done; o2 outputs generator failure: exit 11, none; o3 outputs copy failure: exit 12, none).
Code hash at the end of this call: 3bbe58b70adf0301033a8adefc6fce83a188e44bef897e43c3c4a07c1784a03e (exec_2 smoke was b89f7f092ba6d8d39485a250f9c0e1f7d5dd0b852870ed18165e4fc5a6e1786a).


## Fix round 4 (exec_4; launch_3 issues; code hash 3bbe58b70adf0301033a8adefc6fce83a188e44bef897e43c3c4a07c1784a03e)
**Issue 1 (fresh reference with run-time identity).** `ref137_run.sh` on gs15 GPU 7 (0 MiB at launch; job E-0137-ref137, START 1797356043, EXIT 0 at 1797356363): REF137D, REF137G = unmodified p12acc.sh (mode J, accjobs.txt lines appended, ITEMS=e137_ref2.json = the same 2 p12 items, seed 0, cap 16384); D93ref, G93ref = e137acc.sh. `ref_ident.py pre` (before each worker) logs the prompt token-id sha256 per item (run131.py builder, tokenizer of the loaded model dir; n_in 34 / 51) and the checkpoint identity (config.json, model.safetensors.index.json, tokenizer, chat template sha256, each shard size + mtime); `post` re-reads it (unchanged: True for all four), checks rows' prompt_len == n_in (True for all four) and logs the engine-config line (vLLM 0.35.0, bf16, kv auto, revision None). Files: results/smoke/ref/{D93ref,G93ref,REF137D,REF137G}.json, ref_inputs.json, ref_compare.json. `ref_compare.py` rc 0: for 4/4 pairs prompt hash, checkpoint identity, dtype, model path, kv dtype, vLLM, revision all equal, identity unchanged after each run; the fresh rows are token-identical on both sides (same_tokens True; n_gen 1263/1112/1613/1007; all values 1.0). (The earlier old-side numbers 1115/1069/1819/668 were the 120-row batch of the historical run; a fresh 2-row batch of the unmodified worker reproduces the E-0137 worker exactly.) Revision is unset (None) on both sides; the binding is the checkpoint identity.
**Issue 2 (arena components).** arena.json now carries per arm `components` {slice_alloc_per_row, scratch_bytes_per_row, conv_state_bytes_per_row, recurrent_fp32_bytes_per_row, kv_bytes_at_2048, kv_bytes_at_16384} (from the measured arena_*.json, no GPU rerun; D 45,759,888 = 42,024,336 + 2,162,688 + 1,572,864; slope (117,440,512 - 22,020,096)/14,336 = 6,656). analyze137.py recomputes both, refuses (stderr ARENA REFUSED, exit 8, finalize exit 4, no verdict) a stored-number mismatch, a slope outside [0.9, 1.1] x 6,656, missing components. Cases q (stored slope 0, flags intact), r (stored arena != components), s (consistent zero slope), t (components missing), u (slope 2x): all refused with the intended message, no verdict file. Cases d / e now shift the components (stored and recomputed agree) and still give unconfirmed (memory).
**Issue 3 (stale finalize.done).** finalize.sh full mode runs `rm -f finalize.done` and checks it is gone (exit 14) before the arena upload. Cases o4 (stale marker, arena upload fails, exit 6) and o5 (stale marker, input file missing, exit 4): marker absent afterwards. o0-o3 unchanged (exit 0 + marker; 10 / 11 / 12 without).
decision_cases.py: 27/27 pass (results/smoke/cases/decision_cases.json, all_pass true); known-answer +4.583 pt, production smoke and score.py outputs regenerated by `smoke.sh check` (its decision_cases step failed once on a harness bug in my arena() helper, fixed, rerun alone: rc 0). smoke.sh check now pulls arena/smoke rows only when the local copy is missing (remote smoke outputs were cleaned after exec_3; the local rows are the measured ones and are pushed back for finalize).


## Fix round 5 (exec_5, launch_4; code hash 7a8c8ccfb2339a5aed0675b621f487744005cd3cc5333f80d122eba571dca674)
GPU: gs15 7 only (0 MiB before launch; one detached chain code/chain7.sh, run id E-0137-exec5-gpu7, 9.5 min, ~0.16 GPU-h; released). Log: gs15 /SSD/actquant_rloop/E-0137/chain7.log (end line in jobs.jsonl). Rerun steps: 4 reference runs, arena K3D93 + K3G93 (K arena unchanged: arena_K.json kept), production smoke rows D93sm / G93sm (through the wrapped worker), check step (finalize.sh on smoke / reference / known-answer rows), all 37 decision cases, score.py.

### Reference identity (issue 2; results/smoke/ref_compare.json, ref_inputs.json, ref/)
Both sides ran through code/idwrap131.py: the E-0137 worker e137acc.sh (tags D93ref5 / G93ref5) and the UNMODIFIED E-0128 p12acc.sh (tags REF137D5 / REF137G5; only its `python -u .../run131.py` call routed to the wrapper by an exported bash function). run131.py sha256 8705aaf1b3715f2f… on both sides. Checkpoint = /SSD/huggingface/actquant/q35_4b_w4awqclipstd_bf16: weights_digest (sha256 over the sha256 of the 2 shards) b344f74b18b3f1dc7cd4ba7c649a69152fcfdd0a8ee7246ec1a0973ed5765866, ckpt_digest 51c54d5481db1bb3a697e72cf89acdc4570ced54fc58ec6e24e474a351b9db97; engine revision None (local folder; identity is the content hash). Row field input_ids_sha256 = hash of the ids the worker submitted = RequestOutput.prompt_token_ids (equal or the run aborts).
| arm | item | n_in | worker input-ids sha256 new / old (first 12) | = pre-tokenized | ckpt digest same | n_gen new / old | value | same tokens |
|---|---|---|---|---|---|---|---|---|
| D93 | 1168 | 34 | bb09aecf2471 / bb09aecf2471 | True | True | 1263 / 1263 | 1.0 / 1.0 | True |
| D93 | 770 | 51 | 8ef5e4159424 / 8ef5e4159424 | True | True | 1112 / 1112 | 1.0 / 1.0 | True |
| G93 | 1168 | 34 | bb09aecf2471 / bb09aecf2471 | True | True | 1613 / 1613 | 1.0 / 1.0 | True |
| G93 | 770 | 51 | 8ef5e4159424 / 8ef5e4159424 | True | True | 1007 / 1007 | 1.0 / 1.0 | True |
inputs_all_ok = True. This time the generated tokens are also identical on all four pairs (same batch of 2 rows on both sides).

### Arena (issue 3; results/smoke/arena.json)
Live PW queue tensors, 24 layers x (qp, qps, qv, qvs), checked in arena137.py against frozen_plans.json pw_queue (M_PW 8, K = V = 128, MF 32, H = 32 per layer): D93 1622016 B per row, G93 1622016 B per row = frozen 1622016 B; resident check pass D93 True, G93 True. Arena bytes @2,048: D93 45,759,888, G93 45,754,000 (unchanged from exec_4); KV slope 6,656 B/token. analyze137.py re-validates the stored layer records, rejects non-finite numbers and gates on the recomputed arena and slope.

### Comparator label (issue 4)
verdict_record.json `comparator.G93.label` = "E-0136 GGA+PW G20 local extension (341 fp16 pivots; beyond the paper's budget range)", source E-0136 plans/plan_G20.pt, ledger bytes 19,998,304, measured state bytes per sequence 19,998,208; D93 label in the same record. Arm unchanged.

### Decision cases through finalize.sh (issues 5, 6; results/smoke/cases/decision_cases.json): 37/37 pass
| case | expected verdict / exit | actual verdict / exit | diff, [lo, hi] (pt) | n items | score.py expected -> actual |
|---|---|---|---|---|---|
| a_accept | accept / 0 | accept / 0 | 9.9, [6.35, 13.44] | 240 | none -> none |
| b_defeat | defeat / 0 | defeat / 0 | -11.98, [-15.31, -8.65] | 240 | none -> none |
| c_equal | unconfirmed / 0 | unconfirmed / 0 | 1.98, [-1.67, 5.52] | 240 | none -> none |
| d_gating_Dpeak_over96 | unconfirmed (memory) / 0 | unconfirmed (memory) / 0 | 20.83, [17.5, 24.17] | 240 | none -> none |
| e_gating_Gpeak_low | unconfirmed (memory) / 0 | unconfirmed (memory) / 0 | 20.21, [17.08, 23.33] | 240 | none -> none |
| f_missing_seed | incomplete / 5 | incomplete / 5 | 18.7, [15.22, 22.17] | 230 | none -> none |
| g_small_gap | unconfirmed / 0 | unconfirmed / 0 | -0.42, [-3.85, 2.92] | 240 | none -> none |
| h_known20 | accept / 0 | accept / 0 | 22.29, [19.27, 25.42] | 240 | none -> none |
| c0_identical_pairs_defeat_upper0 | defeat / 0 | defeat / 0 | 0.0, [0.0, 0.0] | 240 | none -> none |
| v_seed_replaced | incomplete / 5 | incomplete / 5 | 22.28, [19.02, 25.54] | 230 | none -> none |
| w_no_complete_pairs | incomplete / 5 | incomplete / 5 | None, [None, None] | 0 | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| x_duplicate_cell | incomplete / 5 | incomplete / 5 | 22.61, [19.35, 25.87] | 230 | none -> none |
| i_ledger_fails_gating_ok | accept / 0 | accept / 0 | 16.15, [12.81, 19.48] | 240 | none -> none |
| j_G_arm_missing | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| k_G_partial_items | incomplete / 5 | incomplete / 5 | 23.48, [20.11, 26.74] | 230 | none -> none |
| l_plan_sha_mismatch | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| m_resident_check_missing | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| m2_resident_check_failed | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| n_calib_1024 | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| q_zero_slope_stored_flag_ok | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| r_arena_stored_mismatch | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| s_zero_slope_consistent | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| t_components_missing | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| u_slope_double | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| p_kv_slope_fail | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| y_nan_arena_stored | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| y2_nan_kv_endpoint | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| z_pwq_shape | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| z2_pwq_dtype | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| z3_pwq_missing | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| z4_pwq_bytes | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |
| o0_full_ok | None / 0 | None / 0 | None, [None, None] | None | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| o1_rawrow_copy_fails | None / 10 | None / 10 | None, [None, None] | None | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| o2_outputs_gen_fails | None / 11 | None / 11 | None, [None, None] | None | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| o3_outputs_copy_fails | None / 12 | None / 12 | None, [None, None] | None | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| o4_stale_marker_arena_upload_fails | None / 6 | None / 6 | None, [None, None] | None | none -> not run (no per_unit.jsonl: no pairs / full-mode case) |
| o5_stale_marker_input_missing | None / 4 | None / 4 | None, [None, None] | None | none -> not run (no per_unit.jsonl: refused) |

Key cases: **c0_identical_pairs_defeat_upper0** (240 items x 4 seeds, one score matrix in both arms, memory qualified; label asserted) -> defeat with upper = lower = 0.0 exactly, so the rule is upper <= 0 (not < 0); **v_seed_replaced** (seed 3 replaced by 7 for 10 items) and **x_duplicate_cell** -> incomplete (230 items complete), exit 5; **w_no_complete_pairs** (D seeds 10-13 only) -> an incomplete record with n_items 0 written before any bootstrap, exit 5; y / y2 (NaN in the stored arena bytes / KV endpoint) and z-z4 (PW queue shape / dtype / missing / bytes) -> ARENA REFUSED, exit 4, no verdict file (reasons in decision_cases.json stderr_tail). score.py on every case that wrote per_unit.jsonl: verdict none, problem "no predictions block with rows in prereg.md" (expected for this prereg); not run where no per_unit.jsonl exists.
Known-answer contrast unchanged: D - G = +4.583 pt (expected +4.6, tolerance 0.1) PASS through finalize.sh (results/smoke/ka/). Production smoke rows (cap 1024, wrapped worker): results/smoke/per_unit.jsonl, verdict_record.json, score.out (verdict none, as expected).
