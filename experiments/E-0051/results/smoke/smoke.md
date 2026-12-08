# E-0051 smoke (exec_9 stride-128 J re-run, 2026-12-09; earlier rounds exec_3..exec_8 below)

**exec_9 (current; see the section "exec_9" at the end).** Code hash for the pre-launch check:
`aaffe4cf7167a033a71daa057a8b274e0aebcf16f351dc6dace1d372e3264a8e`. Older sections are kept for the record; their J values
(exec_6 stride-selected, exec_7 single-token all-512) are superseded by E-0051-smoke7-*. Former header: **exec_7 (current; see the section "exec_7" at the end).** Code hash for the pre-launch check:
`44679b3bea670979423dcbeac2424b70339fb1408828d20b4193c49c2e2c4054`. The exec_6 text below is kept for the record; its
stride-128 J (item 2, "Production-scorer smoke" c2 values) is superseded by the all-512 J of E-0051-smoke5-*.

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0051), final, for the pre-launch check:
`aa401c4685ab19b7ed439486e80b9238dc65634bc839c045371f465c9923c675`.
E-0051-unit6-gpu / E-0051-smoke4-* ran code_rev 95deb4e0… / 93098ec4… (first 16 hex of the same hash at their launch). The
differences from the final hash: code/__pycache__/*.pyc (written by Python at import / py_compile; deleted after the
smoke) and code/known_answer.py (the contrast below, edited after the smoke and then run). run51.py, prep_inputs.py,
finalize.py, packed_ext.py, packed3.py, csrc/, job.sh, launch.sh are the smoked versions; finalize.sh is a wrapper of
the smoked finalize.py (not run by the smoke).

## exec_6 changes (launch_1.md issues)
1. FP16 reference: run51.py loads the reference model with torch.float16 (asserted; info.json fp_dtype "torch.float16";
   non-finite FP logits are counted into the row's nan: 0 in the smoke).
2. stride 128: the registered J value is the mean over positions 0 / 128 / 256 / 384 of the 512-token window (the
   aligned reference and mode predictions of tokens L-512, L-384, L-256, L-128), as the brief directs; the all-512
   mean is kept as value_all512 (per_unit metric jsd_*_all512). See report.md Problems: in the project's own J
   (search_tf5 utils/eval.py eval_loss, prefill_prompt + last_tokens 512 + stride 128) "stride" is the chunk size in
   which the 512 answer tokens are fed through the cache and ALL 512 positions are scored.
3. json_kv inputs rebuilt (prep_inputs.py --json_only, results/logs/E-0051-prep-json16k.log, rc 0): largest number of
   pairs whose fully tokenized prompt has <= 16,384 - 40 tokens; queried pair = pairs[round(depth (N-1))] of that N;
   asserted in prep and again in run51.py (prompt + 40 generated <= 16,384). Qwen3 16,273-16,344 tokens (241-244
   pairs), Llama 16,294-16,344 (327-334 pairs); before: 16,835-17,363. Same seeds, same depths.
4. finalize.py: expected configuration ids per model (--expect, names from cfgs.json) and item ids per task (--n_items)
   in both modes; missing / unexpected listed; every criterion's pass_ requires the model complete (pass_computed keeps
   the raw value); finalize.done only when every expected model is complete.
5. c1: identity by tie-aware ranks (scipy rankdata 'min'), else Kendall tau-b >= 0.9.
6. score.py path: per_unit.jsonl gets metric "acceptance", group = model, one unit per criterion (c0 completeness,
   c1 per corpus, c2 per configuration x corpus, c3 exact per configuration x task, c3 order per task, c4), value 1 pass
   / 0 fail. score.py reads no criteria from anywhere but a ```predictions block in prereg.md, which this prereg lacks,
   so on the real experiment it still returns verdict "none" (below); the rows make a predictions block
   `{role: win, metric: acceptance, group: <model>, direction: above, threshold: 0.999}` decide exactly the registered
   criteria (shown on a scratch copy in the known-answer contrast).

## Sanity test 1: unit51.py on the GPU (exec_6 re-run E-0051-unit6-gpu, gs15 gpu0, rc 0, 8 s, results/smoke/unit51_cuda.json)
Log: results/logs/E-0051-unit6-gpu.log (PASS A-D, values as below within the stated tolerances; D: qk max rel 7.1e-7, pv 3.2e-7). Earlier: E-0051-unit5-gpu (same result). (E-0051-unit4-gpu: same checks all passed, then rc 1 on writing the JSON
— results/smoke/ path missing in that run; E-0051-unit3-cpu: CPU run, check C failed — superseded by the GPU run.)

| check | expected | actual | tolerance |
|---|---|---|---|
| A pack3 == HQQ BitPack.pack_3bit_32 (verbatim copy); unpack round trip; spare bits zero | equal | true / true / true / true | exact |
| A storage | 13 int32 per 128 codes | 3.25 bits / code | — |
| B codes and dequantised values == fake_quant, bits 2 / 3 / 4 x g32 / g128 x K / V (12 cases) | equal | 12 / 12 frac 1.0, max abs 0.0 | exact |
| C unrotated, 4 mixed layers (K3V3 g32 ThinK K+V; K3V2 g128; K4V4; K2V3 g32 V-prune), prefill 300 + 100 decode steps (K flush crossed): K / V read by decode vs fake cache | frac equal 1.0 | 1.0 all layers, also after decode | exact |
| C unrotated: ThinK keep masks | equal | equal where present | exact |
| C unrotated: decode output vs fp32 fake attention, max abs / max abs ref | < 0.02 | 0.0038 / 0.0034 / 0.0038 / 0.0034 | 0.02 |
| C rotated (Hadamard kv_rotation): K / V frac equal, masks | 1.0, equal | 1.0, equal | exact |
| C rotated: decode output rel | < 0.02 | 0.0085 / 0.0090 / 0.0089 / 0.0088 | 0.02 |
| D qk3 / pv3 kernels vs torch references, T 1 / 37 / 4096 / 16384, g32 / g128, bf16 / fp16 (16 cases) | rel < 1e-5, no NaN | qk max 7.1e-7, pv max 3.2e-7, no NaN | 1e-5 |

## Sanity test 2: per-configuration cache parity inside run51.py (phase `sanity`, gov window 0, prefill 7,680 tokens)
| configuration | K / V frac equal min | masks equal | prefill logit max abs | decode-1 logit max abs | decode-1 top-1 same |
|---|---|---|---|---|---|
| qwen3/s0le6 (AWQ W, KIVI 2/3/4 mixed, ThinK, sink 8, Hadamard) | 1.0 / 1.0 | yes / yes | 0.0 | 0.1875 | yes |
| llama/b3_g32_t1 (3-bit packed3 path, ThinK) | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
| llama/b2_g128_t1 | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
Expected: K / V bit-identical (frac 1.0), identical prefill logits (sdpa prefill in both modes), decode logits differ at
bf16 rounding of the attention output only (tolerance: top-1 same, max abs <= 0.25 logits). Actual: as above, pass.

## Sanity test 2: per-configuration cache parity inside run51.py (phase `sanity`, gov window 0, prefill 7,680 tokens)
| configuration | K / V frac equal min | masks equal | prefill logit max abs | decode-1 logit max abs | decode-1 top-1 same |
|---|---|---|---|---|---|
| qwen3/s0le6 (AWQ W, KIVI 2/3/4 mixed, ThinK, sink 8, Hadamard) | 1.0 / 1.0 | yes / yes | 0.0 | 0.1875 | yes |
| llama/b3_g32_t1 (3-bit packed3 path, ThinK) | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
| llama/b2_g128_t1 | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
Expected: K / V bit-identical (frac 1.0), identical prefill logits, decode logits differ at bf16 rounding of the
attention output only (tolerance: top-1 same, max abs <= 0.25 logits). Actual (E-0051-smoke4-*): as above, pass.

## Production-scorer smoke (E-0051-smoke4-qwen3 gpu0 rc 0 129 s; E-0051-smoke4-llama gpu1 rc 0 179 s)
run51.py, 1 gov + 1 wiki window, 2 json_kv, 2 niah per configuration, both modes; `finalize.py --raw results/smoke/raw
--out results/smoke --cfgs_json results/inputs/cfgs.json --expect 'qwen3=s0le6;llama=b3_g32_t1,b2_g128_t1'
--n_items gov=1,wiki=1,json=2,niah=2` -> per_unit.jsonl (72 lines: 36 metric rows, 12 jsd_*_all512 rows, 24
acceptance rows; by: model / configuration / metric / context_length), outputs.jsonl (18), metrics.json,
acceptance.json, breakdown.md, finalize.done (both models complete).
finalize.py acceptance (results/smoke/finalize_out.txt): c0 complete, c1 rank gov / wiki, c3 json / niah, c4 pass for
both models; **c2 fails for both** on the 4-position J (|rel J|: qwen3/s0le6 gov +2.83%; llama/b2_g128_t1 wiki +7.93%,
llama/b3_g32_t1 wiki -3.29%; the all-512 rel J of the same windows: -0.07%, +0.57%, +0.03%, all |.| <= 0.94%).
Position 0 is the prefill logit (identical in both modes), so the 4-position value differs through 3 tokens per window.

`python scripts/score.py experiments/E-0051 --results results/smoke` (results/smoke/score_out.txt): verdict "none",
lock_ok true, problems ["no ```predictions block with rows in prereg.md"], checks []: no win / kill row exists to show a
value (the prereg has none; see report.md Problems).

## Known-answer contrast (code/known_answer.py on copies of the smoke raw outputs; results/smoke/known_answer.txt)
| case | change | registered difference: predicted | computed (finalize.py / score.py) |
|---|---|---|---|
| K0 | none | complete, finalize.done; score.py row = share of passing acceptance units, met iff all pass | as predicted (qwen3 0.9, llama 0.857, both not met: c2) |
| K6 | packed := fake on every row | rel_diff 0, diff_pp 0, all criteria pass; score.py promote, rows 1.0 | as predicted |
| K1 llama/b3_g32_t1 | packed J := fake J x 1.05 | rel_diff (J_p - J_f) / J_f = +0.0500 gov and wiki; c2 fails, listed | +0.0500 / +0.0500; listed |
| K2 qwen3/s0le6 | json_000 packed exact 1 -> 0 (n = 2) | diff_pp = -50.0; c3_json fails for s0le6 | -50.0; fails = [s0le6] |
| K3 llama/b2_g128_t1 | packed J := 0.5 x fake J of b3_g32_t1 | ranks flip: identical false, tau_b -1, c1 fails | false, -1.0, fail (gov, wiki) |
| K1+K2+K3 via score.py | | hold, both rows not met; llama breakdown names c1_rank and c2_rel_J | as predicted |
| K4 | llama/b3_g32_t1 niah_001 packed row deleted | 1 missing row, all llama criteria fail, no finalize.done; score.py llama 0.0 not met | as predicted |
| K5 llama gov | fake tie (b2 := b3), packed breaks it (0.9 x) | tie-aware identical false, tau_b undefined, c1 fails (argsort would say identical) | false, None, fail |

```
{"check": "K0 complete + finalize.done", "expected": [true, true, true], "actual": [true, true, true], "ok": true}
{"check": "K0 score.py row value = share of passing units, met iff all criteria pass", "expected": {"llama": [0.8571428571428571, false], "qwen3": [0.9, false]}, "actual": {"llama": ["not met", 0.8571428571428571], "qwen3": ["not met", 0.9]}, "ok": true}
{"check": "K6 packed == fake: rel_diff all 0, every criterion passes, finalize.done", "expected": [0.0, true, true], "actual": [0.0, true, true], "ok": true}
{"check": "K6 score.py verdict / rows", "expected": ["promote", "met 1.0", "met 1.0"], "actual": ["promote", {"qwen3": ["met", 1.0], "llama": ["met", 1.0]}], "ok": true}
{"check": "K1 rel_diff jsd_gov", "expected": 0.05, "actual": 0.050000000000000065, "ok": true}
{"check": "K1 rel_diff jsd_wt2", "expected": 0.05, "actual": 0.05, "ok": true}
{"check": "K1 c2 fails, b3_g32_t1 listed", "expected": true, "actual": true, "ok": true}
{"check": "K2 diff_pp json s0le6", "expected": -50.0, "actual": -50.0, "ok": true}
{"check": "K2 c3_json fails s0le6", "expected": ["s0le6"], "actual": ["s0le6"], "ok": true}
{"check": "K3 c1_rank_gov identical / tau_b", "expected": [false, -1.0], "actual": [false, -1.0], "ok": true}
{"check": "K3 c1_rank_wiki identical / tau_b", "expected": [false, -1.0], "actual": [false, -1.0], "ok": true}
{"check": "K123 score.py verdict / rows", "expected": ["hold", "not met", "not met"], "actual": ["hold", {"qwen3": ["not met", 0.8], "llama": ["not met", 0.5714285714285714]}], "ok": true}
{"check": "K123 score.py llama breakdown names the failing criteria", "expected": ["acceptance_c1_rank", "acceptance_c2_rel_J"], "actual": ["acceptance_c1_rank", "acceptance_c2_rel_J"], "ok": true}
{"check": "K4 llama incomplete: 1 missing row (b3_g32_t1/niah), all llama criteria fail, no finalize.done", "expected": [1, {"b3_g32_t1/niah": 1}, false, false], "actual": [1, {"b3_g32_t1/niah": 1}, false, false], "ok": true}
{"check": "K4 qwen3 complete, its criteria as in K0", "expected": true, "actual": true, "ok": true}
{"check": "K4 score.py rows: llama not met, value 0 on every llama unit", "expected": ["not met", 0.0], "actual": ["not met", 0.0], "ok": true}
{"check": "K5 tie in fake, broken in packed: identical / tau_b / pass", "expected": [false, null, false], "actual": [false, null, false], "ok": true}
KNOWN_ANSWER PASS
```

## exec_7 (PI decisions: J = all 512 positions; no predictions block, acceptance = finalize.py acceptance.json)
Code changes: run51.py phase_j: registered value = mean JSD over ALL 512 positions (stride-128 selection, SEL / STRIDE,
value_all512, positions, top1_agree_fp_sel removed); docstring. finalize.py: docstring; INFO of a configuration seen in
several runs is merged (errors concatenated) instead of the last run replacing it. known_answer.py: J mutations use the
smoke5 J rows (LJ = E-0051-smoke5-llama); json / niah / sanity mutations still the smoke4 rows.
J re-run (`--phases j`, same items as smoke4): E-0051-smoke5-qwen3 (gpu0, rc 0, 105 s), E-0051-smoke5-llama (gpu1,
rc 0, 135 s), launched with code_rev 2d975c942526d655 (run51.py as now; finalize.py / known_answer.py changed after and
re-run on these outputs). The superseded smoke4 J rows (3 x 4 lines in rows.jsonl) and j_*.npz (6 x 16 KB) were
removed from results/smoke/raw/E-0051-smoke4-*; their sanity.json and json / niah rows (generation code unchanged) stay.
finalize.py on results/smoke/raw (smoke4 + smoke5), same arguments as exec_6: rc 0, finalize.done (runs smoke4-* +
smoke5-*), per_unit.jsonl 60 lines (36 metric + 24 acceptance rows; no *_all512 rows now). Acceptance
(results/smoke/finalize_out.txt): every criterion passes for both models (c0-c4).

| model / configuration | corpus | J fake | J packed | rel (registered c2, <= 2%) | top-1 disagreements / 512 | first div. step | fake margin there |
|---|---|---|---|---|---|---|---|
| llama / b2_g128_t1 | gov | 0.03300 | 0.03331 | +0.94% | 9 | 37 | 0.125 |
| llama / b2_g128_t1 | wiki | 0.03297 | 0.03316 | +0.57% | 10 | 51 | 0.0 |
| llama / b3_g32_t1 | gov | 0.00641 | 0.00640 | -0.18% | 7 | 6 | 0.0 |
| llama / b3_g32_t1 | wiki | 0.00519 | 0.00519 | +0.03% | 6 | 162 | 0.1875 |
| qwen3 / s0le6 | gov | 0.04062 | 0.04059 | -0.07% | 6 | 76 | 0.0 |
| qwen3 / s0le6 | wiki | 0.05825 | 0.05819 | -0.10% | 9 | 133 | 0.125 |
Expected (sanity): the all-512 values equal exec_6's value_all512 for the same windows (same code path, deterministic);
actual: identical to 5 digits (exec_6 report: 0.03300 / 0.03331, 0.03297 / 0.03316, 0.00641 / 0.00640, 0.00519 /
0.00519, 0.04062 / 0.04059, 0.05825 / 0.05819). FP16 reference non-finite logits: 0. n = 1 window per corpus.

score.py (`python scripts/score.py experiments/E-0051 --results results/smoke`, results/smoke/score_out.txt): verdict
"none", lock_ok true, problems ["no ```predictions block with rows in prereg.md"], checks [] — expected per the PI
decision (acceptance is results/acceptance.json from finalize.py).

Known-answer contrast re-run (code/known_answer.py results/smoke/raw <scratchpad> results/inputs/cfgs.json;
results/smoke/known_answer.txt): KNOWN_ANSWER PASS, all 17 checks. K0 now: both models complete, score.py rows
(scratch copy with a predictions block) llama 1.0 met, qwen3 1.0 met. K1 packed J of llama/b3_g32_t1 := fake x 1.05 ->
rel_diff +0.0500 gov and wiki, c2 fails with b3_g32_t1 listed; K2 diff_pp -50.0; K3 tau_b -1, c1 fails; K4 incomplete
-> no finalize.done; K5 tie broken -> c1 fails; K6 packed := fake -> promote.

## exec_8 (launch_2.md issues 1-3: NaN / undefined values)
Changes: finalize.py: (1) c1: a nonfinite configuration mean J (either mode) makes that model x corpus ranking
`unevaluable` (pass false, `nonfinite_mean_J` names configuration and mode), no rank is computed, and the entry goes
into c4; acceptance.json is always written. (2) c2: iterates over every expected configuration x corpus; a ratio that is
missing, nonfinite or undefined (fake mean J = 0) is listed in `c2_rel_J.undefined` and `fails`; pass needs a finite
ratio <= 2% for all of them. (4) c4 also fails on nonfinite row values (independent of the row 'nan' flag), on the
nonfinite mean J of (1), and on sanity nonfinite values (sanity.json `nonfinite` list, or, for files without it, any
nonfinite number anywhere in sanity.json / info.json sanity); `failing_cfgs` names the configurations.
run51.py phase_sanity: records per layer `nonfinite_packed` / `nonfinite_fake` counts of the compared K / V, and a
`nonfinite` list (by configuration: cache layer, prefill / decode logits per mode, logit max-abs differences); a NaN
rel_mean is no longer hidden by max() in `worst`. Additive only (no change to any scored value); not re-run on GPU
(syntax check only): the smoke's sanity.json files are read by finalize.py's value scan instead.

Known-answer cases added (code/known_answer.py, through finalize.py and score.py on copies of the smoke raw;
results/smoke/known_answer.txt, all 26 checks PASS incl. K0-K6 unchanged):
| case | change | predicted | computed |
|---|---|---|---|
| K7 | llama/b3_g32_t1 gov packed J := NaN, row nan flag 0 | finalize rc 0; c1_rank_gov unevaluable naming (b3_g32_t1, packed), fails; c2 lists b3_g32_t1/gov undefined; c4 fails, failing_cfgs [b3_g32_t1]; per-unit rows c1_rank_gov / c2 gov b3_g32_t1 / c4 = 0; every other criterion and qwen3 as K0 | as predicted |
| K8 | llama/b2_g128_t1 wiki fake J := 0 (packed > 0) | rel_diff None; c2 fails, undefined [(b2_g128_t1, wiki)]; others as K0 (c1_rank_wiki excluded: fake order changed) | as predicted |
| K9 | qwen3/s0le6 sanity decode1_logit_maxabs := NaN with a `nonfinite` entry; llama/b2_g128_t1 sanity.json (old format) layers[0].k.rel_mean := NaN | c4 fails for both, failing_cfgs [s0le6] / [b2_g128_t1]; every other criterion as K0 | as predicted |

Smoke re-finalized on this code (results/smoke/finalize_out.txt, rc 0): every criterion passes for both models, as in
exec_7 (c2 max |rel J| qwen3 0.10%, llama 0.94%; c2 undefined [], c4 sanity_nonfinite [], nonfinite_row_values []);
per_unit.jsonl 60 lines; score.py (results/smoke/score_out.txt): verdict none, lock_ok true, problem "no predictions
block" (PI decision, exec_7). Code hash (exec_8): 5050f5965a874e80bfd905d612774d413cb48e6c031b06a8d443a5b28ce20c19.

## exec_9 (launch_3.md issues 1-4; 2026-12-09)

**Code hash (current, for the pre-launch check):** `aaffe4cf7167a033a71daa057a8b274e0aebcf16f351dc6dace1d372e3264a8e`
(`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0051; equals the code_rev `aaffe4cf7167a033` of
the E-0051-smoke7-* launch lines; code/__pycache__ removed and job.sh now sets PYTHONDONTWRITEBYTECODE=1, so imports no
longer change the hash: E-0051-smoke6-* ran the same code but its second launch saw rev 90f73cbd… from __pycache__).

Changes:
1. J path = the project's eval_loss path (search_tf5 utils/eval.py, prefill_prompt + last_tokens 512 + stride 128):
   run51.py mode_logits prefills L - 512 (last logit kept), then pushes the 512 tokens in 4 chunks of 128 through the cache,
   keeps 1 + 4 x 128 logits and drops the final one -> 512 predictions aligned with the FP16 reference (positions L-513..L-2,
   predicting tokens L-512..L-1; unchanged alignment). Both modes. E-0048's PackedKIVICache raises NotImplementedError on
   multi-token chunks, so packed_ext.PackedCacheX gains update / _update_stride mirroring TF5KIVIFakeCache._update_stride
   (KV_STRIDE_KEEP=1 default: the chunk's own keys stay FP, old FP keys quantised in multiples of R = 128, V keeps the last
   R tokens FP; keep masks applied before quantisation and — as the fake stride path does — after, so stride-quantised keys
   extend k_pre_len). The chunk attends with the standard sdpa over [sink | dequantised packed part | FP part] (the fake
   returns the same layout); the packed GEMV decode kernel is used only for single-token steps (json / niah generation).
   Raises NotImplementedError (no silent fallback) for: KV_STRIDE_KEEP=0, a chunk after decode-flushed keys, sink tokens
   first quantised inside a chunk. Rows record cache `PackedCacheX(stride_updates=4)` / `TF5KIVIFakeCache`.
2. finalize.py c4: sanity 'nonfinite' entries merged as {**x, 'cfg': c} (x already carries cfg; was dict(cfg=c, **x) ->
   TypeError). known_answer K9 now plants phase_sanity's exact record shapes (decode-logit entry dict(cfg, what, value) and
   cache entry dict(cfg, layer, what, nonfinite_packed, nonfinite_fake, rel_mean)).
3. Every JSON finalize.py writes (acceptance.json, metrics.json, finalize.done, per_unit.jsonl, outputs.jsonl) goes
   through jclean (nonfinite -> 'nan' / 'inf' / '-inf' strings, numpy scalars -> Python) and allow_nan=False.
4. Zero common items for a (configuration, task): diff / diff_pp / rel_diff None, ci95_pp [None, None], c3 row
   `undefined: 'no common items'` and fail; coverage / c0 list it under no_common_items and the model is incomplete.
Other unguarded paths found on re-reading the diff, fixed: (a) breakdown.md formatted None diff / CI with :+.5f
(TypeError) -> 'undef'; (b) a non-numeric / missing row value reached np.mean and p - f subtraction (TypeError) -> NaN via
fv(), then named by c1 / c2 / c4; (c) rel_diff from a NaN mean was NaN (finite ratio now required, else None -> c2
undefined); (d) c3 pairwise separation with a nonfinite bootstrap interval -> not counted as separated; (e) r['nan']
KeyError -> r.get('nan', 0).

### Sanity test (J smoke, stride path)
E-0051-smoke7-llama (gpu1, rc 0, 22 s; b3_g32_t1, b2_g128_t1) and E-0051-smoke7-qwen3 (gpu1, rc 0, 22 s; s0le6),
`--phases j`, 1 gov 8K + 1 wiki 2K window each (GPU 0 was busy with E-0053's smoke; both ran on GPU 1, sequentially).
Expected: packed J within 2% of fake (registered c2), same 512 aligned positions, stride path taken in packed mode.
Tolerance: |rel| <= 0.02. Actual: packed per-token JSD, log p(top-1) and top-1 are BIT-IDENTICAL to fake on all 6
windows (max |diff| 0.0; rel_diff 0.00%); packed rows show `PackedCacheX(stride_updates=4)`. PASS.

| model / cfg | corpus | mean J (both modes) | J by 128-token chunk 1-4 | top-1 = FP16 |
|---|---|---|---|---|
| qwen3 / s0le6 | gov | 0.04237 | 0.0460 0.0491 0.0336 0.0408 | 0.832 |
| qwen3 / s0le6 | wiki | 0.06063 | 0.0509 0.0669 0.0624 0.0623 | 0.795 |
| llama / b3_g32_t1 | gov | 0.00874 | 0.0067 0.0100 0.0093 0.0090 | 0.904 |
| llama / b3_g32_t1 | wiki | 0.00699 | 0.0058 0.0084 0.0070 0.0068 | 0.918 |
| llama / b2_g128_t1 | gov | 0.03687 | 0.0313 0.0368 0.0353 0.0441 | 0.836 |
| llama / b2_g128_t1 | wiki | 0.03678 | 0.0434 0.0354 0.0353 0.0330 | 0.813 |

(exec_7's single-token path gave fake J 0.04062 / 0.05825 (qwen3), 0.00641 / 0.00519, 0.03300 / 0.03297 (llama) and
packed -0.18% .. +0.94% from fake on the same windows.)

### Production scorer on the smoke (raw = smoke4 sanity / json / niah + smoke7 J)
finalize.py: rc 0, finalize.done (runs smoke4-*, smoke7-*; 36 rows), per_unit.jsonl 60 lines, every criterion passes for
both models (c2 max |rel J| 0.0 on both; llama c1 tau_b 1.0; qwen3 1 configuration). score.py: verdict "none", lock_ok
true, problems ["no ```predictions block with rows in prereg.md"] (expected, PI decision exec_7).

### Known-answer contrast (results/smoke/known_answer.txt): KNOWN_ANSWER PASS, 29 / 29 checks
K0-K9 as before (K1 rel_diff +0.0500 on both corpora; K2 diff_pp -50.0; K3 tau_b -1; K4 1 missing row -> llama
incomplete; K5 tie -> c1 fails; K6 packed := fake -> promote; K7 NaN J -> unevaluable c1, c2 undefined, c4; K8 fake J 0 ->
c2 undefined; K9 sanity NaN in the exact phase_sanity shape -> c4 fails naming s0le6 / b2_g128_t1). New: K10 fake keeps
only json_000, packed only json_001 for llama/b3_g32_t1 -> finalize rc 0, diff / diff_pp None, n_paired 0, c3_json fails
with 'no common items', 2 missing rows, no_common_items ['b3_g32_t1/json'], every llama criterion fails, no
finalize.done, qwen3 as K0. New: every case's acceptance.json, metrics.json, finalize.done, per_unit.jsonl and
outputs.jsonl parse with NaN / Infinity rejected (K7 and K9 contain NaN inputs).
