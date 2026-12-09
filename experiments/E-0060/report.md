status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0060

**Result:** 15 of the 18 task × config cells are inside the registered threshold; 3 are outside.
- Threshold: the paired 95% interval holds 0 **and** |diff| ≤ 2 pp.
- The 3 cells outside:

  | task | config | stored A100 | gs15 | diff |
  |---|---|---|---|---|
  | icl_banking77 | band_5.762_00 | 0.74 | 0.78 | +4 pp |
  | json_kv | band_5.762_02 | 0.82 | 0.90 | +8 pp |
  | kilt_nq | band_5.762_00 | 0.36 | 0.33 | −3 pp |

- **Inside in every config:** kilt_hotpotqa, plus the FP16 cells on icl_banking77 / icl_clinic150 (n = 50 each).
- **Prereg action, as written:** "any task out → that task's pool is re-measured on gs15 before any score is judged on it". This applies to **icl_banking77, json_kv and kilt_nq**. kilt_hotpotqa (4 configs) is within.
- **Scope (r1):**
  - Configs: knap7 and band_5.762_00/01/02. Source: E-0022 p1, A100-SXM4-80GB, tf4.51.3, `e0013_score2.py --w_method awq --seed 0`, 100 items per task.
  - FP16: the A100 `fp16_50` run, 50 items per ICL task.
  - Not covered: s0le6, LongBench, TREC.
  - gs15 stack: RTX PRO 6000 Blackwell, transformers 5, sdpa, bf16, the same unchanged scorer.
- **Prompts:** byte-identical on all 500 items.

## Milestones
- [x] **Code written** (`code/`):
  - `build_inputs.py`, `fp16_items.py`: item / prompt rebuild and the hash check.
  - `score60.py`: unchanged tf5 `tests/rloop/e0013_score2.py` + HELMET copy + run_awq tf5 shim.
  - `run_cfg.sh`, `job.sh`, `launch.sh`: job launch.
  - `finalize.py`, `finalize.sh`: pairing, intervals, per_unit / outputs / metrics.
  - `known_answer.py`, `smoke_check.py`, `analyze.py`: checks and output analysis.
- [x] **Sanity test:**
  - **500/500 input_sha256 equal.** E-0022: 400/400. FP16: 100/100.
  - All 5 arch hashes equal the stored ones.
  - Logit sanity (replacement, Deviation 1): top-1 equal 4/4; within 0.1 nats on 2/4 (max 0.134).
- [x] **Smoke through the production scorer:**
  - 6 pairs, all with equal scores.
  - Known-answer contrast passes.
  - Code hash at smoke `8328f4c2072d9899dec95e10079b36c5c28b5656f09bd06ba29d93ae10c23227`.
  - Details: `results/smoke/smoke.md`.
- [x] **Full run:**
  - `E-0060-full-knap7`, `-band_5.762_00`, `-fp16` on GPU 0; `-band_5.762_01`, `-band_5.762_02` on GPU 1.
  - Launched 06:44 UTC; all ended rc 0 by 07:27.
  - Code rev `8328f4c2…`.
  - Device wall time about 1.45 GPU-h on GPUs 0+1, plus about 0.25 for the smokes. Budget: 3.
- [x] **Done:**
  - `code/finalize.sh` → `results/per_unit.jsonl`, `results/outputs.jsonl` and `results/metrics.json` (1,700 pairs), and `results/finalize.done`.
  - `python scripts/score.py experiments/E-0060 --out experiments/E-0060/verdict.json`: verdict `none`, lock_ok true. The only problem is "no ```predictions block": this is an engineering prereg and has none.
  - Final code hash (with `analyze.py`, added after the run): `b110cd5a5165e7cedcf8126e80139864978a6c28355b5060a0da7282d909f3f3`.

## Calls
- 2026-12-09 · exec_1: blocked, login node unreachable (see the git history of this file).
- 2026-12-09 · exec_2:
  - Rebuilt every stored item's prompt from the HELMET pool and checked the hashes (CPU jobs `E-0060-build`, `E-0060-fp16items`).
  - Smoke: `E-0060-smoke-knap7` failed on the tf5 run_awq bug; `E-0060-smoke2-knap7` and `E-0060-smoke2-fp16` passed after the shim.
  - Ran the 5 full jobs, finalized, ran score.py, analysed the outputs.
  - Files changed: everything under `experiments/E-0060/` (code/*, results/*, jobs.jsonl, report.md, verdict.json).
  - Asset files: `/SSD/actquant_rloop/E-0060/panel_e22.jsonl` and `panel_fp16.jsonl` (36 MB).
  - Nothing else outside E-0060 was changed. The tf5 tree was not edited.

## Breakdown and outputs

### Table per task × config (`results/metrics.json`)
- diff = gs15 − A100.
- CI = Tango score 95% interval for paired proportions. McNemar p = exact.
- agree = same score. text = identical output text. ids = identical gen_ids. top1 / top20 = first generated token's top-1 equality / top-20 id overlap.

| task | config | n | A100 | gs15 | diff | 95% CI | A100-only / gs15-only | McNemar p | agree | text | ids | top1 | top20 | within |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icl_banking77 | knap7 | 100 | 0.84 | 0.85 | +0.01 | [−0.027, +0.054] | 0 / 1 | 1.00 | 0.99 | 0.99 | 0.99 | 1.00 | 0.93 | yes |
| icl_banking77 | band_00 | 100 | 0.74 | 0.78 | **+0.04** | [+0.002, +0.098] | 0 / 4 | 0.125 | 0.96 | 0.94 | 0.94 | 1.00 | 0.91 | **no** |
| icl_banking77 | band_01 | 100 | 0.79 | 0.79 | 0.00 | [−0.037, +0.037] | 0 / 0 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 0.94 | yes |
| icl_banking77 | band_02 | 100 | 0.79 | 0.81 | +0.02 | [−0.018, +0.070] | 0 / 2 | 0.50 | 0.98 | 0.97 | 0.97 | 1.00 | 0.92 | yes |
| icl_banking77 | fp16 | 50 | 0.88 | 0.88 | 0.00 | [−0.071, +0.071] | 0 / 0 | 1.00 | 1.00 | 1.00 | – | – | – | yes |
| icl_clinic150 | fp16 | 50 | 0.96 | 0.96 | 0.00 | [−0.071, +0.071] | 0 / 0 | 1.00 | 1.00 | 1.00 | – | – | – | yes |
| json_kv | knap7 | 100 | 0.99 | 0.99 | 0.00 | [−0.037, +0.037] | 0 / 0 | 1.00 | 1.00 | 0.54 | 0.54 | 1.00 | 0.93 | yes |
| json_kv | band_00 | 100 | 0.75 | 0.76 | +0.01 | [−0.071, +0.092] | 7 / 8 | 1.00 | 0.85 | 0.12 | 0.12 | 0.99 | 0.92 | yes |
| json_kv | band_01 | 100 | 0.84 | 0.86 | +0.02 | [−0.048, +0.092] | 4 / 6 | 0.75 | 0.90 | 0.28 | 0.28 | 1.00 | 0.95 | yes |
| json_kv | band_02 | 100 | 0.82 | 0.90 | **+0.08** | [+0.008, +0.162] | 3 / 11 | 0.057 | 0.86 | 0.27 | 0.27 | 1.00 | 0.94 | **no** |
| kilt_hotpotqa | knap7 | 100 | 0.42 | 0.43 | +0.01 | [−0.027, +0.054] | 0 / 1 | 1.00 | 0.99 | 0.84 | 0.84 | 0.93 | 0.91 | yes |
| kilt_hotpotqa | band_00 | 100 | 0.35 | 0.35 | 0.00 | [−0.053, +0.053] | 2 / 2 | 1.00 | 0.96 | 0.63 | 0.63 | 0.89 | 0.93 | yes |
| kilt_hotpotqa | band_01 | 100 | 0.36 | 0.37 | +0.01 | [−0.037, +0.061] | 1 / 2 | 1.00 | 0.97 | 0.73 | 0.73 | 0.93 | 0.93 | yes |
| kilt_hotpotqa | band_02 | 100 | 0.35 | 0.33 | −0.02 | [−0.076, +0.028] | 3 / 1 | 0.63 | 0.96 | 0.67 | 0.67 | 0.94 | 0.94 | yes |
| kilt_nq | knap7 | 100 | 0.39 | 0.39 | 0.00 | [−0.053, +0.053] | 2 / 2 | 1.00 | 0.96 | 0.71 | 0.71 | 0.90 | 0.92 | yes |
| kilt_nq | band_00 | 100 | 0.36 | 0.33 | **−0.03** | [−0.095, +0.027] | 5 / 2 | 0.45 | 0.93 | 0.68 | 0.68 | 0.87 | 0.93 | **no** (|diff| > 2 pp) |
| kilt_nq | band_01 | 100 | 0.39 | 0.37 | −0.02 | [−0.076, +0.028] | 3 / 1 | 0.63 | 0.96 | 0.65 | 0.65 | 0.94 | 0.93 | yes |
| kilt_nq | band_02 | 100 | 0.44 | 0.43 | −0.01 | [−0.068, +0.044] | 3 / 2 | 1.00 | 0.95 | 0.52 | 0.52 | 0.87 | 0.94 | yes |

**Pooled over the 4 E-0022 configs**, per task (n = 400):

| task | A100 → gs15 | diff | 95% CI | A100-only / gs15-only | McNemar p |
|---|---|---|---|---|---|
| icl_banking77 | 0.790 → 0.8075 | +0.0175 | [+0.008, +0.036] | 0 / 7 | 0.016 |
| json_kv | 0.850 → 0.8775 | +0.0275 | [−0.003, +0.060] | 14 / 25 | 0.11 |
| kilt_hotpotqa | 0.370 → 0.370 | 0.000 | [−0.019, +0.019] | 6 / 6 | 1.0 |
| kilt_nq | 0.395 → 0.380 | −0.015 | [−0.040, +0.008] | 13 / 7 | 0.26 |

- **The two "no" cells driven by the interval** (banking77 band_00, json_kv band_02):
  - The asymptotic Tango interval excludes 0, but the exact McNemar test does not reject (p = 0.125 and 0.057).
  - Both are out on the |diff| > 2 pp criterion anyway.
- **icl_banking77:** every discordant item (7 of 400) is gs15-correct. Pooled, the exact McNemar p is 0.016.
- **kilt_nq band_00:** its interval holds 0. It is out on |diff| = 3 pp alone.

### Divergence types in the outputs (`results/analysis.json`, `code/analyze.py`)
- Types:
  - identical = same gen_ids.
  - same_parsed = gen_ids differ but the parsed answer is equal.
  - first_token = the first generated token differs.
  - later_in_answer = the first difference is at position ≥ 1 and the parsed answer differs.

| task (4 configs, 400 items) | identical | same_parsed | first_token | later_in_answer | discordant items (score differs): their types |
|---|---|---|---|---|---|
| icl_banking77 | 389 | 0 | 0 | 11 | 7: all later_in_answer (the label digits after the shared " " token) |
| json_kv | 121 | 213 | 1 | 65 | 39: 38 later_in_answer (one-character changes inside the copied uuid), 1 first_token |
| kilt_hotpotqa | 287 | 38 | 30 | 45 | 12: 9 later_in_answer, 2 first_token, 1 same_parsed |
| kilt_nq | 256 | 48 | 43 | 53 | 20: 9 first_token, 8 later_in_answer, 3 same_parsed |

- FP16 (icl_banking77, icl_clinic150): 100/100 output texts identical. No gen_ids or logits are stored for this run.
- **json_kv** generates 100 tokens on both stacks (hit max on every item). The first divergent token's median position is 36–37, i.e. mostly after the answer. That is why text identity is low (0.12–0.54) while answer agreement is high (0.85–1.00).
- **Signals.** Median A100 top-1/top-2 margin of the first generated token, discordant items vs the rest:
  - kilt_hotpotqa: 0.5 vs 2.25. Share with margin < 1: 0.67 vs 0.26.
  - kilt_nq: 0.875 vs 1.875. Share < 1: 0.50 vs 0.29.
  - banking77 and json_kv: the first token is the shared leading space / quote, with margin 6–17. Their flips happen at later tokens, whose logits were not stored on A100.
- **First-token logits.**
  - Top-1 id agreement is 1.00 on banking77 / json_kv (0.99 on json_kv band_00) and 0.87–0.94 on the KILT tasks.
  - Top-20 id overlap is 0.91–0.95.
  - Mean |Δ logit| of the A100 top-1 token: 0.13–0.30 on banking77, 0.44–1.88 on json_kv, 0.39–1.16 on KILT.

### Examples (quoted from `results/outputs.jsonl`)
- **icl_banking77 band_5.762_00** (gs15 wins, 4/4 discordant go this way):
  - "how long will it take to get my refund", gold 12: A100 `" 19"` (wrong), gs15 `" 12"` (right). First token " " is the same on both (margins 10.375 / 10.125); they diverge at token 2.
  - "i lost my card", gold 50: A100 `" 25"`, gs15 `" 50"`.
- **json_kv band_5.762_02:**
  - gs15 win, gold `32928084-f142-47ea-8dac-f3d4885c1a4a`: A100 `" 32928084-f142-4d7c-8dac-…"`, gs15 exact. Diverges at token 15.
  - A100 win, gold `cd3f59f3-0e4c-4eb5-9fa1-dc6157b5606d`: gs15 `" cd3f59f3-0e4c-4e21-9fa1-…"`. Diverges at token 14. First-token margins 7.75 / 7.0.
- **kilt_nq band_5.762_00:**
  - A100 win, "when did the cubs won a world series": A100 `" 1901, 1907, 1909, 1"` (substring hit), gs15 `" [the answer should be a single phrase, not a sentence.]\nAnswer: 190"`. The first token differs (ids 220 vs 508); A100 margin 0.75.
  - gs15 win, "when does the 2017 college football season end": A100 "…ended on December 1, 2017", gs15 "…on December 9, 2017". Diverges at token 13.
- **kilt_hotpotqa knap7** (the only discordant item): "which mall … has had more owners", gold Viaport Rotterdam: A100 `" Wilton Mall"`, gs15 `" Viaport Rotterdam"`. The first token differs; margin 0.375 on both.

### Per-level table from score.py
- score.py produced no rows (no predictions block), so the table above (finalize.py) is the per-level breakdown.
- `results/per_unit.jsonl` carries `by: {task, config, stack}` for every unit.

## Deviations from the prereg
1. **Logit sanity replaces the registered FP16 gold log-prob check.**
   - Registered: FP16 gold log-prob of 4 stored items within 0.1 nats.
   - Not possible locally: no FP16 logits and no gold log-probs are stored.
   - Ran instead: for 4 knap7 items, the stored first-token top-20 logits (A100) against gs15, renormalised over the shared ids.
   - Result: top-1 4/4 equal; within 0.1 nats 2/4 (json_kv 0.0001, banking77 0.0000, hotpotqa 0.101, nq 0.134).
   - The full run went ahead because prompts and configurations are byte-identical: the gap is the cross-stack drift being measured. Effect on the win / kill comparison: none (there are no such rows); the task × config table decides.
2. **tf5 shim for on-the-fly AWQ.**
   - On transformers 5, `search_tf5/quant/awq_utils/pre_quant.py:184` (`inps = layer(inps, **layer_kwargs)[0]`) takes calibration sample 0, because the decoder layer no longer returns a tuple. Smoke 1 crashed at layer 1.
   - `code/score60.py` makes Qwen3DecoderLayer return `(hidden,)` only while run_awq runs. Generation uses the unpatched layer.
   - Used the `awq` path (as the stored E-0022 rows) rather than the precomputed `awq_table` path the prereg's "E-0038 / E-0051 path" wording points to.
3. **FP16 items.** The stored FP16 run drew its own 50 rows (pred_helmet max_test_samples=50), not HELMET-200 rows 0..49; unit ids are `h50:<i>`. The FP16 arm also went through on-the-fly AWQ (16-bit everywhere, so no weight quantization), as e0013_score2 does for any config.
4. **Interval.** Binary scores use the Tango score interval (prereg: "McNemar / Tango"), with the exact McNemar p alongside. No continuous metric occurred, so the bootstrap was not used.
5. **Jobs ran concurrently on the same GPU:** 3 processes on GPU 0, 2 on GPU 1, all on the assigned GPUs.

## Problems / what a fix round needs
- **The prereg action names icl_banking77, json_kv and kilt_nq for re-measurement on gs15.** That is the next engineering prereg's scope (PI); nothing was run for it here.
- **Shared tf5 bug.** `search_tf5/quant/awq_utils/pre_quant.py:184` is broken under transformers 5 for every `--w_method awq` run. Any other experiment that builds weights through that path (e.g. E-0062 `score62.py` uses `method={'w': ['awq']}`) will crash the same way unless it is patched.
- **Not covered by r1:** s0le6 (no stored outputs anywhere reachable), LongBench, TREC, and 200-item FP16. These wait for the login node (exec_1 report).

## Cleanup
- **Deleted:**
  - My scratch files under /tmp/claude-0/s/568508838145/scratchpad: the known-answer synthetic rows (`ka/`, under 1 MB) and a report backup.
  - The failed first smoke's raw outputs (`results/smoke/raw` before the rerun). Its log is kept.
- **No background process is left.** All E-0060 jobs exited; the first build process, which had a 15-min timeout, was stopped by its exact pid.
- **Left on purpose:**
  - `/SSD/actquant_rloop/E-0060/panel_e22.jsonl` and `panel_fp16.jsonl` (36 MB): the inputs `launch.sh` / `run_cfg.sh` read; needed to re-run or audit.
  - `results/` (8 MB: raw gs15 rows, per_unit, outputs, metrics, analysis, logs, smoke).
  - **HF datasets json caches** under `/SSD/huggingface/datasets/json/`, written by my build job between 06:06 and 06:15: `default-8e9a2b9f4ea59979` (22 MB), `default-91371b11e6281888` (43 MB), `default-b5c705193fefce1f` (513 MB), `default-82ec66c0b2f8588b` (1.1 GB), `default-7713674494bb5fdf` (43 MB), about 1.7 GB in total.
    - Not deleted because E-0062 is running with the same `HF_DATASETS_CACHE` and the same HELMET data files and may be reading them. These caches are keyed by data-file fingerprint and shared.
    - They can be deleted once E-0062 has ended.
