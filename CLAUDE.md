# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Neural Architecture Search (NAS) framework for LLM quantization**. It
searches per-layer mixed-precision configurations along several axes
simultaneously, using surrogate-model-guided multi-objective optimization
(NSGA2 + Pareto archive):

- **Weight bits** — per-linear (q/k/v/o, gate/up/down) bit-width (HQQ / AWQ / GPTQ / QEFT)
- **KV-cache bits + group size** — per-layer `(bits, group_size)` for K and V (KIVI backend)
- **KV channel pruning (ThinK)** — per-layer `head_dim` channels removed for K and V

Quality is measured as **JSD** to the FP16 teacher (KLD / cross_entropy / PPL also
supported); complexity objectives (`comp_obj`) are chosen from `wbits`, `kvbits`,
`kbits`, `vbits`, `kvdim`, `kdim`, `vdim`, `eff_kvbits`, `eff_kbits`, `eff_vbits`,
`memory`.

## Running Scripts

All main scripts are launched via `accelerate launch`; see `scripts/` for the
canonical, fully-parameterized shell wrappers (these are the source of truth for
flags and paths). Representative invocations:

```bash
# 1) Per-axis NAS search (search.py / scripts/search.sh)
#    Run once per axis (W, KV-bits, KV-dim) with the matching --comp_obj.
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 --num_machines=1 --main_process_port=12345 \
  search.py --gpu_id 0 --model_path /SSD/huggingface/meta-llama --model_name Llama-3.1-8B-Instruct \
  --config config/llama.json \
  --w_method hqq --kv_method kivi think --quant_model_paths "2bit_path 3bit_path 4bit_path" \
  --w_bits 2 3 4 --k_bits 2 3 4 --v_bits 2 3 4 \
  --w_group_size 128 --k_group_size 32 64 128 --v_group_size 32 64 128 \
  --k_quant_scheme channel --v_quant_scheme token \
  --k_pruning_dim 0 16 32 48 64 --v_pruning_dim 0 16 32 48 64 \
  --comp_obj wbits kvbits kvdim --comp_obj_min 2 2 64 --comp_obj_max 4 5 128 \
  --metric loss --loss_func jsd --predictor rbf \
  --iterations 200 --n_doe 100 --n_iter 50 --ga_pop_size 40 \
  --stride 128 --prefill_prompt --last_tokens 512 --save path/to/save

# 2) Two-stage post-search
#    Stage 1 — sample the joint combo space + write results.csv (sample_surrogate.py)
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 --main_process_port=12345 \
  sample_surrogate.py --model_path ... --model_name Llama-3.1-8B-Instruct --config config/llama.json \
  --w_expr <W iter_N.stats> --kv_expr <KV iter_N.stats> --kvdim_expr <KVdim iter_N.stats> --expr_front \
  --quantile_sample "metric_w#0.0,0.1,0.5,0.9,0.99 ..." --random_sample 50 \
  --datasets wikitext2 --metric loss --loss_func jsd --save path --results_csv_file results.csv
#    Stage 2 — fit surrogate, pick final arch under COMP_OBJ, evaluate + benchmark (post_search.py)
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 --main_process_port=12345 \
  post_search.py --model_path ... --model_name Llama-3.1-8B-Instruct --config config/llama.json \
  --w_expr ... --kv_expr ... --kvdim_expr ... --expr_front \
  --sample_path path/results.csv --surrogate ard_gp --ard_kernel matern32 \
  --comp_obj wbits kvbits kvdim --comp_obj_min ... --comp_obj_max ... -n 5 \
  --metric loss ppl --loss_func jsd \
  --loss_datasets wikitext2 --loss_seqlen 2048 --loss_stride 128 \
  --loss_prefill_prompt --loss_last_tokens 512 \
  --ppl_datasets wikitext2 c4 --ppl_seqlen 2048 \
  --longbench --ruler ...

# 3) Loss/PPL ↔ LongBench/RULER correlation harness (correlation.py)
#    --mode sample writes archs.csv; --mode eval evaluates one --idx; aggregate offline.
```

## Architecture

### Per-axis Search (`search.py`)

`SearchThink` drives the NAS loop (one run per axis; archives combined later):
1. **DOE** — sample `n_doe` archs, evaluate via `LlamaEvaluator.eval`
2. **Surrogate fit** — `_fit_predictor` trains a predictor (default `rbf`) on the
   evaluated `(encoded_arch, metric)` pairs
3. **NSGA2 candidate generation** — `AuxiliarySingleLevelProblemThink` finds
   Pareto-optimal candidates (predicted metric vs. each `comp_obj`), with
   `comp_obj_min/max` enforced as constraints
4. **Subset selection** — `SubsetProblem` GA picks `n_iter` diverse candidates
5. Repeat for `--iterations`; each iter dumps `iter_<it>.stats` (the archive,
   hypervolume, surrogate fit stats, and **per-objective Pareto front-coverage**).
   `--debug` also saves per-iter scatter plots.

`metric/loss_func` knobs: `--metric loss --loss_func jsd` is the standard search
objective; `--stride/--prefill_prompt/--last_tokens` select the answer-phase
JSD measurement (see `analysis/answer_stride` and the v5 protocol below).

### Two-stage Post-search (`sample_surrogate.py` → `post_search.py`)

The final architecture is chosen by combining the per-axis archives, **not** by a
single joint search:
- **`sample_surrogate.py` (stage 1)** — load per-axis archives
  (`--w_expr/--kv_expr/--kvdim_expr/--eff_kv_expr`, optionally `--expr_front` to
  keep only each archive's Pareto frontier), sample the joint combo space
  (`--quantile_sample` anchors + `--random_sample` / coverage-NSGA2 extras),
  evaluate each, and write `results.csv` (the surrogate training data).
- **`post_search.py` (stage 2)** — fit a surrogate from `results.csv`
  (`--surrogate`, see below), re-rank the full combo space, select final arch(s)
  under `--comp_obj_min/max`, then evaluate + run benchmarks. Without
  `--sample_path`, falls back to the additive combined metric or, for separable
  single-axis `comp_obj`, a **per-axis-argmin** combination (no Σ of cross-reference
  JSDs). **NOTE: `--prefer` (ASF) and `--high_tradeoff` final picks are disabled
  in the code**; selection is per-axis-argmin or plain top-`n`.

`results.csv` layout: `n_comp` complexity rows, then one measured-metric row per
`--datasets`, then the combined-predicted row, then `n_axes` per-axis search-metric
rows (see `post_search.load_sample_csv`).

**Named metrics (`utils/metric_specs.py`) — the ONE registry.** `GROUPS` +
`METRIC_TASKS` (87 names: `wt2_jsd_pp512_s32`, `gov_jsd_pp128_s32`, `c4_ppl`, …)
live here; `correlation.py` imports them under their original names and
`post_search.py --metric_tasks <name>...` resolves the same ones, so a number
reported by one script IS the number reported by the other. **The wrapper scripts
name the same metrics** (`scripts/metric_task.sh` + `metric_specs.task_knobs`):
`METRIC_TASK=<name>` in `search.sh` / `second_search.sh` / `second_search_new.sh`
resolves the name into that script's own knobs
(`DATASET/USE_CHAT_TEMPLATE/N_SAMPLE/SEQLEN/MIN_SEQLEN/METRIC/LOSS_FUNC/STRIDE/
PREFILL_PROMPT/LAST_TOKENS/SCORE/USE_KEY_TOKEN` + the key-token protocol, whose
`kt_eval-<evaluator>_tgt-<model>` archive root is DERIVED from the name and
verified before any GPU work) via `python -m utils.metric_specs --shell <name>`. **`METRIC_TASK=auto:<correlation pool>`** picks the
objective per model before search: run `python -m utils.bench_calib --recommend
save/correlation/<pool> [--chat_only]` once after that model's correlation_eval (it
scores every search-legal name by held-out front + band RULER regret and writes
`save/metric_recommend/<pool>.json` — not inside the pool, which Docker leaves
root-owned), then `metric_task.sh` resolves `auto:` to the plain name, refusing a
recommendation made for another model or for a since-edited registry definition.
The stamp records `"source": "auto:<pool>"`. See tests/bench_selection_regret.py
findings 26-29. **`kind='token_stats'` tasks** (`*_tok_*`, correlation.py only)
measure their JSD twin and also write per-token diagnostics
(`utils/eval.TOKEN_STAT_FIELDS`: jsd, KL, student/teacher CE, teacher margin +
entropy, student margin on the teacher's top-2, flip, top-5 TV) to
`<measure dir>/token_stats/<name>/<idx>.npz`, so metric variants are scored
offline without another GPU pass (finding 37).
**The resolution is shell-only by design: `search.py` / `second_search*.py` take
raw knobs and know nothing about metric names.** One lookup then feeds BOTH the
arg list and the SAVE-dir tags, so the measurement and the directory name cannot
disagree — `METRIC_TASK=wt2_jsd_pp512_s128_chat` reproduces search.sh's hand-set
defaults' dir name byte-for-byte, and an empty `METRIC_TASK` leaves all three
scripts byte-identical to their pre-registry behaviour. A knob set by hand next
to a `METRIC_TASK` is OVERRIDDEN by the name and every override is PRINTED as
`KNOB: old -> new` (they are alternatives, not layers — to keep a hand-set knob,
clear `METRIC_TASK`). The name + `spec_sha8` are written to
`<SAVE>/metric_task.json`; the resolved protocol itself is in `iter_<it>.stats`
as before (`protocol_dict`). The 2nd-stage scripts pass `--loss_only`, which
refuses PPL and key-token names: both call `evaluator.eval(..., 'loss')` and
neither they nor `utils/awq_pool`'s worker is handed a key-token archive, so
those names are refused with the reason rather than approximated (measure them
with correlation.py / post_search.py). Custom-loader tasks
(`kind=needle_*`/`gsm8k_unpad_pp`) are rejected as in post_search, and a task
that scores a window with NO prefill (e.g. `gov_jsd_lt128`) is tagged `_lt<N>`
and gets `--last_tokens` passed, which the legacy path ties to
`--prefill_prompt`. A **group** owns the
data side (datasets / n_sample / seqlen / min_seqlen / last_tokens / use_key_token
/ optional `sides` — everything the pre-masked FP-teacher `dense_logits` depend
on); a **task** owns
the forward side (metric / loss_func / stride / prefill_prompt). Tasks sharing a
group share one teacher pass. **PPL-only groups** (`loss_func='cross_entropy'` +
`sides=('test',)`) therefore cost NO FP-teacher pass and no train-loader build —
that is what makes the long-window PPL families cheap: `{wt2,c4}_ppl_sl8192`,
`gov_ppl`/`gov_ppl_sl2048`, and the LongBench long-DOCUMENT corpora
`nqa_ppl*` / `qmsum_ppl*` (`utils/data.get_longbench_ppl`, dataset key
`longbench:<subset>`; raw `context`, not the prompt template — a subset
qualifies when its context is ONE coherent document, so narrativeqa/qmsum yes,
multi-hop and passage_* no). **Long-document corpora SELECT documents** (shuffle → keep the
first n that clear the window), so they are governed by two module constants:
`LONG_DOC_N_SAMPLE = 128` (the default doc count; the JSD groups B/B_pp/C stay
at 8 because dense_logits scale with n — 268 GB at n=128 full-sequence — use the
opt-in `gov_jsd_pp128_s32_n128_sl8192` for a 128-doc long JSD) and
`LONG_DOC_DATA_SEED = 0`, applied as a group-owned `data_seed` that overrides the
run's `--seed` for document selection ONLY, so a metric name always means the
same documents. Each long-doc corpus spans 2048 and 8192 (domain is separable
from length: at 2048 they line up with wt2/c4's own window; 4096 was a pure
midpoint and was dropped); 16384 is deliberately absent (narrativeqa-only, and eval_ppl materialises 16384×vocab
logits plus a `.contiguous()` copy). Cost per long-doc task = n_sample×seqlen
forward tokens (0.26M @2048 … 1.05M @8192), and an answer-phase variant costs
the same as its base since the prefill dominates — for scale, the benchmarks
this correlates against measure 28.6 / 150.1 / 282.7 min per idx (RULER /
LongBench / LongBench-E medians over 654/459/659 recorded runs).
Every PPL corpus × window also carries the answer-phase task
`<base>_pp128_s32` (generated from `_PPL_BASES`, not spelled out) next to its
full-sequence base; the decode-tight loss window is `*_pp32_s8` (prefill + 32 tokens in 8-token
chunks). Helpers: `resolve_tasks` (names → tasks),
`groups_for`, `precompute_groups` (ONE FP pass for every group, CPU-parked;
`tasks=` restricts it to the (group, dataset) pairs actually consumed — a PPL-only
request on a jsd group would otherwise build a full-sequence 67 GB set nobody
reads), `apply_group` (point an existing evaluator's data side at a group — no
model rebuild, `LlamaEvaluator.__init__` untouched), `run_task` (measure one task
on one dataset). post_search rejects the custom-loader tasks (`kind=needle_*` /
`gsm8k_unpad_pp`): those need correlation.py's own loaders.

**Per-metric protocol (`--loss_*` / `--ppl_*`) — the anonymous fallback; post_search
has NO shared data knobs.** Used when `--metric_tasks` is empty (a one-off
combination not worth a registry name). `loss` (JSD/KLD/CE) reads `train_loaders`, `ppl` reads `test_loaders`, so
each metric is configured on its own: **data** protocol
`--{loss,ppl}_datasets/_seqlen/_min_seqlen/_n_sample/_data_batch_size` (consumed by
`LlamaEvaluator.__init__`) and **forward** protocol
`--{loss,ppl}_stride/_prefill_prompt/_last_tokens` (resolved per call by
`utils/func.py::metric_protocol`). `--datasets/--seqlen/--min_seqlen/--n_sample/
--data_batch_size/--stride/--prefill_prompt/--last_tokens` are **gone from
post_search** (they forced long-context JSD and standard-window PPL to share one
protocol); `search.py`/`sample_surrogate.py`/`correlation.py` keep them since they
measure a single metric, and `metric_protocol` falls back to them for those callers.
`0` means OFF (`stride` → single pass, `last_tokens` → whole sequence) since the CLI
cannot pass `None`. Typical use: gov_report long-context JSD (8192 tok, answer window
512) **and** standard wikitext2/c4 PPL (2048 tok, full window) for the same arch in
ONE run. Gotchas: every `--metric` needs its side's `_datasets` (hard error, was a
silent empty result); `--loss_last_tokens` also masks the FP-teacher `dense_logits`
(gov_report 8×8192 ≈ 1 GB at 512, ≈ 16.8 GB unmasked) and a mismatched loss window is
a hard error; `--logit_dataset` is a subset of `--loss_datasets` and naming a non-loss
dataset raises instead of silently measuring zero JSD. `metric_protocol` also drives
`configure_model_cache`, so a full-window PPL runs the single-shot
`quant_kv_output=True` path while the answer-phase JSD runs the real cache path.

**Teacher-logit placement (`--dense_logits_device`, post_search default `cpu`).**
`dense_logits` is `n_sample × last_tokens × vocab` fp16 — 1.0 GB for gov_report
8×512 but **16.8 GB** for wikitext2 128×512 — and used to live on the GPU next to
the quant model for the whole run. `get_logits(store_device='cpu')` now parks each
masked tensor on the CPU *as it is produced* (so it never piles up on the GPU even
during the teacher pass) and `utils/eval.py::_dense_seq` uploads the one sequence
eval_loss needs, on the student logits' own device (correct under a sharded
`device_map`; a no-op when both are already on the GPU). Opted into by the two "measure a handful of archs, then
benchmark" entry points — `post_search.py` and `awqgptq.py` (both default `cpu`).
The evaluator kwarg defaults to `None` = GPU, so `search.py` / `baseline_search.py` /
`second_search.py` / `sample_surrogate.py` / `utils/awq_pool.py` are untouched: they
evaluate thousands of archs against a small wikitext2 reference and should not pay an
H2D copy per eval. `correlation.py` already offloads on its own (it converts after the
teacher pass via `_move_all_dense_logits_to_cpu`); its `_LazyGpuList` is now an alias
of `utils/eval.LazyGpuList`. New code just uses `store_device`.

**Per-example benchmark dumps.** RULER and LongBench both persist the GENERATION
of every sample, not just the aggregate: `utils/ruler.py` writes
`per_example_s<seed>.jsonl` (task, sample_index, seed, requested/sample length,
`input_sha256`, context/generated tokens, prediction, references, score) and
`utils/func.topk_records` additionally stores, per generated RULER token, the
top-K next-token candidates as log-probs plus the chosen token's log-prob and
the top1−top2 margin (`--topk_logits`, default 5) — from `output_logits` (RAW),
never `.scores`, since the RULER yaml carries `temperature: 0.0`. Measured cost:
peak GPU memory and wall clock unchanged, 306 → 1338 bytes per row (~153 B per
generated token). LongBench carries the same record under
`--longbench_topk_logits`, but its default differs by entry point because the
cost does: measured on a real prediction dir, a full LongBench pass generates
225,455 tokens (66.5% of the max_gen cap) = **34.5 MB at k=5** — ON in
post_search (one final arch, and those are the generations you read), OFF in
correlation (a 200-idx sweep would add ~6.9 GB). RULER's whole sweep is 0.7 MB.
`utils/longbench.py::get_pred` writes `pred[_e]/<dataset>.jsonl` (upstream
`pred/answers/all_classes/length` **plus** dataset, `_id`, token counts,
`input_sha256`), with the per-example `score` stamped in afterwards by
`eval_longbench_preds` — it calls the same `score_one()` the aggregate averages,
so the two can't drift. Always on, no knob (correlation.py puts the RULER file
next to each length's scores.json; post_search/awqgptq use
`utils/ruler.default_per_example_path`). The RULER dump is keyed by SEED because
`eval_ruler` re-seeds before building the dataset — a different seed is a
different sample set. **Prompts are never stored**: they are regenerable from
(dataset, `_id`) / (seed, task, sample_index), and `input_sha256` proves a
regenerated prompt is the one the model saw.

**Artefact provenance (`utils/func.py`)** — two independent guards so a
generation is never misattributed. ROW: `bench_stamp()` puts `run_id` /
`arch_sha8` (content hash of the arch dict) / `idx` on every per-example row, so
even concatenated dumps stay attributable. DIR/FILE: `stamp_artifact_dir()` (a
LongBench pred dir, a RULER `len<L>/` dir) and `stamp_artifact_file()` (RULER's
`<path>*` file family in post_search/awqgptq) write a `meta.json` of the config
that produced the artefacts and ROTATE the old ones to `archive/<ts>/` when the
config differs — same config refreshes in place. `eval_ruler(append_scores=False)`
is the third piece: `scores.json` is now ONE run, not an accumulation across
calls (the old merge let two configs' task scores share a file while the
per-example dump held only the last). `per_arch_path()` additionally suffixes
`_arch<idx>` when post_search benchmarks several architectures in one run
(`-n > 1`), which previously overwrote each other; `-n 1` names are unchanged.
Two more identity guards: `eval_ruler` records `_prompt_set_sha` (hash of every
sample's input hash) in scores.json — RULER samples are GENERATED from
(seed, task, length), so a niah_utils/tokenizer change would otherwise redefine
a metric silently — and `--mode aggregate` verifies each `result_<idx>.json`'s
stored arch against the archs.csv row (`idx` is a row number, not an identity:
re-sampling archs.csv while old results linger would reattribute every
measurement) and treats a mismatch as unmeasured with a loud warning.

**Corpus/benchmark overlap (`correlation.py::contaminated_pairs`, audited by
`tests/audit_corpus_contamination.py`) — INFORMATIONAL, not a gate.** Metrics
here play two roles: **proxy candidates** (does this cheap number predict the
benchmark?) and long-context **reporting metrics** (a final-table number beside
benchmark accuracy). Overlap only matters for the first: nothing is fit to the
text — the search objective is wikitext2 JSD and `post_search.select_joint`
picks on the archive's stored loss, measuring `--metric_tasks` afterwards — and
PPL over a document is a different target than accuracy over the answer
generated from it, so same-corpus reporting is legitimate (and is the
confound-free way to say "PPL barely moved, accuracy dropped X%"). What overlap
does cost is the PREDICTIVE reading of that cell, which shares per-arch,
per-document noise. Measured: **`longbench:qmsum` overlaps fully** (128/128 of
its documents are graded by LongBench) → registered on purpose as a reporting
metric and listed in `correlation_contamination.txt`.
`gov_report` is **clean by split**: LongBench-E's gov_report is the GovReport
*validation* split (192/200 match there, 4/200 in test) while the loader reads
*test* → 0/128 selected docs overlap (recorded as `DISJOINT_BY_SPLIT`).
narrativeqa / wikitext2 / c4 / gsm8k are in no benchmark list. `needle_*` shares
RULER's generator+seed, so it is flagged against a RULER task of the same name.
`--mode eval` warns BEFORE spending the 29-283 min a benchmark costs, and
`--mode aggregate` writes `correlation_contamination.txt` (report-only; add
`--corr_drop_contaminated` to also drop those pairs from the top-K ranking).
`tests/test_bench_per_example.py` asserts that every registered corpus metric a
benchmark grades IS detected (qmsum today), so the proxy/reporting distinction
stays machine-visible instead of living in someone's head.

**Measurement directory + spec hashes.** `correlation.py` writes to
`<save>/m_<cfg_sha8>/` — **one folder per measurement CONFIG** (model, dtype,
w/kv method, bits, group sizes, residual_length, attn_sink, quant schemes, seed;
`measurement_config`/`measurement_dir`), with that config in the folder's
`meta.json` and the benchmark artefact paths re-rooted into it (`reroot`).
archs.csv stays at `<save>` and is SHARED, so one arch pool can be measured
under several configs while `--mode aggregate` reads exactly one folder — rows
in a table are comparable by construction rather than by convention (it prints
the sibling configs it is NOT mixing in; `--measure_dir` picks another). A save
dir that already holds root-level `result_*.json` keeps using the root, so the
670 existing result files are untouched. Orthogonally, every measured value
stores `utils/metric_specs.spec_sha8()` — a hash of the metric's DEFINITION
(group + task) — in `result_<idx>.json['_specs']`: editing a group re-measures
just the affected metric instead of silently keeping a number that no longer
means the same thing, and aggregate reports any metric whose rows disagree.
post_search does not need the folder split (its `${TODAY}_…` save dir is already
one per launch) but carries the same identity: a `spec` column in results.csv,
a machine-readable `meta.json` beside results.txt, and the benchmark artefact
paths cross-linked in both directions (`save_dir` in the artefact meta).

### Correlation harness (`correlation.py`)

Two-mode (`--mode sample` → `archs.csv`; `--mode eval --idx N` → `result_<idx>.json`)
harness measuring how calibration metrics (many JSD/PPL variants over
stride / prefill / key-token / needle / gsm8k-unpadded) correlate with
LongBench / LongBench-E / RULER. Idempotent and incremental per metric key.
See `analysis/corr_keyppl`, `analysis/band_local_proxy_collapse`.

`--grid_sample` (sample mode) emits a PAIRED FACTORIAL design instead of the
quantile/coverage combo sampling: `--grid_n` blocks per expr axis drawn from
that axis's Pareto front (pure random, or `--grid_stratify` = comp-quantile
bins with endpoint bins pinned to the exact min/max-comp members so budget
corners are always in the design) → FULL cartesian product, axis-major row
order, per-axis block ids in `grid_<axis>` CSV columns + full design in
`sample_meta.json['grid']`. Requires `--expr_front`; single-axis `--comp_obj`
bounds filter their own axis pool. Purpose: identified W×KV interaction
(two-way ANOVA / Tukey non-additivity / per-row rank stability) — the QS
samples reuse almost no blocks (183/200 unique W), so interaction is only
regression-estimable there. W-only / KV-only marginals: evaluate the same
archs.csv in a separate save dir with `--kv_method fp16` / `--w_method fp16`
(or a `--grid_n N 1` one-row grid).

### Offline data (`utils/fetch_offline_data.py`) — no HF-cache baking, no data in git

Cluster containers run `HF_HUB_OFFLINE=1`. Every external corpus is loaded
LOCAL-FIRST from files inside the repo checkout (hub only as fallback), and
those data files are NOT committed — `python utils/fetch_offline_data.py`
(stdlib-only, idempotent, `--only longbench|ruler|minilongbench`, `--force`)
populates them ONCE per cluster on a machine with internet; the checkout is
what the containers mount, so no image rebuild is ever needed. A missing file
raises an error naming that exact command.
- **LongBench** — `utils/longbench_data/<config>.jsonl` (24 configs ~260 MB,
  kept FLAT: a `data/` subdir would be swallowed by `search/.gitignore`) via
  `utils/data.load_longbench_split`, serving BOTH the `longbench:<subset>` PPL
  corpora (`get_longbench_ppl`) and the `pred_longbench` benchmark. Document
  selection is identical to the old hub path: same jsonl rows in the same
  order, and `.shuffle(seed)` is exactly
  `np.random.default_rng(seed).permutation(num_rows)` (verified). Note
  `datasets>=3.0` removed script datasets entirely, so the hub path is dead
  there anyway. `utils/prefetch_longbench.py` is superseded.
- **RULER** — all in `utils/ruler_utils/`: SQuAD `dev-v2.0.json` + HotpotQA
  (these two ARE git-tracked, from before), plus fetched
  `paul_graham_essays.jsonl` (essay haystack, same rows/order as
  `baber/paul_graham_essays`) and `nltk_data/` (punkt_tab english) hooked in
  `prepare_niah.py`.
- **MiniLongBench** — `utils/minilongbench_data/data/` (gitignored; both
  `utils/minilongbench.py` and `data.get_minilongbench` read it).

`precompute_groups(..., fail_soft=True)` (the correlation.py path) additionally
contains a corpus that STILL fails: the group gets an `{'error', 'traceback'}`
payload, its metrics are recorded as error rows (auto-retried on the next run)
and every other group + benchmark proceeds — a narrativeqa cache-miss once
zeroed out all 26 metrics of 400 jobs. post_search stays fail-hard.

### Evaluation (`evaluator.py`)

`LlamaEvaluator.eval(arch, metric, loss_func, stride, prefill_prompt)` rebuilds the
mixed-precision model and returns `(metric_dict, complexity_dict)`:
- **Weights** — HQQ loads pre-quantized models from `quant_model_paths` and swaps
  per-layer weights; AWQ/GPTQ/QEFT quantize dynamically in `sample()`.
- **KV cache** — `model/replace.py::replace_kv_cache()` injects the KIVI/HQQ cache.
- **JSD/KLD** — compares against precomputed FP16 `dense_logits`. The evaluator
  accepts injected `precomputed_{train,test}_loaders / dense_logits / key_token_list`
  so one FP-teacher pass can serve many archs (used heavily by correlation.py).
- **Complexity** — `get_net_info()` (see ThinK section).

### Search Space (`search_space/`)

- `llama.py` — **the single search-space module** (all former files merged here;
  `llama_think.py` / `llama_qeft.py` are gone). Contents:
  - **`LlamaSearchSpace`** — the unified space used by `search.py`. Covers weights
    + KV `(bits, group_size)` + ThinK KV-pruning + QEFT outlier columns in one
    class. `encode()/decode()` map a flat integer array `(n_linear + 4) × n_block`
    (+4 = k, v, k_prune, v_prune) ↔ the arch dict; `pass_module` freezes specified
    layers at their max option. `initialize()` seeds boundary anchors over
    `w × (k|v paired) × (kdim|vdim paired)` (diagonal pairing, not cartesian) and
    fills the rest with `sample()` — one random complexity level per `comp_obj`
    per arch with Binomial per-layer picks around it (`_pick_level`), spreading
    each `comp_obj` over its full range incl. the exact corners instead of
    clustering at the CLT mean. Back-compat aliases `LlamaGroupSizeSearchSpace`,
    `LlamaGroupSizeQEFTSearchSpace`, `LlamaThinKSearchSpace` all point at it.
  - **`LlamaQEFTSearchSpace`** (+ `build_w_options`, `DEFAULT_QEFT_COLUMNS`,
    `OUTLIER_LINEARS`) — the legacy QEFT-only weight space with the flat
    `{'w':.., 'k':.., 'v':..}` arch dict / `(n_linear + 2)` encoding (W options are
    `(bits, n_outlier)` tuples). Kept for the QEFT-only weight search and its tests.

### Surrogate Models (`predictor/`)

Factory `get_predictor(model, inputs, targets, device, **kwargs)`. Base predictors
(`predictor.factory.BASE_PREDICTORS`):
`rbf`, `gp`, `mlp`, `carts`, `as` (adaptive switching), `ard_gp` (sklearn ARD-GP;
`--ard_kernel matern32/52/rbf/rq`), `badd_quad` (Bayesian additive quadratic),
`gam` (monotone GAM). Each base can be wrapped with a **target transform** prefix
(`predictor/target_transform.py`): `sqrty_` (sqrt Y — JSD), `logy_` (log Y — PPL),
`logity_` (logit Y — bounded). `sqrty_gp` is a legacy alias for `sqrty_ard_gp`.
`search.py --predictor` defaults to `rbf`; `post_search.py --surrogate` enumerates
all base+transform combos via `all_surrogates()`.

### Quantization (`quant/` and `model/`)

- Weights: `quant/awq.py`, `quant/gptq.py`, `quant/qeft.py` (+ `quant/model.py`
  `get_quantized_model`); HQQ uses pre-quantized models loaded from disk.
- KV cache: `model/replace.py::replace_kv_cache()` patches the model — HQQ path sets
  `generation_config.cache_config`; KIVI/ThinK path builds a `KIVICacheConfig` and
  calls the per-architecture converter (`model/llama_kivi.py`, `qwen2_kivi.py`,
  `qwen3_kivi.py`, `mistral_kivi.py`, `gemma3_kivi.py`). `enable_think` is set when `'think'` is in
  `--kv_method`. Caches: `model/KIVICache.py`, `model/HQQCache.py`.

### KV Pruning Dim Convention (ThinK) — read before touching `p`/`kvdim`

Two **deliberately different** representations of the same per-layer KV channel pruning. Do not "unify" them by flipping a sign — see the warning below.

- **prune dim** = number of `head_dim` channels *removed* (`0` = no pruning). This is the physical knob and the on-disk arch format:
  - `arch['p']['k'|'v']` storage, consumed directly by the ThinK kernels
  - search space options `k_pruning_dim_option` / `v_pruning_dim_option`
  - CLI/script knobs: `search.py --k_pruning_dim/--v_pruning_dim`, `search.sh K_PRUNING_DIM/V_PRUNING_DIM`, `compute_mem.py --k_prune_dim/--v_prune_dim/--kv_prune_dim`
  - **Rule: anything named `*prune*` is a removed-channel count.**
- **kvdim / kdim / vdim** = *retained* dim = `head_dim - prune`, mean over k+v layers (`head_dim` = no pruning). Computed at the single flip point [`utils/func.py`](utils/func.py) `get_net_info` (`net_info['kvdim'|'kdim'|'vdim']`). This is the **complexity objective**, used by `comp_obj`, the `comp_obj_min/max` budget filter (`utils/select.py`), NSGA Pareto sorting, `post_search.py`, `sample_surrogate.py`, `.stats` archives, and dir-name `obj_<min>_<max>` tokens.
  - **Rule: `kvdim/kdim/vdim` (no `prune`) is a retained-dim count.**

Why retained, not prune, for the objective: it must be monotone-with-quality like `wbits/kvbits/eff_kvbits/memory` (bigger = more capacity) so Pareto direction and the budget range stay consistent across objectives.

> ⚠️ **Never change `get_net_info`'s prune→retained flip or the `arch['p']` convention.** 781+ `.stats` archives store `kvdim` as retained (e.g. [96,128] for Llama-3.1 head_dim=128, step 0.25), and 80+ analysis scripts, all `COMP_OBJ_MIN/MAX` in scripts, and dir-name semantics depend on it. The dual representation is correct; only naming was ever the confusion (now `compute_mem` uses `*_prune_dim`).

### Decomposition study (`analysis/v5`)

`analysis/v5` is the empirical justification for the per-axis-then-combine design:
it shows the joint space (Llama 4.8e212) decomposes per method (Sobol Σ first-order
≈ 0.99, interactions ≤ 1.1%), that surrogates are monotone (Theorem-3 PF
preservation, 0/30 falsification violations, p≥0.9997), and that **ARD-GP
(Matérn-3/2)** is the most robust surrogate (R² 0.993 Llama / 0.973 Qwen). It also
documents the measurement protocol (`prefill_prompt`, `last_tokens=512`,
`stride=128`, wikitext2 JSD) and the quantile-vs-random training-pool tradeoff
(`rs50` safe default; narrow-axis models like Qwen need maximin hybrid extras).
Other `analysis/` subdirs: `answer_stride`, `kv_proxy_study`,
`batching_investigation`, `corr_keyppl`.

### Config Files (`config/`)

JSON model metadata (layer count, linear shapes, numel, vocab, head dim).
Present: `llama.json`, `qwen2.json`, `qwen3.json`, `mistral.json`, `gemma3.json`
(Llama-2 7B/13B/70B, Meta-Llama-3-8B, Llama-3.1-8B-Instruct, Qwen2.5, Qwen3-8B/4B, Mistral, Gemma3).

## Key Dependencies

- `hqq==0.2.2` — weight quantization backend
- `pymoo==0.6.1.3` — NSGA2, GA, subset selection, hypervolume
- `transformers==4.45.2`
- `accelerate` — multi-GPU / launch wrapper
- `datasets`, `lm_eval` — calibration data and downstream evaluation

## Exploratory experiments — rules that still bind

The full 2026-06/07 findings log (measurements, scripts, numbers) is in
`docs/tests_findings.md`; its scripts live under `tests/`, which is git-ignored and not
in every checkout. Current results and decisions are recorded in `PROJECT.md`.

- KV fake-quant hook: every arch's attention calls `model/kivi_utils.py::quant_kv_output` →
  `fake_quant`, and the cache path calls the same `fake_quant` from `model/KIVICache.py`, so
  patching that one function changes the whole pipeline.
- KV Hadamard rotation combines with the search, but turns harmful at prune=64 (ThinK cannot
  find prunable channels after rotation), so the surrogate must not extrapolate its benefit there.
- Weight rotation needs the matched activation rotation; rotating W alone is broken.
- `--attn_sink` (8 when enabled) is a fixed global eval-time knob, not stored in the arch or
  `.stats`: pass the same value at every stage (search, sample_surrogate, post_search,
  correlation), or the surrogate trains on one condition and the pick is evaluated on another.
  Keep it global; per-layer sink length showed no gain over noise.
- 2-bit is the KIVI floor; never drop K below 2 bits (K feeds the softmax; 1-bit K destroys attention).
- `search_mckp.py`: module cost must be numel-weighted; use `n_sample >= 128`; HQQ banks are
  bfloat16; pass a copy of `vars(args)` to `SearchThink` (it pops keys); keep the 0-clamped
  marginals for selection; a `KV=(16,0)` arch crashes KIVI (use `--kv_method fp16` instead).
