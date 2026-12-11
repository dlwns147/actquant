status: running  # running | smoke_pending | done | failed | infeasible | blocked

running (exec_8, 2026-12-08 ~12:35): **chunked-prefill finding diagnosed: it is (a) KIVI semantics, not a bug (b).** In chunked
prefill each later chunk attends to the already 2-bit-quantized K / V of the earlier chunks; a full prefill attends to FP K / V.
Evidence (16K, both models, new stack on gs15 GPU 2 and old stack on gs14 L40S GPU 7, plus tiny-model CPU on both stacks):
- chunked fp vs full fp: same greedy output, exact needle, step-0 top-1 equal, layer-0 K / V cache bitwise equal (positions / rotary
  / chunk layout correct); step-0 max |Δlogit| 0.22 (Llama) / 0.63 (Qwen3) on gs15 = bf16 kernel noise (flash vs mem_efficient).
- chunked fake with residual = whole prompt (nothing quantized in prefill) is IDENTICAL to chunked fp (same Δlogit to the digit,
  same greedy ids, layer-0 cache bitwise equal) on both stacks: the KIVI chunk path (stride repartition, offset mask, sink, cache
  concat, remainder-first layout) adds no error of its own. Same for packed with residual = whole prompt.
- chunked fake residual 128 (the exec_7 config): step-0 JSD to fp 0.67 / 0.31 (Llama / Qwen3), wrong UUID; with ThinK OFF the gap
  stays (JSD 0.53 / 0.29) while the layer-0 quantized cache is bitwise equal to the full prefill's: the stored cache is the same,
  only what the chunk attends to differs (quantized history) -> semantics. ThinK's keep mask is chosen from the first chunk only
  (layer-0 K 16 % / 11 % of quantized elements differ from full prefill), a second, smaller design difference.
- old stack shows the same gap (gs14 L40S: Llama fake chunked step-0 JSD 0.67, Qwen3 0.32); tiny CPU: old vs new stack bitwise
  equal in all 22 runs that run on CPU. exec_7's gs15 grid values are reproduced exactly (Llama -0.7956, Qwen3 -1.778).
No code fix needed, so the chunked rows of the grid were NOT rerun (they are correct for KIVI semantics). Details: "Chunked
prefill diagnosis (exec_8)". D-034 note on the Llama ROPE_YARN finding: "D-034 fixes" (already fixed on the tf5 path in exec_7).
Code hash end of call: 30da2e82e27e0e33a18f756fee5b410b644c1ddb99885ecab5dfb588dfe27410 (+ code/chunk_diag.py,
code/summarize_chunkdiag.py, code/gs15_wait_launch.sh; code/gs15_inputs.txt + the prompts folder). Pending Slurm jobs of exec_7's
block unchanged (all partitions draining / drained at 12:15).
Next call: unchanged from exec_7 (L40S FA2 reference -> finalize_longctx.sh). PI decision if wanted: whether the long-context
validation should keep "chunked" as a correctness style (it measures KIVI-on-history, not the port) or compare chunked fake to
chunked fake on the reference stack only.

running (exec_7, 2026-12-08 ~12:10): gs15 long-context grid finalized (partial: the L40S reference dirs are still pending on
Slurm); D-034 fixes (Q-004, Q-006) made in search_tf5 and CPU-tested. Still pending on Slurm (all PENDING, maintenance /
ReqNodeNotAvail / Dependency, left as they are): `E-0045-lc-L40S-tf4fa2-{llama,qwen3}` 1750712 / 1750714,
`E-0045-lc-L40S-tf5sdpa-{llama,qwen3}` 1750713 / 1750715, smokes 1750697 / 1750711, checks `E-0045-check-<type>-r3`
1750703-1750708, (B) smokes 1750596 / 1750597 / 1750709 / 1750710, prep-r2 1750595.
- Long context (gs15 RTXPro6000, tf5 image, sdpa + Blackwell policy; 2 models x 16K / 32K / 64K / 128K x fp / fake / packed x
  full / chunked / forced = 56 runs): **0 OOM / errors, 0 math-backend calls, linear-memory check passes for all 14 model x
  mode x style rows** (32K / 16K above-weights ratio 1.87-2.00, limit 2.30; total ratio 1.04-1.20). JSD / greedy vs the L40S
  FA2 path: NOT evaluable yet (reference runs pending). Within gs15: chunked prefill (fake and packed) is wrong from token 0 at
  every length on both models (0 / 16 exact); Details in "Breakdown and outputs (exec_7)", results/acceptance.json,
  results/longctx/gs15_summary.md.
- D-034 (search_tf5 only): Q-004 fixed at the model/tf5 call site (padded keys now get -inf / weight exactly 0 in packed GEMV
  decode); Q-006 fixed on the 5.x path (ROPE_YARN=N gives YaRN factor exactly N on Qwen3 and Llama; before: TypeError). Test
  code/test_d034.py: pre-fix 2 of 7 tf5 checks pass, post-fix 7 / 7; prior suites unchanged (unit 6 / 6, test_fixes ALL_OK with
  F3 padded weight 0.082 -> 0.0, Blackwell policy tensors bitwise equal). See "D-034 fixes (exec_7)".
- Code hash at the end of this call: f108a4cc7e018e0dd4877be59953140d836cf573e2a42f002b2a0e05fdc3e0c5 (added
  code/summarize_gs15_longctx.py, code/test_d034.py; no code a pending job runs was changed).
Next call: when the L40S jobs ran: `bash code/finalize_longctx.sh` (writes finalize.done when all 6 dirs exist) + the FA2 JSD /
greedy rows; checks / (B) smokes as in exec_6's next-call note.

running (exec_6, 2026-12-08 ~11:40): long-context grid (rev 1-2) launched after a clean gs15 smoke on both models.
- Running on gs15 (RTXPro6000 sm_120, actquant:tf5-gs15, sdpa + Blackwell policy; 16K / 32K / 64K / 128K x fp / fake / packed x
  full / chunked / forced): `E-0045-lc-gs15-tf5-llama` (GPU 0; 18 of 28 runs written at 11:40, all error None) and
  `E-0045-lc-gs15-tf5-qwen3-r2` (GPU 1; Qwen3 YaRN 4.0 over 32,768). Outputs results/longctx/gs15_tf5_{llama,qwen3}/ (pull.sh).
- Slurm (all PENDING, L40S maintenance / ReqNodeNotAvail): L40S reference pair 16K-64K `E-0045-lc-L40S-tf4fa2-{llama,qwen3}`
  1750712 / 1750714 (old image + flash_attention_2 = FA2 path), `E-0045-lc-L40S-tf5sdpa-{llama,qwen3}` 1750713 / 1750715
  (new image, afterok the L40S tf5 smoke 1750711); L40S smoke pair 1750697 (tf4 FA2) / 1750711 (tf5); six GPU checks
  `E-0045-check-<type>-r3` 1750703-1750708 and new-image (B) smokes `E-0045-smoke-new-L40S-{qwen3,llama}-r3` 1750709 / 1750710
  (afterok prep-r2 1750595), all on the 261208 tar (tf5_job.sh now loads it); old-image (B) smokes 1750596 / 1750597 unchanged.
- Cancelled (never started): build-r2 1750588 (redundant: E-0046 tar) and its dependents 1750589-1750594, 1750598, 1750599, 1750698.
- Fixes this call (each found by a smoke attempt): USE_HUB_KERNELS=0 (5.26 kernelize() needs the hub -> offline crash);
  chunk layout (first chunk P mod 2,048, then 2,048: packed cache needs stride % 128 == 0); Qwen3 YaRN on 5.26 (rope_parameters
  keeps rope_theta) and model-card YaRN on both stacks (max_position_embeddings 131,072; see "Pre-existing defects":
  4.51.3 + utils/func ROPE_YARN gives factor 1.25, not 4, for Qwen3); check_gpu.py IC=1024. Details: results/smoke/smoke.md "exec_6".
- Smoke results (16K, gs15): Llama 7/7 runs and Qwen3 7/7 runs error None, math_calls 0, backends prefill flash, stride
  mem_efficient, decode flash (fake) / kivi_gemv (packed). Exact needle: Llama fp / fake / packed full + forced True, chunked False;
  Qwen3 only fp True (every compressed run False).
- Code hashes (`find code -type f | sort | xargs sha256sum | sha256sum`, 16 chars as in jobs.jsonl): gs15 Llama smoke -r2 and Llama
  full 0f9b00e396cafc08 (same code); Qwen3 smoke and Qwen3 full -r2 9c6f7aba9fb52d48 (same code; differs from 0f9b only in the
  qwen3 YaRN branch of longctx_validate.py); end of call 5535374f43821d8b4a654ce299613d56cdb3dbfa5e1c29447c441e9879e26a73 (+
  code/finalize_longctx.sh). The pending Slurm jobs read code/ when they start, i.e. this final version (their launch lines carry
  the rev at submission).
Next call: `bash code/finalize_longctx.sh` (pulls gs15, writes results/longctx/cmp_*.{json,txt} and finalize.done or
finalize.partial); fill "Breakdown and outputs" from the cmp files (linear-memory rows, math calls / OOM per length, FA2 pairs);
when the Slurm checks / (B) smokes ran: results/check/*.json, `bash code/finalize.sh smoke`, then the (B) full run.
Packed path was run as is (E-0048 edits quant/kivi_utils in search_tf5 concurrently; sha256 of those files at launch:
results/longctx/search_tf5_sha_at_launch.txt; new_pack.py 10:55, packed_attn.py 11:12 were already in the pushed tree).

smoke_pending (exec_5, 2026-12-08 ~11:00): Blackwell memory-efficient attention (rev 1-2, D-028/D-029) IMPLEMENTED in
search_tf5/model/tf5/attention.py (per-call backend policy + per-phase backend log + fail-loud on MATH / eager); CPU tests pass
(policy decision table, SDPA mask / is_causal per call and logits bitwise equal to the 4.x path in 5 modes x 2 models, prior unit
tests still ALL_PASS). GPU validation NOT yet run. Pending:
- gs15 smoke `E-0045-lc-gs15-smoke-llama` (Llama-3.1-8B, 16K, modes fp / fake / packed, styles full / chunked / forced): launched
  automatically by helper `E-0045/gs15smoke` (pid 1674373, process/helpers/E-0045-gs15smoke.log, limit 13:50) after it copies
  Qwen3-8B + Llama-3.1-8B-Instruct to gs15:/SSD/actquant_rloop/models (~31 GB at ~17 MB/s, ~30 min from 10:58) and pushes code/ +
  search_tf5. The helper appends the launch line to jobs.jsonl.
- Slurm L40S smoke pair (same prompts): `E-0045-lc-smoke-L40S-tf4fa2-llama` 1750697 (old image + flash_attention_2 = the FA2
  reference), `E-0045-lc-smoke-L40S-tf5sdpa-llama` 1750698 (new Slurm image + policy, afterok build-r2 1750588). Both PENDING
  (ReqNodeNotAvail: L40S in maintenance).
Next call: read results/smoke/longctx_gs15_llama/rows.jsonl (+ the L40S pair when they ran), `python3 code/compare_longctx.py`
(see "Blackwell attention" below); if the smoke ran clean -> `bash code/submit_longctx.sh gs15` (Llama + Qwen3, 16K-128K, two free
gs15 GPUs) and `bash code/submit_longctx.sh slurm` (L40S pair, 16K-64K, both models).

smoke_pending (exec_4, 2026-12-08): the 12 jobs of exec_1/exec_2 were purged unstarted in the 12-07/08 maintenance (PI end lines
"abandoned"). Resubmitted unchanged as `<run_id>-r2` (launch lines carry "supersedes") by code/resubmit_r2.sh: build-r2 1750588,
checks-r2 1750589-1750594 (afterok build), prep-r2 1750595, smokes-r2 1750596-1750599 (afterok prep; new-image smokes also
afterok build). At submission all 12 PENDING, reason ReqNodeNotAvail. Code hash at resubmission: see "Run ids, resubmission".
Earlier status (exec_3): port written, passes its CPU tests; three code-review-1 findings fixed (below, "Fix round 1").

# Report E-0045

Phase 1 (exec_1): code copy, image build, per-GPU-type checks (A), design.md for Codex review.
Phase 2 (exec_2): port under search_tf5/model/tf5 + the one version switch, CPU tests, (B) probe / submit / finalize code, smoke queued.

## Milestones
- [x] search_tf5 created (rsync of search/ minus save/ data_local/ out/ csv/ prev/ paper/ __pycache__; `save -> ../search/save`).
  Source state `results/source_state.txt`: actquant HEAD b6866a65a1322b1305912fb0670738bc1a22a504,
  `git status --short search | sha256sum` = 8094a9fdebde59e2e6dafe5ea5460175f61ca9d7831c29de85a8b0905d869467 (2026-12-07 19:36).
- [x] image code written: `code/Dockerfile` (FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel; transformers==5.26.0 + accelerate,
  datasets, hqq, pymoo==0.6.1.3, tqdm, scipy, sklearn, pandas, pyarrow, matplotlib, nltk, sentencepiece, tiktoken, protobuf; optional
  lm-eval / wonderwords / pydacefit; KIVI `kivi_gemv` extension built with TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0;12.0, build log
  saved to `results/kivi_build.log`, `cuobjdump --list-elf` per-arch count in the build log), `code/build_tf5.sh` (docker build
  --network host on the node, save `/data-store1/leesangjun/images/actquant_tf5_261207.tar`, tag `actquant:tf5-261207`, pip freeze to
  `results/pip_freeze_tf5.txt`), `code/check_gpu.py` (A checks), `code/submit_phase1.sh`.
- [x] `/login2-data/leesangjun/sbatch/actquant/tf5_job.sh` made from cpu_job.sh by sed (diff = IMAGE_NAME / IMAGE_FILE_NAME lines only; not printed).
- [x] build + six check jobs submitted (2026-12-07 ~19:5x), all PENDING at submit and at the end of this call (build: "ReqNodeNotAvail,
  May be reserved for other job" on the 48 GB pool; checks: Dependency).
- code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): at submit a8c426dca7527b3d (jobs.jsonl code_rev); after
  one edit of check_gpu.py made before any job started (sys.path.insert(0, kivi_utils) -> append, so the image's new kivi_gemv is
  imported instead of the tree's old cpython-311 .so built for torch 2.5.1; written via .new + mv): aa5515e8a0f19a24c344d34e5fe3c6706d56f298cf41402521625fc94d553360.
- [x] `results/design.md` written (for the Codex cross-review): 14 hooks mapped (H1-H14) with planned files under `model/tf5/`,
  11 numeric-difference sites, dispatch design, unit tests, 5 open questions. Main findings: (1) 5.26 `sdpa` differs from 4.51.3
  (enable_gqa / pack_gqa instead of repeat_kv; key slicing to q_len when mask is None and kv_len > q_len) -> proposal: register an
  `actquant_sdpa` with 4.51.3 semantics as the 5.x default; (2) 5.26 caches are per-layer `CacheLayerMixin` objects and masks come
  from `cache.get_mask_sizes` -> the KIVI caches must become per-layer classes reporting exact lengths; (3) `cache.update` no longer
  receives sin/cos/query, so the attention forward stays patched (ThinK needs query_states); the model forward only needs a thin
  wrapper; (4) fake_quant rebinding by kv_rotation / head_bits only reaches modules listed in those (shared, frozen) files ->
  tf5 code resolves `model.KIVICache.fake_quant` at call time; (5) one switch point = 3 lines appended to `model/replace.py` plus
  guarded lines in `utils/func.get_hfmodel` (both edits of existing files in search_tf5; review question 2); (6) Qwen3's shipped
  generation_config samples -> (B) must force greedy on both stacks.
- [ ] check results per GPU type (`results/check/<type>.json`, logs `results/logs/E-0045-check-<type>.log`)
- [x] port written (phase 2, 2026-12-07), all three design-review corrections applied (details below).
- [x] CPU sanity: old stack (torch 2.5.1 + tf 4.51.3) vs new stack (torch 2.11 + tf 5.26), identical tiny Qwen3 / Llama weights,
  fp32: logits / generated tokens **bitwise equal** in all modes incl. KIVI + ThinK + sink + rotation + head bits (results/smoke/smoke.md).
- [x] 5.x unit tests (incl. the reviewer's GEMV padded-key test and the HQQ flush-rule test): ALL_PASS (results/unit/unit_tf5.json).
- [x] 4.x files byte-identical to search/ (results/unit/diff_vs_search.txt): `diff -rq` lists only model/replace.py (now the switch),
  model/replace_tf4.py (new; `cmp` identical to search/model/replace.py, sha256 f367176d…), model/tf5/ (new).
- [ ] GPU smoke (one window; old vs new image, L40S, Qwen3 knap7 + Llama kivi2_think64): queued (1750198-1750202), maintenance.
- [ ] check results per GPU type, FP16 old vs new on L40S, (B) full run (`bash code/submit_phase2.sh full`), finalize.

### Port (search_tf5, phase 2)
Version switch: `model/replace.py` is now 12 lines: `TF5 = transformers major >= 5`; TF5 -> `from .tf5.replace import *`, else
`from .replace_tf4 import *` (replace_tf4.py = the former replace.py byte for byte). It runs before any legacy import, so
model/generation.py (OffloadedCache) is only imported on the 4.x branch (review correction 1). No other existing file changed:
utils/func.py stays byte-identical because the 4.51.3 SDPA is registered under the name 'sdpa' itself (below).
New files `model/tf5/`: `__init__.py` (TF5 flag, installs the attention, describe()), `attention.py`, `caches.py`, `convert.py`, `replace.py`.
- caches: TF5KIVIFakeCache / TF5KIVIDynamicCache / TF5 HQQ cache **subclass the unchanged 4.x classes** (KIVICache.py, HQQCache.py) and
  add only the 5.x Cache API: `_seen_tokens` (and HQQ `key_cache`/`value_cache` lists), `get_mask_sizes(q) = (past + q, 0)`,
  `get_query_offset = past`, `get_max_length = -1`. Every prefill / stride / decode / lazy_update / sink / ThinK / HQQ-flush statement
  is the 4.x code object, and the `fake_quant` name it resolves is the module global that kv_rotation / head_bits rebind (design
  open questions 3-4 resolved this way instead of per-layer CacheLayerMixin classes; design H3/H4 changed accordingly).
- HQQ (review correction 2): the inherited 4.x `update` is used -> separate K / V quantizer args at prefill and flush, 4.x flush rule
  (4-D residual, residual_len + 1 >= R). 5.26's QuantizedLayer is not used. generate() builds it from the cache_config dict as 4.51.3 did.
- attention: the 4.x qwen3_kivi / llama_kivi attention body with the 5.x signature (`cache=`, `**kwargs`), calling the same 4.x
  functions (ThinK pruners, quant_kv_output, attention_forward, lazy_update). `sdpa_attention_forward_451` = 4.51.3's sdpa verbatim
  (repeat_kv + contiguous + is_causal rule) + boolean 5.x masks converted to 4.51.3 additive (0 / dtype-min); registered as 'sdpa'
  (ACTQUANT_TF5_ATTN=hf_sdpa keeps transformers' 5.26 sdpa). Packed GEMV decode: the mask is converted at the boundary (review
  correction 3; reviewer's unit test T2 passes: padded key weight 0.0, 0.2695 without the conversion).
- convert: per-instance attention forward; a thin wrapper on the 5.x XModel.forward that creates the KIVI cache when use_cache and
  none is passed (+ the two 4.x asserts); per-instance `_prepare_cache_for_generation` (KIVI cache, or HQQ for 'quantized'+HQQ).
- replace: replace_kv_cache / set_cache_config with the 4.x signatures; Qwen3ForCausalLM / LlamaForCausalLM; others raise
  NotImplementedError on 5.x (mistral / qwen2 / gemma3 are later in the prereg's port order).

### Fix round 1 (exec_3, after experiments/E-0045/code_review_1.md)
Test: `code/test_fixes.py` (same script on tf4cpu = reference and tf5cpu before / after the fix), `code/compare_fixes.py` ->
results/unit/fixes/compare_fixes.{json,txt}; diff of the fix results/unit/fixes/fix1.diff (pre-fix sources in results/unit/fixes/prefix_src/).
1. **HQQ prefill** (caches.py): TF5HQQQuantizedCache.update(k, v, layer_idx, cache_kwargs=None, **kwargs) drops the 5.x `kwargs=`
   keyword and calls the unchanged 4.x HQQQuantizedCache.update. Before: TypeError on the first prefill (qwen3, llama; explicit cache
   and generate()). After: prefill 40 + 20 decode steps (flushes at decode steps 8 and 16, residual 8, K 4-bit g32 / V 2-bit g32)
   and generate() 20 tokens bitwise equal to 4.x (logits, tokens, layer-0 dequantized K / V), both models.
2. **Reset position_ids without cache** (convert.py, model-forward wrapper): when cache is None, attention_mask is None and
   position_ids is given, the wrapper passes an all-ones 2-D mask, which switches off 5.x packed-sequence detection and gives the plain
   causal mask as 4.x (sdpa: None -> is_causal). Positional args are mapped to keywords by the 5.x forward signature. Before: ids
   [0..31, 0..31] -> max |Δlogit| 1.80 (qwen3 plain) / 1.84 (qwen3 quant_kv_output) / 1.59 / 1.75 (llama), top-1 agreement 0.50
   (the second segment); contiguous and None ids were already bitwise equal. After: all 12 tensors bitwise equal.
3. **Packed GEMV decode, flash_attention_2, 2-D mask** (attention.py, `expand_flash_2d_mask_451`): with flash_attention_2 + packing
   and a 2-D mask, the GEMV boundary expands it to (bsz, 1, q, kv) as 4.x update_causal_mask did, with its 0/1 values (bool -> long),
   NOT converted to additive (4.x parity, see "Pre-existing defects"). 4-D boolean sdpa masks keep the additive conversion (T2 still
   passes). Before: mask skipped, padded-key weight (row 0, 5 padded of 24 keys, mean over heads) 0.195 vs 4.x 0.082, max |Δout|
   0.079. After: bitwise equal (weights and output; padded weight 0.0818). A first version also converted the expanded boolean mask to
   additive (padded weight 0.0, not 4.x parity); corrected before the final runs.
Not covered: the stride path (multi-token chunk after prefill) with packing + flash_attention_2 — 4.x also handed its 4-D 0/1 mask to
flash attention there, the port hands it the 2-D mask; flash attention cannot run on CPU, so this is unchanged and untested.
Re-run on the final code: test_tf5_unit.py ALL_PASS (results/unit/unit_tf5_fix1.json; the prior run kept as unit_tf5_prefix.json);
full CPU equivalence probe (results/unit/equiv_fix1/): 12 of 13 tensors bitwise equal vs this call's tf4 run; qwen3/fp (the plain FP
model, no port code involved) max 3.48e-05: old-stack CPU nondeterminism — of three further tf4 repeats, two are bitwise equal to tf5
on all 13 tensors and one reproduces the 3.48e-05 (results/unit/equiv_fix1/tf4_repeat.txt).
Code hash after the round: 7dd742db00d45b66e4877af2a44c0a479825ed809d0374540ed08ab7923f1315 (adds test_fixes.py, compare_fixes.py).
The pending GPU smoke reads search_tf5 at start, so it will test the fixed port.

### (B) probe and jobs (code/)
- `prep_b.py` (CPU job, old image): per model's tokenizer, 32 wikitext-2 TEST-stream windows x 2,048 (start slots by Random(0)),
  16 gov_report windows x 8,192 via utils/data.get_gov_report(seed 0, test, min 8,192), 32 synthetic json_kv prompts ~16K tokens
  (UUID keys/values, queried key at depth i/31, plain completion prompt). cfgs.json: Qwen3 s0le6 (finals row 6 = 5.155:ours),
  knap7 (row 7 = 5.155:knap), band_5.155_01, band_5.762_00 (E-0022 cfgs); Llama kivi2_think64 (K/V 2-bit g128, ThinK K 64, sink 8).
- `regress_b.py` (same script on both images): phase F = plain bf16 model (wiki one no-cache forward, 2,047 scored; gov last 512
  scored; per token top-1 id, log p(top-1), top-1/top-2 margin; json_kv greedy 64 tokens, per-step log p and margin, first-token
  top-20). Phase C = LlamaEvaluator.sample (Qwen3: awq_table weights + KIVI/ThinK/sink 8/rotation; Llama: fp16 weights + KIVI) with
  wiki = stride 512 from 0, gov = prefill 7,680 + one 512 chunk (utils/eval prefill_prompt mode); per token JSD to the FP16 model
  recomputed on the same window; json_kv greedy with the KIVI cache. Versions / GPU / driver / peak memory / seconds in info.json.
- `submit_phase2.sh smoke|full`; full = {old L40S, new L40S, new RTXPro6000} x {qwen3 F, s0le6, knap7, band_5.155_01, band_5.762_00,
  llama F, kivi2_think64} = 21 jobs (each arm pinned to one GPU type).
- `acceptance.py` / `finalize.sh`: every prereg acceptance quantity per pair (old vs new @L40S; L40S vs RTXPro6000 @new), per model,
  configuration and dataset -> results/acceptance.json, metrics.json, per_unit.jsonl (by: stack, gpu, model, cfg, dataset),
  breakdown.md (replaces "Breakdown and outputs" below), finalize.done.

### Run ids (jobs.jsonl)
| run_id | job | partitions / QOS | depends |
|---|---|---|---|
| E-0045-build | 1750136 | L40S,RTX6000ADA,A6000 / normal | - |
| E-0045-check-RTXPro6000 | 1750137 | RTXPro6000 / normal | afterok:1750136 |
| E-0045-check-L40S | 1750138 | L40S / normal | afterok |
| E-0045-check-RTX6000ADA | 1750139 | RTX6000ADA / normal | afterok |
| E-0045-check-A6000 | 1750140 | A6000 / normal | afterok |
| E-0045-check-A100-80GB | 1750141 | A100-80GB / add_hpgpu | afterok |
| E-0045-check-H200 | 1750142 | H200 / add_hpgpu | afterok |

check_gpu.py: required = torch.cuda (device capability in torch arch list), bf16 4096² matmul vs fp32 (rel < 1e-2), causal SDPA
vs fp32 (rel < 2e-2), kivi_gemv.gemv_forward_cuda (4-bit, g64) and gemv_forward_cuda_outer_dim (2/4-bit, g32) vs the dequantized
reference (rel < 1e-2), KIVI Triton quantize+pack (code agreement with the torch packer > 99.9%, bits 2/4/8) and
triton_bmm_fA_qB_outer (rel < 1e-2); recorded: python/torch/CUDA/cuDNN/transformers/hub/tokenizers/accelerate/datasets/hqq/
pymoo/triton versions, nvidia-smi name/driver, transformers 5.x Qwen3/Llama import, attention-function registry. Exit 0 iff all required pass.

### Run ids, phase 2 (jobs.jsonl)
| run_id | job | partitions / QOS | depends |
|---|---|---|---|
| E-0045-prep | 1750198 | cpu-max16,cpu-max10,cpu-max24 / nogpu | - |
| E-0045-smoke-old-L40S-qwen3 | 1750199 | L40S / normal | afterok:1750198 |
| E-0045-smoke-old-L40S-llama | 1750200 | L40S / normal | afterok:1750198 |
| E-0045-smoke-new-L40S-qwen3 | 1750201 | L40S / normal | afterok:1750198:1750136 |
| E-0045-smoke-new-L40S-llama | 1750202 | L40S / normal | afterok:1750198:1750136 |
code hash at the smoke submission: 097d38b4c9cf2b707b0d03aca08363a9003a6f14adfd97eb8a09b9750a55f300
(all 12 above: purged unstarted in the maintenance, end lines "abandoned" by the PI)

### Run ids, resubmission (exec_4, 2026-12-08; code/resubmit_r2.sh, same commands / partitions / dependencies)
| run_id | slurm | supersedes | dependency |
|---|---|---|---|
| E-0045-build-r2 | 1750588 | E-0045-build | - |
| E-0045-check-{RTXPro6000,L40S,RTX6000ADA,A6000,A100-80GB,H200}-r2 | 1750589-1750594 | E-0045-check-<type> | afterok:1750588 |
| E-0045-prep-r2 | 1750595 | E-0045-prep | - |
| E-0045-smoke-old-L40S-{qwen3,llama}-r2 | 1750596, 1750597 | E-0045-smoke-old-L40S-<m> | afterok:1750595 |
| E-0045-smoke-new-L40S-{qwen3,llama}-r2 | 1750598, 1750599 | E-0045-smoke-new-L40S-<m> | afterok:1750595:1750588 |
code hash at the resubmission (adds only code/resubmit_r2.sh): d73ada5e10584ea5ca3eb97143001eb4a613caef8aad830771e8b50f29640570.
All 12 PENDING (ReqNodeNotAvail) at submission. Logs: results/logs/<run_id>.log.

### Blackwell attention (exec_5, prereg revisions 1-2, D-028 / D-029)
Code (search_tf5/model/tf5/attention.py only; 4.x files still byte-identical to search/: `diff -rq search/model search_tf5/model`
lists only replace.py (the switch) and replace_tf4.py (new) as before; diff of this call: results/unit/blackwell/attention.diff,
pre-change source results/unit/blackwell/prefix_src/):
- `policy_sdpa` replaces the bare F.scaled_dot_product_attention call inside the registered 'sdpa' (4.51.3 semantics unchanged:
  the mask and is_causal it receives are what 4.51.3 would pass). Per call class (classify(q_len, k_len, mask, is_causal)):
  square causal, no mask (batch-1 prefill) and single query, no mask (fake-quant decode) -> FLASH pinned, else EFFICIENT;
  any mask (stride / chunked prefill = offset causal, padding, sink) -> EFFICIENT pinned; is_causal with q_len != k_len and no mask
  -> RuntimeError (torch aligns is_causal top-left; 5.26's mask function never produces this case: it only skips the mask when
  q_len == 1 or q_len == k_len). Each call runs under `sdpa_kernel([one backend])`, so the backend recorded is the one that ran;
  a backend torch rejects ("No available kernel" / "No viable backend") is skipped and logged as `rejected:<name>`; if none runs:
  RuntimeError (ACTQUANT_ATTN_STRICT=1, default; =0 records `math` and warns). Eager attention on CUDA raises under the same flag.
  CPU calls are not pinned (recorded `cpu`). ACTQUANT_SDPA_POLICY=off = plain torch dispatch (recorded `unpinned`).
- Backend log: `model.tf5.attention.backend_log()` = {'phase|kind|backend': calls}; phase from the patched attention forward
  (prefill, stride, decode_fake, decode_packed [= kivi_gemv, no SDPA], nocache) or `plain` (unconverted model); math_calls().
- Not changed: the packed GEMV decode (kivi_gemv; O(L) per step), the ThinK pruners (score only the last 32 queries: 32 x L),
  quant_kv_output. FlexAttention / a custom kernel were not needed on CPU evidence; whether FLASH / EFFICIENT run on sm_120 for
  every class is what the GPU smoke records.
- Memory reasoning (to be checked on GPU): with batch 1 and no padding, prefill gets mask None (no L x L mask is built) and FLASH;
  a chunk of C tokens after a cache gets a (1,1,C,L) mask (C x L, bool + additive copy per layer call; C = 2048 at 128K = 0.5 GB
  bf16). A padded batch-B prefill still builds a B x L x L mask in transformers' mask function (not used by any E-0045 run).

CPU tests (tiny Qwen3 / Llama, fp32, identical weights; tf4cpu = 4.x reference vs tf5cpu = port + policy; run on the login node in
the scratch venvs as exec_2/3 did: the CPU partitions are still drained; each run < 1 min):
- `code/test_blackwell_policy.py` + `code/compare_blackwell.py` -> results/unit/blackwell/compare.json: ALL_PASS. In every mode
  (plain FP no cache, prefill 236 + answer 64, stride 64 from 0, greedy generate 20, left-padded batch-2 generate 12) x both
  models: same number of SDPA calls (3 / 6 / 15 / 60 / 36), same q / k shapes, same is_causal, identical masks (additive form) per
  call, logits bitwise equal (max |Δ| 0.0, top-1 agreement 1.0). Call classes seen (tf5): prefill square_causal (mask None,
  is_causal) ; stride / answer chunk offset_masked ; decode single_q (mask None, is_causal False) ; padded square_masked +
  single_q_masked. Backend log per mode, e.g. qwen3/stride {'prefill|square_causal|cpu': 3, 'stride|offset_masked|cpu': 12}.
- results/unit/blackwell/tf5_policy_checks.json: P1 decision table PASS (MATH never listed; offset causal without mask raises).
  P4 pinned path forced on CPU: square_causal and single_q ran under FLASH (CPU flash kernel), output equal to unpinned (max |Δ|
  0.0); offset_masked: EFFICIENT has no CPU kernel -> strict raises the policy error, strict=0 records `math` and returns the
  unpinned result (max |Δ| 0.0); offset_causal_nomask raises in both. A first version caught only "No available kernel"; torch's
  CPU message is "No viable backend", fixed before the final run (both strings now).
- prior 5.x unit tests re-run on the new attention.py: ALL_PASS (results/unit/blackwell/unit_tf5_policy.{json,log}; the
  results/unit/unit_tf5.json of exec_3 restored unchanged).

GPU validation code:
- `code/longctx_validate.py` (both stacks, search_tf5 tree): prompt = synthetic json_kv (seeded UUID pairs, needle at depth 0.5)
  of exactly L - 64 tokens (L = context incl. the 64 generated tokens), ids saved / shared through --inputs (sha256 recorded);
  modes fp (plain bf16, FP16 reference) / fake (KIVI 2-bit g128 K channel / V token, ThinK K 64, sink 8, residual 128,
  packing False) / packed (same, packing True: packed cache + kivi_gemv decode); styles full (one prefill), chunked (2,048-token
  chunks over the cache: offset causal), forced (full prefill, decode teacher-forced with the same stack's fp greedy ids: 64
  identically conditioned steps for JSD to FP16 — free-run decode equals FP16 at step 0 because prefill attends to unquantised
  K / V, so a step-0 JSD measures nothing). Per run: prefill / decode peak memory (weights included; weight baseline recorded),
  seconds, backend log per phase, math calls, greedy ids / text / exact, per-step log p and top-1/top-2 margin, top-256 log-probs
  per step (npz). Qwen3: YaRN 4.0 over 32,768 (= 131,072); the applied rope config and rotary attention_scaling are recorded.
  OOM / policy errors are recorded per run and the next run starts.
- `code/compare_longctx.py`: per run table; stack / GPU pair: greedy identical, first divergence, JSD per step up to the first
  divergence (top-256 union + tail bucket: a lower bound), JSD to FP16 per stack on the forced style and |ΔJSD|/JSD (<= 2 %);
  linear memory peak(32K) <= 1.15 x 2 x peak(16K) on the peak above the weights (and the total ratio).
- CPU dry run (tiny random model with the real tokenizers, LC_TINY=1) on both stacks: fp / fake (full, chunked, forced) give
  identical greedy ids and log p (max |Δ| 9.5e-7) and identical prompt sha; packed needs CUDA (recorded as the run's error);
  compare_longctx.py read them (forced-style JSD to FP equal across stacks, rel diff 0.0). Dry-run outputs deleted.
- `code/submit_longctx.sh {slurm-smoke|slurm|gs15-smoke|gs15}`; `code/gs15_inputs.txt` (tree search_tf5).

Run ids (this call):
| run_id | where | what | state at end of call |
|---|---|---|---|
| E-0045-lc-smoke-L40S-tf4fa2-llama | slurm 1750697, -p L40S | old image actquant:260518, flash_attention_2, Llama 16K | PENDING ReqNodeNotAvail |
| E-0045-lc-smoke-L40S-tf5sdpa-llama | slurm 1750698, -p L40S, afterok 1750588 | new Slurm image, sdpa + policy, Llama 16K | PENDING Dependency |
| E-0045-lc-gs15-smoke-llama | gs15, 1 free GPU, actquant:tf5-gs15 | Llama 16K all modes / styles | to be launched by helper E-0045/gs15smoke after the model copy |
Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`) at the end of this call:
b8e5c92a47ece8661b86db4865bcacf53fa137ba1e74b1bd7788098401e755dc (the gs15 helper started at 21245dc8… — difference: only the
slurm branch of submit_longctx.sh, written by .new + mv; push.sh sends code/ when the copy ends, i.e. the final version).

## Calls
- 2026-12-07 · exec_1 (phase 1): created search_tf5, Dockerfile + build/check/submit scripts, tf5_job.sh, submitted build + 6 checks,
  wrote design.md · files: experiments/E-0045/{report.md, jobs.jsonl, code/Dockerfile, code/build_tf5.sh, code/check_gpu.py,
  code/submit_phase1.sh, results/source_state.txt, results/design.md, results/tf5_src/ (transformers 5.26.0 wheel + unpacked)};
  outside: /login2-data/leesangjun/SJ/actquant/search_tf5/ (new copy), /login2-data/leesangjun/sbatch/actquant/tf5_job.sh (new).
- 2026-12-07 · exec_2 (phase 2): port + switch, CPU venvs and tests, (B) probe / submit / acceptance / finalize, smoke queued ·
  files: experiments/E-0045/{report.md, jobs.jsonl, code/port_equiv.py, code/compare_equiv.py, code/test_tf5_unit.py, code/prep_b.py,
  code/regress_b.py, code/submit_phase2.sh, code/acceptance.py, code/finalize.sh, results/unit/ (equiv/, unit_tf5.{json,log},
  diff_vs_search.txt), results/smoke/smoke.md, results/tf4_src/ (3 files unzipped from the 4.51.3 wheel for reading)};
  outside: search_tf5/model/replace.py (changed: the switch), search_tf5/model/replace_tf4.py (new, byte copy), search_tf5/model/tf5/
  {__init__,attention,caches,convert,replace}.py (new); /login2-data/leesangjun/venvs/tf5cpu and tf4cpu (new scratch CPU venvs).

- 2026-12-07 · exec_3 (code-review-1 fix round): fixed HQQ update signature, reset-position no-cache mask, flash 2-D GEMV mask;
  CPU tests before / after, unit tests and full equivalence re-run · files: experiments/E-0045/{report.md, code/test_fixes.py,
  code/compare_fixes.py, results/smoke/smoke.md, results/unit/fixes/ (tf4_ref, tf5_pre, tf5_post .pt/.json, compare_fixes.{json,txt},
  fix1.diff, prefix_src/), results/unit/fixes_tf{4_ref,5_pre,5_post}.log, results/unit/unit_tf5.json (overwritten by the re-run),
  results/unit/unit_tf5_{prefix,fix1}.json, results/unit/unit_tf5_fix1.log, results/unit/equiv_fix1/}; outside:
  search_tf5/model/tf5/{attention,caches,convert}.py (changed), /login2-data/leesangjun/venvs/tf4cpu (scratch venv: + hqq 0.2.8.post1,
  einops, termcolor, --no-deps).
- 2026-12-08 · exec_4 (resubmit only): the 12 purged jobs resubmitted as *-r2 (1750588-1750599), nothing else · files:
  experiments/E-0045/{report.md, jobs.jsonl (appended), code/resubmit_r2.sh (new)}. Cleanup: nothing temporary created.
- 2026-12-08 · exec_5 (Blackwell memory-efficient attention, rev 1-2): per-call SDPA backend policy + backend log + fail-loud in
  the 5.x attention; CPU tests vs the 4.x path; long-context validation / comparison / submit code; L40S smoke pair queued; gs15
  model copy + smoke launch handed to helper E-0045/gs15smoke · files: experiments/E-0045/{report.md, jobs.jsonl (appended),
  code/test_blackwell_policy.py, code/compare_blackwell.py, code/longctx_validate.py, code/compare_longctx.py,
  code/submit_longctx.sh, code/gs15_inputs.txt (all new), results/unit/blackwell/ (new), results/smoke/smoke.md (appended),
  results/longctx/ (empty, run outputs)}; outside: search_tf5/model/tf5/attention.py (changed, via .new + mv; the pending Slurm
  smoke / check jobs of exec_4 read this tree at start, so they will run with the policy), /login2-data/leesangjun/venvs/tf4cpu
  (scratch venv of exec_2: + scipy, needed by utils.func), process/helpers/E-0045-gs15smoke.log (helper log via kit.sh bg);
  gs15: /SSD/actquant_rloop/models/{Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct} (new, by the helper), /SSD/actquant_rloop/E-0045/
  (push.sh mirror, by the helper).

- 2026-12-08 · exec_6 (fix round + long-context launch): pulled the failed gs15 smoke (hub-kernel offline error) and fixed it
  (USE_HUB_KERNELS=0); fixed the packed-chunked chunk layout and the Qwen3 YaRN load on 5.26 (probe only); gs15 Llama smoke -r2
  clean, Qwen3 16K smoke, launched the gs15 16K-128K grid and the Slurm L40S pair; cancelled the redundant build 1750588 and its
  dependents, resubmitted checks / new-image smokes on the 261208 tar; check_gpu.py IC=1024 · files: experiments/E-0045/{report.md,
  jobs.jsonl (appended), code/check_gpu.py, code/longctx_validate.py, code/regress_b.py (changed via .new + mv), code/resubmit_r3.sh,
  code/finalize_longctx.sh (new), results/smoke/smoke.md (appended), results/smoke/longctx_gs15_llama{,_r2}/, results/smoke/longctx_gs15_qwen3/,
  results/longctx/ (inputs, search_tf5_sha_at_launch.txt, run outputs), results/logs/*.attempt1.log (renamed first-attempt logs)};
  outside: /login2-data/leesangjun/sbatch/actquant/tf5_job.sh (lines 21-22 only: IMAGE_NAME="actquant:tf5-gs15",
  IMAGE_FILE_NAME=".../actquant_tf5_261208.tar"); gs15: /SSD/actquant_rloop/E-0045 (push.sh mirror refreshed), containers
  aqrl_E-0045_* (below).

- 2026-12-08 · exec_7 (finalize gs15 long context + D-034 fixes): ran code/finalize_longctx.sh (pull + per-run cmp; partial:
  L40S dirs missing), summarized the grid (acceptance.json, gs15_summary.md), fixed Q-004 / Q-006 in search_tf5 with CPU tests
  before / after and the earlier suites re-run; Slurm jobs left pending · files: experiments/E-0045/{report.md,
  code/summarize_gs15_longctx.py (new), code/test_d034.py (new), results/acceptance.json (new), results/longctx/{cmp_gs15_*.{json,txt},
  finalize.partial, finalize_run.log, gs15_summary.md, gs15_tf5_{llama,qwen3}/ (pulled)}, results/unit/d034/ (new: pre_src/,
  d034_fix.diff, {tf5,tf4}_{pre,post}.{json,log}, unit_tf5_post_d034.{json,log}, fixes/, fixes_tf5_post_d034.log, blackwell/,
  blackwell_tf5_post_d034.log)}; outside: search_tf5/model/tf5/attention.py, search_tf5/utils/func.py, search_tf5/quant/base.py
  (changed, via .new + mv). jobs.jsonl not changed (no job launched).

- 2026-12-08 · exec_8 (chunked-prefill diagnosis): chunk_diag.py on tiny CPU (both stacks), gs14 L40S GPU 7 (old stack) and gs15
  GPU 2 (new stack, launched by helper E-0045/gs15cd once GPUs 2,3 freed); answer (a) KIVI semantics, no code change in search_tf5;
  D-034 note on the Llama ROPE_YARN finding (tf5 already fixed) · files: experiments/E-0045/{report.md, jobs.jsonl (appended:
  E-0045-cd-gs14-tf4 launch / submitted / end, E-0045-cd-gs15-tf5 launch (twice: once from run.sh's printed line, once from the
  helper's fuller line — same run) / submitted / end), code/chunk_diag.py, code/summarize_chunkdiag.py, code/gs15_wait_launch.sh
  (new), code/gs15_inputs.txt (+ the prompts folder), results/chunkdiag/ (new), results/logs/E-0045-cd-gs14-tf4.log (docker logs),
  results/logs/E-0045-cd-gs15-tf5.log (pulled)}; outside: process/helpers/E-0045-gs15cd.log (helper log via kit.sh bg); gs14:
  /SSD/actquant_rloop (new, empty, see Cleanup); nothing in search/ or search_tf5 changed.

## Cleanup (exec_8)
- Deleted: gs14 container aqrl_E-0045_cd-gs14-tf4 and /SSD/actquant_rloop/E-0045 on gs14 (605 MB: code mirror, prompts, the
  old-stack PYTHONPATH copy, outputs already pulled); gs15 via tools/gs15/clean.sh E-0045: container aqrl_E-0045_E-0045-cd-gs15-tf5
  and /SSD/actquant_rloop/E-0045 (494 MB mirror, outputs pulled); scratch launcher script in the session scratchpad.
- Left on purpose: gs14 /SSD/actquant_rloop (empty dir, owner eco_user; /SSD is root-owned, it was created through a throwaway
  container so eco_user can write there; it is the gs14 work location the site notes name; removing it needs root / docker again);
  gs15 /SSD/actquant_rloop/models (as exec_7: delete when E-0045 closes); /login2-data/leesangjun/venvs/tf4cpu, tf5cpu (as before);
  results/chunkdiag/tiny_*/step0_*.pt (25 MB total with the rest of chunkdiag; the old-vs-new bitwise comparison reads them). Helper
  E-0045/gs15cd (pid 2433630) exited after the launch.

## Cleanup (exec_7)
- Deleted: experiments/E-0045/results/tmp/ (3.3 MB: tiny random checkpoints for test_d034 Y2 + a temporary copy of unit_tf5.json,
  restored to results/unit/unit_tf5.json unchanged); code/__pycache__; gs15 via tools/gs15/clean.sh E-0045: exited containers
  aqrl_E-0045_E-0045-lc-gs15-tf5-llama and -tf5-qwen3-r2, /SSD/actquant_rloop/E-0045 (504 MB code / output mirror; results already
  pulled into results/longctx/).
- Left on purpose: gs15 /SSD/actquant_rloop/models (Qwen3-8B, Llama-3.1-8B-Instruct, ~31 GB; a gs15 re-run of E-0045 after the FA2
  comparison may need them; delete when E-0045 closes); /login2-data/leesangjun/venvs/tf4cpu, tf5cpu (scratch CPU venvs of this
  experiment; delete when it closes); search_tf5 __pycache__ entries refreshed by the test imports (the directories existed before);
  all pending Slurm jobs listed in the status block (their outputs are what the next call needs).

## Cleanup (exec_6)
- Deleted: experiments/E-0045/results/tmp/ (24 KB: CPU YaRN rope check scripts + tensors, run in the existing tf4cpu / tf5cpu
  venvs); gs15 exited containers aqrl_E-0045_E-0045-lc-gs15-smoke-llama (attempts 1 and 2), -smoke-llama-r2, -smoke-qwen3,
  -tf5-qwen3 (failed attempt 1) and that attempt's log on gs15 (local copy kept as results/logs/E-0045-lc-gs15-tf5-qwen3.attempt1.log);
  code/__pycache__ from py_compile.
- Left on purpose: gs15 containers aqrl_E-0045_E-0045-lc-gs15-tf5-llama and -tf5-qwen3-r2 (running); /SSD/actquant_rloop/E-0045
  (code mirror the running jobs read; `tools/gs15/clean.sh E-0045` after finalize_longctx.sh pulled the results);
  /SSD/actquant_rloop/models (Qwen3-8B, Llama-3.1-8B-Instruct, ~31 GB; needed until the grid ends, delete when E-0045 closes);
  smoke outputs results/smoke/longctx_gs15_{llama,llama_r2,qwen3}/ (cited in smoke.md; attempt-2 dir kept as evidence of the
  chunk-layout failure); /login2-data/leesangjun/venvs/tf4cpu, tf5cpu (scratch CPU venvs of this experiment; delete when it closes).
  The exec_5 helper E-0045/gs15smoke (pid 1674373) has ended.

## Cleanup (exec_5)
- Deleted: experiments/E-0045/results/tmp/ (CPU dry runs of longctx_validate.py, 48 KB); search_tf5/results/ (created by the first
  dry run before the --out path fix, only tmp/ inside); search_tf5/model/tf5/__pycache__/attention.py.cpython-312.pyc (py_compile
  of the .new file).
- Left on purpose: gs15 model copies in /SSD/actquant_rloop/models (~31 GB; needed by the gs15 smoke and full runs of this
  experiment; delete when E-0045 closes, per site notes); gs15 /SSD/actquant_rloop/E-0045 (code mirror for the runs; tools/gs15/
  clean.sh E-0045 after the results are pulled); /login2-data/leesangjun/venvs/tf4cpu and tf5cpu (scratch CPU venvs of exec_2, used by
  the CPU tests of this experiment; delete when E-0045 closes); helper E-0045/gs15smoke (ends by itself after launching the smoke,
  hard limit 13:50); results/unit/blackwell/{tf4,tf5}.pt (12 MB, the captured calls / logits behind compare.json).

## D-034 fixes (exec_7, 2026-12-08; search_tf5 only, search/ untouched)
Files changed (written as .new, then mv; pre-fix copies results/unit/d034/pre_src/, diff results/unit/d034/d034_fix.diff):
- `search_tf5/model/tf5/attention.py`: Q-004. `expand_flash_2d_mask_451` (kept the 0/1 values, 4.x parity) replaced by
  `gemv_additive_mask`: at the packed-decode call site (`forward_for_kivi_gemv_tf5`) every non-float mask (5.x boolean, a 0/1
  integer mask, the 2-D flash_attention_2 padding mask expanded to (B,1,q,kv)) becomes additive 0 / -inf; float masks pass
  unchanged. E-0048's kernels / quant/kivi_utils/* and model/tf5/kivi_packed.py are NOT changed. Note for E-0048: its
  `packed_decode_forward` (installed as KU.forward_for_kivi_gemv) is reached through this call site, so it now always receives an
  additive float mask (G2 below); it adds any float mask and converts only a boolean one, so a caller that bypasses
  forward_for_kivi_gemv_tf5 with a 0/1 integer mask would still add 0/1 there.
- `search_tf5/utils/func.py`: Q-006. New `yarn_rope_parameters(config)` / `apply_rope_yarn(config)`; `get_hfmodel` on
  transformers >= 5 passes `rope_parameters` = {rope_theta (kept), rope_type yarn, factor ROPE_YARN, original 32,768 for Qwen3 /
  max_position_embeddings otherwise} instead of the 4.x rope_scaling dict. The 4.x branch is byte-for-byte the old behaviour.
- `search_tf5/quant/base.py`: the AWQ loader calls `_uf.apply_rope_yarn(model_config)` (5.x: rope_parameters as above; 4.x: the
  old rope_scaling assignment).
Tests (`code/test_d034.py`, tf5cpu = torch 2.11 + transformers 5.26.0, tf4cpu = 4.51.3; CPU partitions drained, so run in the
scratch venvs on the login node as exec_2/3/6 did, < 1 min each; results/unit/d034/{tf5,tf4}_{pre,post}.{json,log}):
| check | what | tf5 pre | tf5 post |
|---|---|---|---|
| G1 | flash_attention_2, left-padded batch 2 (5 of 24 keys padded), real forward_for_kivi_gemv: max weight on padded keys; row-0 output vs unpadded reference | 0.0883; max abs 0.0568 | **0.0; 0.0** |
| G2 | mask handed to the packed decode fn (flash 2-D long, flash 2-D bool, sdpa 4-D bool) | int64 0/1 for both flash cases (padded 0, visible 1); sdpa already additive | **bf16 -inf / 0 in all three** |
| G3 | sdpa 4-D boolean mask (unchanged path) | weight 0, diff 0 | weight 0, diff 0 |
| Y1 Qwen3 / Llama | base.py loader, ROPE_YARN 2 and 4 -> rotary attention_scaling, effective factor, inv_freq vs a clean YaRN-N reference | TypeError (rope_theta None) both | **factor 2.0 / 4.0 exactly, scaling 1.0693 / 1.1386, inv_freq bitwise equal** |
| Y2 Qwen3 / Llama | get_hfmodel on a tiny checkpoint with the real rope config | TypeError both | **same as Y1, bitwise equal** |
(The pre run used the test before one fix of the test itself: Y2's reference was built with the real head_dim 128 instead of the
tiny model's 32; this only matters once the load succeeds, i.e. post; pre Y2 was a TypeError either way.)
Regression on the fixed tree: test_tf5_unit.py 6 / 6 ok (results/unit/d034/unit_tf5_post_d034.json; T2 padded weight 0,
equal to the 4.x additive path); test_fixes.py tf5 ALL_OK, F3 padded-key weight 0.0818 -> 0.0 (results/unit/d034/fixes/);
test_blackwell_policy.py tf5: all 10 captured tensors and the policy-check json bitwise equal to exec_5's (results/unit/d034/blackwell/).
tf4cpu (old stack, unchanged on purpose): Qwen3 ROPE_YARN 2 or 4 -> effective factor 1.25 (scaling 1.0223); **new finding: Llama-3.1
with ROPE_YARN N -> effective factor 1.0** (attention_scaling 1.0; rope_override sets original = max_position_embeddings = 131,072,
and 4.51.3 recomputes factor = 131,072 / 131,072; the llama3 scaling keys are replaced, so the model runs YaRN-1 = plain RoPE with
theta 5e5 instead of its llama3 rope).
Which earlier numbers each defect touched:
- Q-004: only packed (packing=True) decode with attn_implementation flash_attention_2 and a 2-D mask containing a 0 (padded batch > 1).
  In E-0045: none (every run is batch 1, mask None; gs15 grid and all pending jobs are batch 1). Elsewhere: any such run on the
  old stack (search/, unchanged) or on search_tf5 before this call; batch-1 runs, sdpa runs and fake-quant runs are untouched.
- Q-006 on 5.x: before the fix ROPE_YARN on search_tf5 + 5.26 raised TypeError in both loaders, so no 5.x number was made with a
  wrong factor; the gs15 grid set rope_parameters itself (info.json: factor 4.0) and is untouched. Old stack (search/ and the 4.x
  branch of search_tf5, unchanged): every Qwen3 run with ROPE_YARN / --rope_yarn used factor 1.25, every Llama-3.1 run with it used
  factor 1.0. The pending L40S tf4 FA2 long-context jobs set max_position_embeddings = 32,768 x 4 themselves (factor 4), unaffected.
  Existing probes tests/cache_avg.py and tests/kcache_avg.py pass rope_scaling= directly (not changed: probes are frozen); on 5.x
  they would still hit the TypeError.

D-034 note (exec_8), same class as Q-006 — **old stack, Llama-3.1 with ROPE_YARN=N runs YaRN factor 1.0** (plain RoPE theta 5e5,
the llama3 scaling replaced): search/utils/func.rope_override sets original_max_position_embeddings = max_position_embeddings
= 131,072 and 4.51.3 recomputes factor = 131,072 / 131,072 = 1 (attention_scaling 1.0). Every old-stack Llama-3.1 run with
ROPE_YARN / --rope_yarn used no YaRN and lost its llama3 rope. tf5 path: already fixed in exec_7 (results/unit/d034/tf5_post.json
Y1_base_py_llama / Y2_get_hfmodel_llama: effective factor 2.0 / 4.0 exactly, attention_scaling 1.0693 / 1.1386, inv_freq bitwise
equal to a clean YaRN-N reference; tf4_post.json: factor 1.0 for both N). search/ unchanged (D-034: only when no job uses it). No
E-0045 number is touched (the grid runs Llama without ROPE_YARN). For the PI to file next to Q-006.

## Chunked prefill diagnosis (exec_8, 2026-12-08)
Question (brief): chunked prefill (fake and packed) differs from fp at step 0 in 16 / 16 exec_7 runs while full / forced do not —
(a) KIVI semantics (later chunks attend to quantized earlier chunks) or (b) a bug in the chunked path?
Probe `code/chunk_diag.py` (same prompts `results/longctx/inputs/prompt_<m>_16384.pt` (P = 16,320), same chunk layout and KIVI
config as longctx_validate.py: 2-bit g128, K channel / V token, ThinK K 64, sink 8; sdpa); 13 runs per model, each prefill + 64
greedy tokens; per run vs fp_full: step-0 top-1, max |Δlogit|, JSD (full vocab), first greedy divergence, exact needle; layer-0
cache (K / V of layer 0 do not depend on attention) compared full vs chunked on the region quantized in both / FP in both.
Rbig = residual 16,384 (> P + 63: nothing quantized in prefill or decode). Summaries: results/chunkdiag/{gs15_tf5,gs14_tf4,tiny}_summary.md;
rows / pairs JSON in results/chunkdiag/<where>/.
Where: gs15 GPU 2 (RTXPro6000, actquant:tf5-gs15 = new stack, sdpa + Blackwell policy; `E-0045-cd-gs15-tf5`, 301 s); gs14 GPU 7
(L40S, image actquant:250423 = torch 2.5.1 cu121 + transformers 4.51.3 / hub 0.30.2 / hqq 0.2.8 from a PYTHONPATH copy of the
tf4cpu venv = old stack, sdpa; `E-0045-cd-gs14-tf4`, 682 s; no gs15 GPU was free at 12:15 and Slurm was drained); tiny CPU
(2-layer random model, fp32, real tokenizer and prompt, tf4cpu vs tf5cpu venvs, < 2 min). `model.config._attn_implementation`
= sdpa in all. The two GPU stacks are on different GPU types: compared only within each stack, never across.

Step 0 vs fp_full (max |Δlogit| / JSD / exact needle):
| run | gs15 new Llama | gs15 new Qwen3 | gs14 old Llama | gs14 old Qwen3 |
|---|---|---|---|---|
| fp_chunked | 0.22 / 2.8e-6 / yes | 0.63 / 0.0079 / yes | 0.22 / 2.4e-6 / yes | 1.13 / 0.023 / yes |
| fp_chunked_tailrem (2048s, remainder last) | 0.19 / 2.1e-6 / yes | 0.50 / 0.0041 / yes | 0.21 / 2.6e-6 / yes | 0.53 / 0.0060 / yes |
| fake_full_R128 | 0 / 0 / yes | 0 / 0 / no (div. step 3) | 0 / 0 / yes | 0 / 0 / no (div. 5) |
| **fake_chunked_R128** (exec_7 config) | **7.75 / 0.669 / no** | **4.28 / 0.305 / no** | **8.94 / 0.672 / no** | **4.56 / 0.323 / no** |
| fake_full_Rbig | 0 / 0 / yes | 0 / 0 / yes | 0 / 0 / yes | 0 / 0 / yes |
| fake_chunked_Rbig | 0.22 / 2.8e-6 / yes (= fp_chunked) | 0.63 / 0.0079 / yes (= fp_chunked) | 0.22 / 2.4e-6 / yes (=) | 1.13 / 0.023 / yes (=) |
| fake_full_R128_nothink | 0 / 0 / yes | 0 / 0 / no | 0 / 0 / yes | 0 / 0 / no |
| fake_chunked_R128_nothink | 7.48 / 0.534 / no | 4.31 / 0.287 / no | 9.06 / 0.514 / yes (step-0 margin 0: a top-1 tie; greedy = fp until step 23) | 3.75 / 0.347 / no |
| packed_full_Rbig | 0.21 / 1.3e-6 / yes | 0.38 / 0.0029 / yes | 0.22 / 1.6e-6 / yes | 0.41 / 0.0081 / yes |
| packed_chunked_Rbig | 0.23 / 4.7e-6 / yes | 0.38 / 0.0010 / yes | 0.19 / 1.1e-5 / yes | 0.97 / 0.032 / yes |
| packed_full_R128 | 0.21 / 1.3e-6 / yes | 0.38 / 0.0029 / no | error (no kivi_gemv in that image) | error |
| packed_chunked_R128 | 10.81 / 0.670 / no | 6.19 / 0.296 / no | error | error |
Layer-0 cache, full vs chunked (both stacks, both models identical pattern): fp: K and V bitwise equal; Rbig: bitwise equal;
R128_nothink: quantized region (K 14,208 positions quantized in both, V 16,192) bitwise equal, FP region bitwise equal;
R128 with ThinK: V bitwise equal, K differs on 16.0 % (Llama) / 10.9 % (Qwen3) of the both-quantized elements (max |Δ| 7.7 / 21.9:
different pruned channels, because the chunked ThinK keep mask is chosen from the first chunk's last 32 queries, the full one from
the prompt's last 32). Positions 14,208-16,256 are quantized in full prefill but FP in chunked (the last chunk's own keys stay
FP: KV_STRIDE_KEEP=1, by design since 11-07).
Backends (gs15): fp_chunked and fake / packed chunked use the same `offset_masked|mem_efficient` calls for chunks 2-8 (224 Llama /
252 Qwen3 = 7 chunks x layers) and `square_causal|flash` for chunk 1; so the attention backend is not what separates them.
Tiny CPU, old vs new stack: step-0 logits bitwise equal and greedy ids identical in all 22 CPU-runnable runs (2 x 11; the two
packed_R128 runs need CUDA); tiny pattern identical to the GPU one (fp_chunked / fake_chunked_Rbig 2-3e-7 from fp_full;
fake_chunked_R128 0.33 / 0.56; nothink 0.33 / 0.48).
Reading (facts): removing quantization from prefill (Rbig) removes the whole chunked-vs-full gap down to the fp chunked-vs-full bf16
level, on both stacks; with quantization, the stored cache is bitwise the full prefill's (nothink) yet the output differs, so the
difference is what the chunk queries attend to — quantized history. That is (a). None of the (b) candidates shows an effect: mask /
position ids / rotary (layer-0 K bitwise equal, fp chunked exact), sink and chunk-boundary vs residual / group handling (Rbig and
nothink caches bitwise equal), remainder-first layout (tailrem vs remfirst same level), ThinK per-chunk channel choice (removing
ThinK leaves the gap). The chunked-style rows of the exec_7 grid therefore measure KIVI 2-bit history at each chunk, not a port
defect; no fix and no rerun.
Examples (gs15, new stack): Llama fake_chunked_R128 `c2c731a6-2d6e-7b88-4f35-102a3cdcfb7d".\nT…` (answer `43a45ed3-03cf-51ea-…`;
step-0 log p -0.796, margin 0.125) vs fake_chunked_Rbig `43a45ed3-03cf-51ea-9c56-4123cd52c348".\nQ…` (log p -0.0035, margin 7.125);
Qwen3 packed_chunked_R128 `9854f8c3-429e-98f0-98a3-999999999999"\nOk…` (log p -2.40, margin 0.125) vs packed_chunked_Rbig exact
(log p -0.395, margin 1.625). Failure type of the 6 chunked-R128 GPU runs (fake / packed, ThinK on): well-formed wrong UUID 6 / 6 (Qwen3
with repeated-digit tails `…395959595959`, `…999999999999` in 2 of 3).
Side fact (not asked): packed with nothing quantized (packed_full_Rbig) already differs from fp at step 0 (Llama 0.21 / Qwen3 0.38
max |Δlogit|) while fake_full_Rbig is bitwise fp — the packed prefill path is numerically not the plain prefill (exec_6 saw the
same at R128); E-0048's area.

## Pre-existing defects (4.x behaviour kept for parity; PI decides separately)
(exec_7: both items below are now FIXED in search_tf5's 5.x path per D-034 — see "D-034 fixes (exec_7)"; search/ is unchanged.)
- **Qwen3 ROPE_YARN on transformers 4.51.3 gives YaRN factor 1.25, not the requested 4** (exec_6, CPU check, results deleted;
  reproduce with AutoConfig + ROPE_INIT_FUNCTIONS['yarn']): utils/func.get_hfmodel passes rope_scaling {factor 4.0,
  original_max_position_embeddings 32768} but leaves max_position_embeddings at 40,960, and 4.51.3's _compute_yarn_parameters
  replaces factor by max_position_embeddings / original_max_position_embeddings = 1.25 (attention scaling 1.0223 instead of
  1.1386; inv_freq differs by up to 3.8e-4). Every 4.x Qwen3 run with ROPE_YARN set used factor 1.25 (positions beyond ~40,960 are
  then extrapolated). On 5.26 the same kwarg drops rope_theta and crashes. longctx_validate.py sets max_position_embeddings =
  32,768 x factor on both stacks (factor exactly 4, bitwise-equal inv_freq across stacks); utils/func.py itself is unchanged.
- **Packed KIVI GEMV decode with flash_attention_2 and a padded 2-D mask** (search/model/kivi_utils.py update_causal_mask +
  forward_for_kivi_gemv, same in search_tf5 4.x and 5.x paths): the 2-D 0/1 padding mask is expanded to 4-D and ADDED to the logits,
  so visible keys get +1 and padded keys +0 instead of -inf: padded keys keep attention weight (CPU test F3: 0.082 total on 5 padded of
  24 keys; for equal raw logits the visible:padded weight ratio is e:1). Applies only when all of: packing=True (real KIVI GEMV
  decode), attn_implementation flash_attention_2, a 2-D mask with at least one 0 (left-padded batch > 1 or explicit padding), decode
  steps (single-query). Not affected: sdpa / eager (4-D additive masks), unpadded batches (mask None), fake-quant (packing=False) runs.

## Breakdown and outputs
(exec_8) Chunked-prefill diagnosis per model x stack x run, with failure types and examples: see "Chunked prefill diagnosis (exec_8)" above.
(exec_7) Long-context grid, gs15 RTXPro6000 (actquant:tf5-gs15, torch 2.11 / transformers 5.26, attn sdpa + Blackwell policy,
`model.config._attn_implementation` = sdpa in every run), json_kv needle prompt of L - 64 tokens, 64 greedy tokens. Full per-run
table (56 rows: peaks, seconds, per-phase backend counts, exact, divergence, JSD): results/longctx/gs15_summary.md; machine
form results/acceptance.json; texts / margins / top-256 log-probs: results/longctx/gs15_tf5_{llama,qwen3}/ (rows.jsonl, npz).
Acceptance rows (rev 1-2) that this data can decide:
- no OOM / no error: 56 / 56 runs; math-backend calls: 0 in every phase of every run. Backends used: prefill `square_causal|flash`
  (full / forced, and the first chunk), chunked `stride|offset_masked|mem_efficient`, decode fp `single_q|flash`, fake
  `decode_fake|single_q|flash`, packed `decode_packed|single_q|kivi_gemv`.
- linear memory (32K <= 1.15 x 2 x 16K): pass in 14 / 14 (model x mode x style) rows:
| model | mode | style | peak 16K | peak 32K | 64K | 128K | 32K/16K total | 32K/16K above weights |
|---|---|---|---|---|---|---|---|---|
| Llama | fp | full | 18.78 | 22.60 | 30.24 | 45.52 | 1.203 | 2.000 |
| Llama | fake | full / forced | 18.78 | 22.60 | 30.24 | 45.52 | 1.203 | 2.001 |
| Llama | fake | chunked | 17.54 | 20.03 | 25.03 | 35.03 | 1.142 | 1.969 |
| Llama | packed | full / forced | 17.02 | 19.05 | 23.11 | 31.24 | 1.119 | 1.989 |
| Llama | packed | chunked | 15.77 | 16.48 | 17.90 | 20.75 | 1.045 | 1.880 |
| Qwen3 | fp | full | 19.14 | 23.02 | 30.79 | 46.32 | 1.203 | 2.001 |
| Qwen3 | fake | full / forced | 19.14 | 23.02 | 30.79 | 46.32 | 1.203 | 2.001 |
| Qwen3 | fake | chunked | 18.08 | 20.83 | 26.33 | 37.33 | 1.152 | 1.976 |
| Qwen3 | packed | full / forced | 17.16 | 19.03 | 22.77 | 30.25 | 1.109 | 1.987 |
| Qwen3 | packed | chunked | 16.10 | 16.83 | 18.31 | 21.26 | 1.045 | 1.874 |
(prefill peak GiB incl. weights: Llama 14.96, Qwen3 15.26.) Decode peak at 128K: Llama fp 32.97 / fake 33.48 / packed 16.74;
Qwen3 fp 35.27 / fake 35.77 / packed 17.26. Seconds at 128K (prefill / 64-token decode): Llama fp 19.2 / 9.0, fake full 19.8 / 9.9,
packed full 19.9 / 3.4, packed chunked 73.4 / 3.4; Qwen3 fp 33.2 / 10.2, fake full 22.1 / 11.1, packed full 22.0 / 3.8, packed
chunked 82.8 / 3.8 (one run each, no repeats).
- JSD / greedy within the FP16 / compressed tolerances against the L40S FA2 path: NOT evaluable (L40S runs pending; acceptance.json
  `jsd_greedy_vs_L40S_FA2: null`).
Within-gs15 readings (facts):
- Exact needle (of 4 lengths): fp Llama 4 / 4, Qwen3 3 / 4 (64K wrong: `e6e61ff1-9225-…`, answer `191583fa-…`, step-0 log p
  -1.36, margin 1.125). Compressed full: Llama fake 2 / 4 (16K, 32K), packed 1 / 4 (16K); Qwen3 fake 0 / 4, packed 0 / 4.
  Chunked (fake and packed): 0 / 16, and the greedy output differs from fp at step 0 in all 16 (step-0 log p -0.8 to -3.2 vs fp
  -0.004 to -0.87; e.g. Llama 16K fake chunked step-0 margin 0.125 vs fp 7.0).
- Failure types (the 42 non-exact of 48 compressed runs, from the text before the first quote): well-formed wrong UUID 26 (first 4
  hex chars equal to the answer's: 6), malformed UUID 15 (first 4 equal: 4), repetition 1 (Llama 128K packed chunked:
  `a1b-0e-4b-0e-4b-0e-4b-…`).
- JSD to fp (forced style: compressed model decoding fp's greedy ids; mean over 64 steps / max; top-256 + tail lower bound):
  Llama fake 0.044 / 0.023 / 0.112 / 0.157 and packed 0.034 / 0.037 / 0.209 / 0.141 at 16K / 32K / 64K / 128K; Qwen3 fake 0.153 /
  0.088 / 0.240 / 0.114, packed 0.077 / 0.077 / 0.236 / 0.180. Per-run max >= 0.677 (ln 2 = 0.693 is the bound) in 14 of 16 forced runs (the other two: Llama 32K
  fake 0.361, packed 0.540).
- packed vs fake greedy: identical in 0 / 24 (first divergence 0 for every chunked run; 1-33 for full / forced).
- Examples. Win, Llama 16K packed full: `43a45ed3-03cf-51ea-9c56-4123cd52c348".\nQuestion: …` (exact, step-0 log p -0.0036,
  margin 7.0). Loss, Llama 128K packed full: `ea625d3c-ab4e-8a7c-…` (answer `ea9fce30-11e2-…`, step-0 log p -0.785 vs fp -0.874,
  step-1 margin 3.6). Loss, Qwen3 128K packed full: `ea98e420-70f6-…"\nBut the value is not in the JSON. …`. Loss, Qwen3 16K fake
  chunked: `7953555b-396e-459e-8a9e-395959595959"` (step-0 log p -1.78, margin 0.25).
(exec_6) Long-context smoke, 16K, gs15 RTXPro6000 (full table and texts: results/smoke/smoke.md "exec_6"):
| model | mode / style | exact | prefill peak GiB (weights) | decode peak GiB | backends | step-0 log p | first token diverging from fp |
|---|---|---|---|---|---|---|---|
| Llama | fp full | True | 18.78 (14.96) | 17.22 | flash / flash | -0.0036 | – |
| Llama | fake full / forced | True / True | 18.78 | 17.29 | flash / flash | -0.0036 | 33 |
| Llama | fake chunked | False | 17.54 | 17.29 | flash + mem_efficient / flash | -0.7956 | 0 |
| Llama | packed full / forced | True / True | 17.02 | 15.21 | flash / kivi_gemv | -0.0036 (-0.00362 vs fp -0.00356) | 33 |
| Llama | packed chunked | False | 15.77 | 15.22 | flash + mem_efficient / kivi_gemv | -2.3940 | 0 |
| Qwen3 | fp full | True | 19.14 (15.26) | 17.76 | flash / flash | -0.3928 | – |
| Qwen3 | fake full / forced | False / False | 19.14 | 17.83 | flash / flash | -0.3928 | 3 |
| Qwen3 | fake chunked | False | 18.08 | 17.83 | flash + mem_efficient / flash | -1.7784 | 0 |
| Qwen3 | packed full / forced | False / False | 17.16 | 15.54 | flash / kivi_gemv | -0.3462 | 5 |
| Qwen3 | packed chunked | False | 16.10 | 15.55 | flash + mem_efficient / kivi_gemv | -2.3989 | 0 |
Failure types counted (14 runs): 0 errors, 0 math calls; wrong needle 8 (all chunked runs: 4; Qwen3 compressed full / forced: 4).
Examples: win, Llama packed full: `43a45ed3-03cf-51ea-9c56-4123cd52c348".\nQuestion: what is the value of the key "3f7a2e69-…`
(exact; step-0 log p -0.0036). Loss, Qwen3 fake full: `43a580d0-049e-1722-9c6e-4f3b8d52f69d"\nBut the answer is not correct. …`
(answer 43a45ed3-03cf-51ea-…; matches fp for 3 tokens). Loss, Qwen3 packed chunked: `9854f8c3-429e-98f0-98a3-999999999999"\nOkay,
let's see. …` (step-0 log p -2.40). Fact: in packed mode the step-0 log p differs from fp on both models (Llama -0.00362 vs -0.00356,
Qwen3 -0.3462 vs -0.3928) while fake equals fp exactly; step 0 is the prefill output, so the packed prefill path does not
reproduce the unquantised prefill logits.
(exec_5) No GPU long-context units yet: the gs15 smoke waits for the model copy, the L40S pair for the maintenance. CPU only:
per mode x model call-class counts in results/unit/blackwell/compare.json (above).
No (B) GPU units yet (smoke queued). CPU port equivalence (tiny models, fp32): see results/unit/equiv/compare.json — every mode
bitwise equal old vs new; the KIVI path is active there (JSD to FP on the same stack: qwen3 stride 0.00050, qkv_output 0.00227;
llama stride 0.00038, qkv_output 0.00152).

## Deviations from the prereg
- Phase 2: wikitext-2 windows come from the TEST stream (as utils/data.get_wikitext2), not the train-split trainenc loader; forward
  modes are fixed by this executor (prereg does not name them): wiki stride 512, gov prefill + 512 (scored last 512).
- Qwen3 weights in (B) use the awq_table path (looked-up AWQ scales/clips) rather than a fresh run_awq per arch, so weight
  quantization inputs are identical on both stacks; the remaining old-vs-new difference is the stack itself.
- The prereg has no ```predictions block: scripts/score.py returns verdict "none" with that problem; acceptance is computed by
  code/acceptance.py from the prereg's Acceptance lines.
- Not covered by (B) or the CPU tests: the packed KIVI GEMV path end-to-end on 5.x (only its mask boundary is unit-tested), HQQ
  generate() on 5.x (cache class unit-tested with a stub quantizer), ROPE_YARN (get_hfmodel passes rope_scaling; 5.26 accepts it
  through a BC setter, untested).
- Build node: the prereg / brief say build on an RTXPro6000 node. All four RTXPro6000 nodes (n93-n96) are `drng` with
  "ADMIN: MAINTENANCE" on 12-07 19:4x, so the build job is on the 48 GB pool (L40S,RTX6000ADA,A6000). The image content does not
  depend on the build node's GPU (CUDA code is compiled for the explicit arch list incl. sm_120, no runtime-probe). The RTXPro6000
  check job is queued and waits for the maintenance to end. Does not change any acceptance row.
- Site rule "start every command with the hub 0.30.2 / transformers 4.51.3 wheel install" is NOT applied to tf5_job.sh commands:
  it would downgrade the new image to transformers 4.51.3 (5.26.0 needs huggingface-hub >= 2.4).

## Problems / what a fix round needs
- tf5_job.sh inherits cpu_job.sh's `trap cleanup 0` whose bare `exit` may return cleanup.sh's code rather than the workload's;
  the check verdict is therefore read from `results/check/<type>.json` ("pass") and the `PASS` / `FAIL` line in the log, not rc alone.
- Local pip on the login node is Python 3.9, so the 5.26 wheel was fetched by URL (sha256 2d004b7a…62dd1) into results/tf5_src.
- The search_tf5 copy carries search/'s old `quant/kivi_utils/kivi_gemv.cpython-311-*.so` (torch 2.5.1 build) and `build/`; the
  new image's python decides which loads (the image-installed `kivi_gemv` in site-packages when cwd is not quant/kivi_utils).
  check_gpu.py records `kivi_gemv.__file__`.
- RTXPro6000 (n93-n96) is in ADMIN maintenance (drng) on 12-07; E-0045-check-RTXPro6000 (1750137) waits for it. Acceptance needs
  RTXPro6000 to pass, so phase 1 cannot close until that partition returns.
- The image installs the newest `hqq` (requirements.txt pins 0.2.2); HQQ is outside (B) and its port is last (design H11). Pin it
  in a rebuild if HQQ numbers ever need old-stack comparability.
- If the build fails at `pip install` resolution (pymoo==0.6.1.3 wheels for the base image's Python, lm-eval etc.), the log
  `results/logs/E-0045-build.log` shows it; optional packages (lm-eval, wonderwords, pydacefit) only log "OPTIONAL INSTALL FAILED".
- (exec_4) The job ids in the next item are now the -r2 ones: build 1750588, checks 1750589-1750594, prep/smokes 1750595-1750599.
- Phase 2 next call: when the maintenance ends and 1750136 / 1750198-1750202 finished: read results/check/*.json, run
  `bash code/finalize.sh smoke` + `python scripts/score.py experiments/E-0045 --results results/smoke`, record in smoke.md; if the
  smoke runs end to end, `bash code/submit_phase2.sh full`, then finalize. Codex code review 1 done (code_review_1.md); its three
  findings are fixed in exec_3 (Fix round 1). A second review of the fix diff (results/unit/fixes/fix1.diff) is the PI's call.
- exec_3 ran its tiny-model CPU tests (seconds each) in the scratch venvs on the login node, as exec_2 did: the cluster is drained
  (every partition incl. CPU) and the brief restricted this call to CPU tests.
- (phase 1 note) Next call: read `results/check/<type>.json` + logs, record pass / fail per GPU type here; after the Codex design review, write
  the port under search_tf5/model/tf5/ and run the smoke / sanity (FP16 old vs new on L40S).
