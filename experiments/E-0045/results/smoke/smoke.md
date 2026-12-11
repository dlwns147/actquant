# E-0045 smoke (phase 2) — PENDING on the cluster maintenance

## Sanity test 1 (done, CPU, no GPU needed): port equivalence old stack vs new stack
- what: `code/port_equiv.py` run once in /login2-data/leesangjun/venvs/tf4cpu (torch 2.5.1+cpu, transformers 4.51.3 -> 4.x path) and once in
  /login2-data/leesangjun/venvs/tf5cpu (torch 2.11.0+cpu, transformers 5.26.0 -> model/tf5 path), identical tiny random Qwen3 (3 layers,
  head_dim 64, GQA 8/2) and Llama (llama3 rope) weights, fp32; KIVI fake cache + ThinK (K 16 dims, layers 0/2) + sink 8 + Hadamard
  rotation + head-granular bits (k layer 1 [2,4], v layer 2 [4,2]), R=32, g32; modes: FP no cache, prefill 236 + answer 64,
  stride 64 from 0, greedy generate 40 tokens (output_logits), cache-free quant_kv_output forward. `code/compare_equiv.py`.
- expected: bitwise-equal logits / tokens / inv_freq in every mode; tolerance 0 (max |Δ logit| = 0).
- actual (results/unit/equiv/compare.json): bitwise_equal = true and max |Δ logit| = 0.0 in all 13 entries (qwen3 and llama: fp,
  prefill_answer, stride, gen_logits, gen_seq, qkv_output; llama inv_freq). The compressed path is active: JSD to FP on the
  same stack 0.0005 (qwen3 stride) / 0.0023 (qwen3 qkv_output) / 0.0004 / 0.0015 (llama). PASS.

## Sanity test 2 (done, CPU): 5.x-only unit tests `code/test_tf5_unit.py` -> results/unit/unit_tf5.json: ALL_PASS
T1 imports (evaluator, utils.*, quant.*, model.* incl. model.replace -> model.tf5.replace; 4.x-only qwen3_kivi / generation fail to
import on 5.26 as expected and are never imported there), T2 GEMV mask (review corr. 3: padded key weight 0.0 converted vs 0.2695
with the raw boolean mask; equal to the 4.x additive-mask result), T3 4.51.3 sdpa bool == additive mask, T4 mask sizes (prefill 80
-> (100, 0), stride mask (1,1,20,100) with row sums 81..100, decode mask None), T5 HQQ flush rule (review corr. 2: separate K/V
args (axis 1, 2 bit, g64) / (axis 0, 4 bit, g32); flush at steps 7 and 15 = the 4.x rule; the 5.x rule would also flush at 6 and
14), T6 rotation + head-bits rebinding reaches the 5.x cache (4 rotated fake_quant calls in a 2-layer prefill).

## GPU smoke (one window each: 1 wiki, 1 gov, 1 json_kv) — queued, not run
| run_id | job | what |
|---|---|---|
| E-0045-prep | 1750198 | CPU, old image: identical inputs (results/b_inputs) |
| E-0045-smoke-old-L40S-qwen3 | 1750199 | old image, Qwen3-8B FP16 + knap7 |
| E-0045-smoke-old-L40S-llama | 1750200 | old image, Llama-3.1-8B-Instruct FP16 + kivi2_think64 |
| E-0045-smoke-new-L40S-qwen3 | 1750201 | new image (afterok build 1750136), same |
| E-0045-smoke-new-L40S-llama | 1750202 | new image, same |
All PENDING at 2026-12-07 20:16: every GPU and CPU partition is `draining` with "ADMIN: MAINTENANCE".
Check after they end: `bash code/finalize.sh smoke` (writes results/smoke/{per_unit.jsonl, metrics.json, acceptance.json,
breakdown.md}), then `python scripts/score.py experiments/E-0045 --results results/smoke`.
Expected score.py output: `verdict: none` with the single problem "no ```predictions block with rows in prereg.md" (the prereg is an
engineering prereg without win / kill rows; checked on synthetic smoke files). The acceptance quantities come from code/acceptance.py.

## Code hash
`find code -type f | sort | xargs sha256sum | sha256sum` (inside experiments/E-0045) at the smoke submission:
097d38b4c9cf2b707b0d03aca08363a9003a6f14adfd97eb8a09b9750a55f300

## Fix round 1 (exec_3, 2026-12-07, after code_review_1.md) — CPU sanity, old stack vs new stack
Expected: every recorded tensor bitwise equal, tf4cpu (torch 2.5.1 + tf 4.51.3) vs tf5cpu (torch 2.11 + tf 5.26), fp32 tiny
Qwen3 / Llama (E-0045 equivalence weights); F3 in bf16. Tolerance: 0 (bitwise). Script code/test_fixes.py, compare code/compare_fixes.py
-> results/unit/fixes/compare_fixes.{json,txt}.
| test | before the fix (tf5_pre vs tf4_ref) | after (tf5_post vs tf4_ref) |
|---|---|---|
| F1 HQQ explicit cache, prefill 40 + 20 decode (flushes at steps 8, 16), qwen3 / llama | TypeError `update() got an unexpected keyword argument 'kwargs'` | bitwise equal (logits, tokens, layer-0 dequantized K/V) |
| F1 HQQ generate() 20 tokens, qwen3 / llama | same TypeError | bitwise equal (logits, tokens) |
| F2 no-cache, mask None, position_ids [0..31,0..31], plain + quant_kv_output, qwen3 / llama | reset: max abs logit 1.80 / 1.84 (qwen3), 1.59 / 1.75 (llama), top-1 agree 0.50; contiguous / None ids bitwise equal | bitwise equal (all 12 tensors) |
| F3 packed GEMV decode, flash_attention_2, left-padded 2-D mask | padded-key weight 0.195 (mask skipped) vs 4.x 0.082; max abs out 0.079 | bitwise equal (out, weights; padded-key weight 0.0818) |
HQQ on CPU: HQQQuantizedCache._quantize calls Quantizer.cuda (CUDA-only); the test replaces only that method on BOTH stacks
with the same quantize call minus the device move (fp32 compute). hqq 0.2.8.post1 (+ einops, termcolor) installed --no-deps into tf4cpu.
Re-runs on the final code: code/test_tf5_unit.py ALL_PASS (results/unit/unit_tf5_fix1.json); full CPU equivalence probe
(results/unit/equiv_fix1/compare.txt): 12 of 13 tensors bitwise equal; qwen3/fp (plain FP model, no port code) differs by max 3.48e-05
in this call's first tf4 run. Three tf4 repeats: 2 of 3 are bitwise equal to tf5 (all 13 tensors, results/unit/equiv_fix1/tf4_repeat1.pt),
1 reproduces the 3.48e-05 -> old-stack CPU run-to-run nondeterminism (results/unit/equiv_fix1/tf4_repeat.txt).
Code hash after the fix round (inside experiments/E-0045): 7dd742db00d45b66e4877af2a44c0a479825ed809d0374540ed08ab7923f1315
(new files code/test_fixes.py, code/compare_fixes.py; the job scripts are unchanged, so the pending smoke jobs need no resubmission and
will run the fixed search_tf5 code when they start). search_tf5/model/tf5 sha256: attention.py e5072981…, caches.py e01466aa…,
convert.py 15ad408c…. Diff of the fix: results/unit/fixes/fix1.diff.

## Blackwell attention policy (exec_5, 2026-12-08; prereg rev 1-2) — CPU sanity done, GPU smoke pending
Sanity (CPU, tiny Qwen3 / Llama, fp32, identical weights; tf4cpu 4.x path = reference, tf5cpu port + policy):
- expected: per SDPA call identical (q, k) shapes, is_causal and mask (additive form), and bitwise-equal logits in 5 modes x 2
  models; tolerance 0. actual (results/unit/blackwell/compare.json): ALL_PASS — every count / shape / is_causal / mask equal,
  max |Δ logit| 0.0, top-1 agreement 1.0.
- expected: decision table never lists MATH; offset causal without a mask raises. actual (tf5_policy_checks.json P1): PASS.
- expected: pinned path (forced on CPU) runs FLASH for square causal / single query with output equal to unpinned; masked call
  without an EFFICIENT kernel raises (strict) or records math (strict=0). actual (P4): as expected, max |Δ| 0.0.
- prior 5.x unit tests on the new attention.py: ALL_PASS (results/unit/blackwell/unit_tf5_policy.json).
GPU smoke (one item: Llama-3.1-8B-Instruct, L = 16,384, modes fp / fake / packed, styles full / chunked / forced):
| run_id | where | state |
|---|---|---|
| E-0045-lc-gs15-smoke-llama | gs15 RTXPro6000, actquant:tf5-gs15 | launched by helper E-0045/gs15smoke after the model copy |
| E-0045-lc-smoke-L40S-tf4fa2-llama | slurm 1750697 L40S, old image, flash_attention_2 | PENDING (maintenance) |
| E-0045-lc-smoke-L40S-tf5sdpa-llama | slurm 1750698 L40S, new image, policy | PENDING (afterok build-r2) |
Expected on the gs15 smoke: every run error None, math_calls 0, backend_prefill shows prefill|square_causal|flash (or
mem_efficient) and stride|offset_masked|mem_efficient for chunked, backend_decode decode_fake|single_q|flash (fake) /
single_q|kivi_gemv (packed). Check: `python3 code/compare_longctx.py results/smoke/longctx_cmp.json
gs15=results/smoke/longctx_gs15_llama [l40s_fa2=results/smoke/longctx_L40S_tf4fa2_llama ...]`.
score.py: this prereg has no ```predictions block (engineering prereg; see "Deviations"), so score.py gives verdict "none".
Code hash at the end of exec_5: b8e5c92a47ece8661b86db4865bcacf53fa137ba1e74b1bd7788098401e755dc

## exec_6 (2026-12-08) — long-context GPU smoke on gs15 (RTXPro6000 sm_120, actquant:tf5-gs15, sdpa + Blackwell policy)
Fixes before it ran clean (each found by a smoke attempt; logs kept):
1. attempt 1 (`results/logs/E-0045-lc-gs15-smoke-llama.attempt1.log`): `ValueError: Version 2 of 'kernels-community/rotary' is
   not available in the local cache and Hugging Face Hub is in offline mode` — transformers 5.26 `from_pretrained` calls
   `kernelize()` by default (env USE_HUB_KERNELS defaults YES). Fix: `os.environ.setdefault("USE_HUB_KERNELS", "0")` before
   transformers is imported in code/longctx_validate.py, code/regress_b.py, code/check_gpu.py (also keeps the 4.x layer numerics:
   no hub layer replacement).
2. attempt 2 (`results/logs/E-0045-lc-gs15-smoke-llama.log`, results/smoke/longctx_gs15_llama/): 6 of 7 runs clean; packed /
   chunked `AssertionError: Stride value tokens (1984) must be divisible by v_group_size (128)` (16,320-token prompt, 2,048
   chunks -> trailing chunk 1,984; the packed 4.x cache requires stride chunks % 128 == 0). Fix (probe only): first chunk =
   P mod 2,048 (1,984), then 2,048-token chunks (recorded per row as `chunks`).
3. -r2 (`E-0045-lc-gs15-smoke-llama-r2`, results/smoke/longctx_gs15_llama_r2/, 42 s): expected per run error None, math_calls 0,
   backends prefill flash / stride mem_efficient / decode flash (fake) or kivi_gemv (packed). Actual: ALL 7 runs as expected.

| mode | style | exact | prefill s | prefill peak GiB | decode peak GiB | backend prefill | backend decode | lp step0 | first divergence vs fp |
|---|---|---|---|---|---|---|---|---|---|
| fp | full | True | 1.27 | 18.78 | 17.22 | plain square_causal flash 32 | plain single_q flash 2016 | -0.0036 | – |
| fake | full | True | 1.16 | 18.78 | 17.29 | prefill square_causal flash 32 | decode_fake single_q flash 2016 | -0.0036 | 33 |
| fake | chunked | **False** | 1.82 | 17.54 | 17.29 | + stride offset_masked mem_efficient 224 | decode_fake flash 2016 | -0.7956 | 0 |
| fake | forced | True | 1.05 | 18.78 | 17.29 | flash 32 | decode_fake flash 2016 | -0.0036 | (forced) |
| packed | full | True | 1.41 | 17.02 | 15.21 | flash 32 | decode_packed kivi_gemv 2016 | -0.0036 | 33 |
| packed | chunked | **False** | 2.28 | 15.77 | 15.22 | + stride mem_efficient 224 | kivi_gemv 2016 | -2.3940 | 0 |
| packed | forced | True | 1.04 | 17.02 | 15.21 | flash 32 | kivi_gemv 2016 | -0.0036 | (forced) |
(weights 14.96-14.97 GiB; Llama-3.1-8B-Instruct, L = 16,384 incl. 64 generated, answer 43a45ed3-03cf-51ea-9c56-4123cd52c348.)
Outputs: full / forced styles answer the needle exactly (fp text `43a45ed3-03cf-51ea-9c56-4123cd52c348".\nQuestion: what is the
value of the key "e9bbf1d7-…`). Chunked styles read the needle through the 2-bit cache written by earlier chunks and answer a
different UUID: fake `c2c731a6-2d6e-7b88-4f35-102a3cdcfb7d".\nThe JSON object contains …` (step-0 log p -0.80), packed
`d8dec2a8-4ba7-3f84-db9a-c584a4243d0a".\nQuestion: …` (log p -2.39). Attempt 2 (trailing 1,984 chunk) gave fake chunked
`43a45ed3-03cf-5199-…` (step-0 log p -1.27): chunked outputs depend on the chunk layout.
Torch warning in the packed path (192x): "Using a non-tuple sequence for multidimensional indexing is deprecated … In pytorch 2.9
this will be interpreted as tensor index" at `unpacked_v_code = ((v_code[packed_indices] >> …` (kivi_utils, E-0048's files; not edited).
score.py: no ```predictions block in this prereg -> verdict "none" (unchanged; see report "Deviations").
