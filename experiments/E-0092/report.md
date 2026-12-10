status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0092

## Milestones
- [x] Step 1: venv + vLLM 0.35.0 + W4 export (results/logs/01_venv.log, 02_save_w4.log)
- [x] Step 2: KIVI fake-quant KV hook; bit-exact against the project KIVIFakeCache on random tensors (results/smoke/hook_test.json)
- [x] vLLM end-to-end smoke (W4 + KV2, hook counts = expected; results/smoke/vllm_*.summary.json)
- [ ] Steps 3-4 code (prereg locked 12-10 09:59, sha 54289d23…) + smoke
- [ ] launch.sh / finalize.sh, status ready

## What works (steps 1-2)
- **venv**: `/SSD/actquant_rloop/venv_vllm` (uv, Python 3.12, 8.8 GB): vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1.
  The project env is untouched. vLLM 0.35 has `qwen3_5.py` (Qwen3.5 hybrid); not tried (dense first, per prereg).
- **W4 weights**: dequantized BF16 export of E-0085's W4 arm (project AWQ table `Qwen3-8B_w234_g128_pileval128x512_asym_bf16`,
  asym clip, all linears 4-bit g128; built with E-0085's `build_ev` / `arch_of` / `ev.sample`), saved with the original
  checkpoint keys to `/SSD/actquant_rloop/E-0092/qwen3-8b-w4` (16 GB, outside the project). 36/36 layers of q/k/v/o/gate/up/down
  and both layernorms changed (AWQ scales folded), embed / lm_head / q_norm / k_norm / final norm unchanged
  (`E0092_export.json`). vLLM loads it as a plain BF16 Qwen3 checkpoint (no vLLM AWQ kernel involved).
- **KV hook** (`code/kvq.py`): wraps the attention impl's `forward`; after the original forward (vLLM has written the new
  tokens' FP K/V to the paged cache and attended over them) it gathers the slots that just became eligible and
  fake-quantizes them in place: K (channel scheme) per 128-token residual block when the block's last token is written,
  block 0 keeps its first ceil(8/g)·g tokens FP; V (token scheme) at position p once p+128 is written, p < 8 FP;
  Hadamard rotation around every quantization (the project default); per-layer K/V bits and group sizes from the arch;
  a 16-bit layer in a mixed arch is still passed through fake_quant(16) as the project cache does, an all-16 arch runs
  with the hook off (as E-0085's fp16 engine). One host sync per step. Same rule as engine85 / KIVIFakeCache: the
  current step attends FP, later steps read the quantized values.
- **Unit test** (`code/ref_kivi.py` in the project env → `code/test_hook.py` in the venv): 3 requests (prompts 300 / 128 / 5,
  400 / 400 / 300 decode tokens; C prefilled mid-run inside a decode batch), 4 layers covering K/V bits 2/3/4/16 and
  group sizes 32/64/128, shuffled paged cache with block 16 (every 128-token K group spans 8 pages). Result:
  **bit-exact** (max abs 0, 0 differing elements) for all 24 request × layer × tensor cases; the reference changed
  28-90% of elements (quantization RMS 0.07-0.79), so the test is not vacuous.
- **Engine settings** (`code/v92.py build()`): in-process engine core (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), TRITON_ATTN
  backend, no prefix caching, no chunked prefill (`max_num_batched_tokens = max_model_len`), piecewise CUDA graphs
  (attention and the hook run eagerly between graph pieces), fixed KV pool (`kv_cache_memory_bytes`).
  FLASH_ATTN does not run on this machine: its FA2 binary has only PTX for sm_120, which driver 580.178 (CUDA 13.0)
  cannot JIT (`cudaErrorUnsupportedPtxVersion`).
- **In-engine counts**: every vLLM smoke checks hook work against the token arithmetic (V tokens = Σ max(0, N−136),
  K blocks = Σ ⌊N/128⌋, prefill tokens = Σ prompt): equal in every run without preemption. One run whose KV pool
  shrank to 67K tokens (another process grew) preempted and recomputed requests (extra prefill), which is why the
  KV pool is now fixed and prefill tokens are counted (a recomputed request attends FP once: a deviation from HF).
- **Outputs**: W4+KV2 greedy MATH thinking text is coherent (results/smoke/vllm_w4kv2.jsonl).

## Throughput so far (GPU 7, shared: the co-located E-0090 job kept it at 93-99% util; 1024 tokens, greedy, MATH prompts)
| run | batch | hook | tok/s | note |
|---|---|---|---|---|
| w4 | 8 | off | 324 | |
| w4kv2 | 8 | eager | 209 | before the per-layer sync fix |
| w4 | 64 | off | 1809 | KV 106K tokens |
| w4kv2 | 64 | eager | 935 | before the fix |
| w4kv2 | 64 | eager | 1143 | after the fix, but preempted (KV 67K) |
| w4 | 16 | off | 609 | 3 GiB KV, 21 GiB cap |
| w4kv2 | 16 | eager | 416 | |
| w4kv2 | 16 | torch.compile | 336 | bit-exact too, slower: eager stays default |
The hook costs ~12 ms per decode step at batch 16 (~0.35 ms per layer, launch-bound); a fused Triton gather-quantize-
scatter kernel would remove most of it (not done).

## Calls
- 2026-12-10 exec_1: built steps 1-2 (venv, W4 export, hook, unit test, vLLM smokes); then steps 3-4 code.
  Files: experiments/E-0092/{report.md, code/*, results/*}. Outside the project tree: /SSD/actquant_rloop/venv_vllm
  (venv), /SSD/actquant_rloop/E-0092/qwen3-8b-w4 (W4 export). (The brief's rules text names E-0086; this call ran E-0092.)

## Breakdown and outputs

## Deviations from the prereg

## Problems / what a fix round needs

## Cleanup

## PI (Q-024, 10:40)
status: cancelled — superseded by D-055 (dense uses the packed KIVI kernel). exec_1 stopped during the build.
