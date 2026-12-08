status: smoke_pending        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0051

Smoke run id: **E-0051-smoke** (queued by helper E-0051/smoke-queue, not yet started: no free gs15 GPU in exec_3).
CPU sanity job E-0051-unit3-cpu still running (rotated half of unit section C).

## Milestones
- [x] code written: code/run51.py, prep_inputs.py, finalize.py, packed_ext.py (exec_2); code/csrc/packed3.cu,
      code/packed3.py, code/hqq_bitpack_ref.py, code/unit51.py, code/gpu_queue.sh (exec_3, D-038); packed_ext.py
      changed for the 3-bit path (exec_3)
- [x] inputs prepared (E-0051-prep-gs15, done rc 0): results/inputs/{llama,qwen3}.pt, cfgs.json (8 Qwen3 + 12 Llama
      configurations), manifest.json
- [~] sanity test: CPU part A / B / C-unrotated PASS bit for bit (results/smoke/smoke.md); C-rotated pending (CPU);
      GPU part (real kernels, section D) queued in E-0051-smoke
- [ ] smoke through the production scorer — queued (E-0051-smoke), score.py not yet run
- [ ] full run launched
- [ ] done

## 3-bit packed KV (D-038)
- Layout: HQQ pack_3bit_32 (10 codes per int32 at shifts 27, 24, …, 0; 2 spare bits), applied along the head dim for
  both K and V: codes (B, nkv, T, 13) int32 for D = 128 (3.25 bits / code; 2 pad codes per token). Channel d = 13 k + r
  is in word r at shift 27 - 3k = pack_3bit_32 on the [D, N] tensor. KIVI's quantisation groups are unchanged
  (K per-channel: g tokens per channel, scale / min (B, nkv, D, T/g); V per-token: g channels, (B, nkv, T, D/g)).
  Packing along D lets K grow by whole flushes (128 tokens are not a multiple of 10).
- Kernels (code/csrc/packed3.cu, own JIT extension e51_packed3; E-0048's files unchanged): qk3 (thread per token, all
  GQA heads, fp32 logits with the softmax scale inside, d in natural order) and pv3 (split-K over tokens, fp32 partial
  sums reduced in fixed order). Dequantisation rnd(rnd(code * scale) + min) in the cache dtype = fake_quant's arithmetic.
  2 / 4-bit layers keep E-0048's packed_attn kernels.
- Unit result so far (CPU references of the kernels): packing equals HQQ's bit for bit; codes and dequantised values
  equal fake_quant's for 2 / 3 / 4 bit, g32 / g128, K and V; whole cache (mixed 2/3/4-bit layers, ThinK K + V
  pruning, sink 8, residual 128, flush crossed) bit-identical K / V and masks vs the fake cache, decode output within
  bf16 rounding (max rel 0.0038). Details: results/smoke/smoke.md.

## Smoke plan (E-0051-smoke, one gs15 GPU, tf5, sdpa prefill in both modes)
unit51.py --device cuda (sections A-D; D = qk3 / pv3 kernels vs references, T up to 16,384, bf16 / fp16) && run51.py
llama b3_g32_t1, b2_g128_t1 and qwen3 s0le6 (1 gov window, 2 wiki windows, 2 json_kv, 1 niah each, both modes) &&
finalize.py -> results/smoke. The helper pulls results/ and appends the end line to jobs.jsonl when it ends.

## Next call (after the smoke ends)
1. Read results/smoke/smoke.md, results/smoke/unit51_cuda.json, results/logs/E-0051-smoke.log, and
   results/smoke/unit51_cpu.json (written when E-0051-unit3-cpu ends).
2. `python scripts/score.py experiments/E-0051 --results results/smoke` (the prereg has no `predictions` block, an
   engineering prereg: score.py reports no win / kill rows; the acceptance is finalize.py's acceptance.json).
3. Full run: 20 configurations (8 Qwen3, 12 Llama) as shards on free gs15 GPUs (smoke timings decide the shard size;
   estimate ~45 min / configuration on one GPU, ~15 GPU-h of the 20 GPU-h budget), then finalize.sh.

## Calls
- 2026-12-09 exec_1 / exec_2: inputs prepared on gs15 (Slurm CPU partitions drained); code written; first CPU unit
  test failed on a V unpack bug (fixed); exec_2 stopped by the PI to add D-038.
- 2026-12-09 exec_3: implemented HQQ-layout 3-bit pack / unpack for K and V and the packed3 decode kernels; stopped
  E-0051-unit-cpu2 (superseded code); CPU unit test E-0051-unit3-cpu (A, B, C-unrotated pass bit for bit); queued the
  GPU smoke via helper (no free GPU). Files: code/csrc/packed3.cu, code/packed3.py, code/hqq_bitpack_ref.py,
  code/unit51.py, code/gpu_queue.sh (new); code/packed_ext.py (changed); results/smoke/smoke.md, report.md,
  jobs.jsonl. Nothing outside experiments/E-0051 changed.

## Breakdown and outputs
Not yet (no metric run).

## Deviations from the prereg
- 3-bit packing: the prereg allowed "3-bit codes in 4-bit storage" or a new implementation; D-038 chose HQQ's 3-bit
  bitpacking, implemented as above (3.25 bits / code at D = 128, not 3.0). It does not change what the acceptance rows
  compare (same codes and dequantised values as fake, checked bit for bit).
- The prereg's Llama ThinK V pruning: supported by the packed path (packed_ext.py masks V before quantising and the
  quantised-part output after), so no setting is recorded as missing.

## Problems / what a fix round needs
- No gs15 GPU free during exec_3 (E-0050 holds them); the smoke waits in the helper's queue.
- The CPU unit test is slow (bf16 on CPU: ~28 min per half of section C); the GPU smoke repeats it.

## Cleanup
- Deleted: results/tmp/ (empty); exited containers of exec_2 (prep-gs15, unit-cpu) were already gone; stopped and
  removed container aqrl_E-0051_E-0051-unit-cpu2 (superseded).
- Left on purpose: gs15 /SSD/actquant_rloop/E-0051 (3.0 GB: pushed code, inputs, home/ with JIT kernel builds 125 MB)
  — the smoke and the full run need it; delete with tools/gs15/clean.sh E-0051 when E-0051 closes. Container
  aqrl_E-0051_E-0051-unit3-cpu (running; remove when it exits). Helper E-0051/smoke-queue (pid 3885760, login node,
  self-limited to 12 h, exits after pulling the smoke). code/unit_cpu.py (superseded by unit51.py, kept: cited by the
  E-0051-unit-cpu / unit-cpu2 lines of jobs.jsonl).
