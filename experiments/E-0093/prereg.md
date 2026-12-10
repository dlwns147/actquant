# E-0093 — do quantized results change with batch size, and why? (validity probe; user 2026-12-10)
kind: feasibility / validity (no win / kill predictions). User: batch is kept at 1 partly because "1이상이되면 실제 값이
달라지는 현상" — values change when batch > 1. E-0085 / E-0089 (dense, engine85, batch 24) and E-0090 (hybrid, B = 50)
already run batched, so their validity depends on the answer.

## Questions
1. Systematic (bug-like) differences: with left padding, do pad tokens enter KIVI quantization groups (K per-channel
   groups over tokens, residual window counts, scale / zero statistics), position ids or the hybrid state / conv
   buffers? Test: for each sequence in a padded batch, compare its stored K / V codes, scales and zeros (fake path: the
   quantize-dequantize outputs) with the same sequence run alone; must be bit-identical apart from pad positions.
2. Numeric (non-batch-invariant kernels): with the codec verified, the one-step logits of the same prefix at batch 1 vs
   batch 24 (max abs, KL) for fp16 and W4+KV2, dense and hybrid; greedy first-divergence position over 1,024 tokens.
3. Does it matter for accuracy: the same 100 MATH items (E-0085's) and seeds at batch 1 vs batch 24, W4+KV2 dense,
   thinking 16K: paired accuracy and cap-rate differences with 95% intervals.

## Use
If 1 fails: a bug; affected runs (E-0085, E-0089, E-0090) get a fix round and re-run of the affected arms. If 1 passes
and 2 shows only kernel-order noise: batching is valid when every arm of a comparison runs at the same batch, and 3
tells whether per-item noise matters. Fix options reported: pad-aware grouping, length bucketing / no padding,
batch-invariant kernels.

## Added (user 2026-12-10: "vllm 이 해결을 할수 잇는 걸로 앎")
4. vLLM route: vLLM has a batch-invariance mode (`VLLM_BATCH_INVARIANT=1`; docs list compute capability >= 8.0 and
   Qwen3 among validated models; Qwen3.5 hybrid not listed) and paged / variable-length batching without padding.
   Once E-0092's fake-quant KV hook passes its checks: with the mode on, logits of the same prefix at batch 1 vs 24
   (fp16 and W4+KV2 dense) must be bitwise identical, and greedy 1,024-token continuations identical; throughput cost
   of the mode vs off is reported. If it holds, batched evaluation moves to this path and the HF-engine padding
   question (1) matters only for already-run results.

## Added (user D-054: solve it in our engine)
5. Fixes in our engine, each verified: (a) packed attention `pv_out` split count chosen from T only (it now depends on
   B: blocks_per_kv = 4 x SMs // (B x nkv)); (b) pad-free quantization (per-sequence prefill then batched decode, or
   group boundaries per sequence with pads excluded); (c) batch-invariant GEMM / RMSNorm / softmax / reductions
   (batch_invariant_ops-style overrides or fixed-tile kernels). Acceptance: for dense Qwen3-8B, fp16 and W4+KV2 (fake
   path and KIVI-packed path), logits of 8 mixed-length prompts at batch 1 vs batch 8 vs batch 24 bitwise identical at
   every step of a 1,024-token greedy continuation; throughput cost vs the current engine reported. Hybrid after dense.
   Files used by running jobs are never edited in place: fixed copies live in experiments/E-0093/code.
