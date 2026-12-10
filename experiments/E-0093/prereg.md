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
