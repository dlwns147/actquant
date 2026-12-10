# E-0080 — measured peak memory of the hybrid W / KV / state recipes with packed live caches (engineering, T-4 blocker)
kind: engineering / measurement (no win / kill predictions). Where: gs15 GPUs 1, 2, 6; <= 10 GPU-h.

## Why
Every T-4 claim compares recipes "at equal peak memory", but E-0068's bytes are projections: it ran dense fake-quantized
tensors (audit_1: "a measured equal-byte claim needs an equivalent packed arm and a live-buffer inventory"). The
frontier names the same gap (feedback, queues, scales and workspace counted at the real high-water mark). Directives
D-031 / D-032 ask for packing and kernels. Without this no T-4 allocation can be judged.

## What it builds and measures (Qwen3.5-4B, weights W4 packed)
Arms: KV16 · KV4 · KV2 (KIVI, E-0068 settings) · progressive KV4 -> KV2 (E-0078), each with state FP32, PACE48 and
S8EF where the packed form exists. Reuse the packed KIVI cache and kernels of E-0051 and the project's packing code.
1. Correctness: packed vs E-0068's fake-quant path on 8 prompts x 512 decode steps: per-step logit difference, argmax
   agreement, first divergence; every mismatch explained, never averaged away.
2. Live inventory: per arm, every resident buffer (codes, scales, zeros, FP window, recurrent and conv state, EF
   residual, queues, unpack workspace) in bytes, against torch's allocated peak; unexplained bytes < 2%.
3. Measured peak (prefill and decode separately): context 16K, 32K, 64K, 128K x batch 1, 4, 16 where it fits; the
   progressive arm's transient during the shrink included. Compare with E-0068's formula: ratio per cell.
4. Decode throughput per arm (tokens/s), since unpacking costs time.

## Use
Replaces the formula in knowledge/hybrid_memory_model.md for T-4 preregs: which arms are truly at equal peak. If
workspace erases the KV4 -> KV2 saving (measured saving < 50% of the projected 8.0 GiB at 128K x 16, or at the largest
cell that fits), the "KV is the lever" reading is withdrawn.
