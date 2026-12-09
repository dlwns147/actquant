# E-0066 — reasoning-evaluation protocol for hybrid quantization (feasibility; blocker of T-4 reasoning claims)
kind: feasibility / measurement (no win / kill predictions). Where: gs15 GPUs 0, 1, 3, 4, 6.

## Why (blocker)
Every T-4 reasoning result so far is read at a 4,096-token thinking cap on Qwen3.5: E-0061 (2B BF16 GSM8K 0.365 with
78/200 capped), E-0064 (2B FP ~0.15 with 85% capped on its running draw), E-0065 (2B FP dev 0.18-0.19, 79-82% capped,
~40% of caps already contain the gold inside open thinking). At this cap the 2B score measures termination, not
reasoning, so C-0152 (parked), the E-0064 2B level, and the W3 / KV2 "reasoning collapse" of E-0061 are confounded by
the cap. This check picks a protocol in which the BF16 model rarely caps and quantized gaps are measurable.

## What it measures (GSM8K TRAIN dev items only; 100 items; E-0064 token-level scorer: </think> then EOS before cap,
last number after </think>)
1. Qwen3.5-2B and Qwen3.5-4B, BF16 (weights, KV, native state): accuracy, cap rate, tokens to </think>, loop rate at
   thinking caps 4K / 8K / 16K / 32K (one 32K run, caps read as truncation of the same generation where valid), and in
   non-thinking mode (enable_thinking False, 1K cap).
2. The same for three quantized cells on 2B (E-0061 r2 files): W3 (AWQ+GPTQ g128), KV2 (E-0061 KIVI), S8 RTN state
   (E-0063 arms) — to see whether each gap grows, shrinks or vanishes once the cap no longer binds.
3. Wall-clock per arm at each cap, to price the protocol (GPU-h per 300 items x arm).
Sampler: E-0064's (T 1.0, top_p 0.95, top_k 20, seed 64000 + item) and greedy for BF16 only.

## Decision after it
The T-4 reasoning protocol = the smallest cap (or non-thinking mode) at which BF16 caps on <= 10% of items, provided
the quantized gaps there are >= 2 paired SE; recorded as a decisions row and used by every later hybrid reasoning
prereg. If no such cap fits 64 GPU-h per 300 x 6 arms, say so and choose non-thinking mode.
