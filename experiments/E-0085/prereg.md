# E-0085 — dense Qwen3-8B: the W / KV comparator ladder under long generation and long input (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPUs 6, 7; <= 20 GPU-h.

## Why
User 2026-12-10: dense models must not be left out, and the regime of interest is long context with long generation.
Every dense number so far is long input + short output (E-0062). No dense arm has a long-generation accuracy, so no
dense long-generation question can be sized.

## Arms (Qwen3-8B; project AWQ table with asym clipping; KIVI KV as in E-0062)
fp16 · W4 + KV4 · W4 + KV3 · W4 + KV2 · knapsack pick at 5.155 GiB · grid pick at 5.155 GiB (E-0022 / E-0023 archs).

## Endpoints (development items; nothing here is a verdict)
1. Short input, long output: 100 MATH test problems outside MATH-500 and outside E-0078's 120, thinking, 16K cap.
2. Long input, long output: 32K-token context with thinking, 8K generation cap, 50 items each of two tasks: variable
   tracking (RULER generator of E-0083) and json_kv (E-0083's generator, 32K).
3. The same long-input items without thinking (short output).
Per arm: accuracy, cap rate, tokens, accuracy among runs finished in every arm (labelled post-treatment), failure
types, examples; paired differences vs fp16 and W4 + KV4; seconds per item.

## Use
Sizes the next dense question: which tasks separate the arms and how many items a 5-point effect needs. Rank changes
between endpoints are described, not claimed (100 items).
