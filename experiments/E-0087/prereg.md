# E-0087 — which long-reasoning benchmarks to use (Q-019 stage 1, measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPU 3, then any lane that ends; <= 14 GPU-h.

## Why
User 2026-12-10: choose the long-reasoning benchmarks before measuring long reasoning. GSM8K is easy and MATH at a 16K
cap stops 54-67% of runs, so accuracy there mixes correctness with finishing in time.

## Design
Models: Qwen3.5-4B (hybrid) and Qwen3-8B (dense), thinking mode, recommended sampler, per-item seeds shared by arms.
Arms, the two extremes only: full precision; W4 + KV2 (hybrid: E-0068 a3 with PACE48; dense: E-0085's w4kv2).
Items (none from MATH-500, E-0078, E-0085): MATH test levels 3-5, 40; GPQA-Diamond, 40 (ids saved, excluded from any
later verdict); AIME 2024, 30. Cap 32,768 tokens, also read at 16,384.

## Report, per benchmark x model
FP accuracy; cap rate at 16K and 32K; median tokens; FP - KV2 gap paired with 95% interval; seconds per item; items and
GPU-h needed per arm for a paired half-width of 5 points. Label: USE (FP accuracy .30-.92, FP cap rate at 32K <= 15%,
affordable: <= 5 GPU-h per arm), COSTLY, TOO EASY, TOO HARD, CAPPED.

## Use
Stage 2 runs on the benchmarks labelled USE for both models. If none is, take the one with the lowest FP cap rate and
report finish rate and accuracy-given-finish separately. MATH-500 stays untouched for stage 3.
