# E-0084 — the missing KV3 cell of the hybrid comparator ladder (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPU 5; <= 6 GPU-h.

## Why
The T-4 menu is KV 2-4 bits (user 12-09), but on the 4B verdict model only KV4 and KV2 have accuracies. On fixed text KV3
costs .0015 nats against KV2's .0122 (E-0079). A static KV3 is the comparator every later KV allocation must beat.

## Arms (Qwen3.5-4B, W4 and S8EF state exactly as E-0068's a2 / a3)
a2k3: KIVI KV3. a2mix: KV2 on every attention layer except the last two (27, 31), which get KV4 (2.5 b mean; the two
layers come from E-0079's split A, not from these items). References reused: E-0068 a2 (KV4), a3 (KV2), audited.

## Endpoints
E-0068's 300 GSM8K items and seeds: non-thinking greedy and sampled, thinking 16K. Accuracy, cap rate, loops, paired
differences vs a2 and a3 with intervals. KV bytes per arm by E-0080's accounting.

## Use
Comparator table only. These 300 items are development for any later allocation; no method is selected on them.
