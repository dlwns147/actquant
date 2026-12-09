# E-0077 — priced-PARK fact for C-0159: the survivor ceiling of a progressive KV schedule (from stored outputs, no GPU)
kind: feasibility (no win / kill predictions; not a result on C-0159). Where: CPU only.

## Fact
On E-0068's stored thinking-16K outputs (Qwen3.5-4B, 300 GSM8K items): arms a2 (W4 + KV4 + S8EF) and a3 (W4 + KV2 +
S8EF). For a shrink point T_s in {4K, 6K, 8K, 10K, 12K} generated tokens: eligible items = unfinished at T_s in BOTH
arms (no EOS before T_s); on those, acc(a2) and acc(a3) at 16K, the ceiling = acc(a2) - acc(a3) with paired bootstrap
95% interval, the eligible rate, and the split of the a3 failures (cap / wrong number). Also: a0 and a4 for context,
and the same at the closing of each arm alone.

## Decision after it (fixed by the gate)
Ceiling at 8K < 0.08 or projected eligible < 120 of 450 -> C-0159 REJECT (graveyard). Ceiling >= 0.15 and enough
eligible -> a two-arm hard-math run (KV4 / static KV2, ~100 problems) as the next feasibility step. In between -> the
PI decides with the interval.
