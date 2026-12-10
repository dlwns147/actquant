# Candidates (batch 261210-0052-pi-progressive-EmvB; order random; source hidden)

## K1
- title: At equal peak KV memory, does a shrinking KV width beat the best static allocation on long reasoning in a hybrid, and is the nested code (4 b levels contain the 2 b levels) what makes the shrink free?
- frontier_row: goal 1 "what no method here demonstrates"; goal 2 row 5 (PM-KVQ, arXiv:2505.18610, dense, weights fixed)
- new_since_rejection: family PI-6 / PI-7 / PI-6r was rejected. New observation E-0078 (exploratory; it ran after the PI overrode a gate stop, so it is motivation only): Qwen3.5-4B, 120 hard MATH, one seed, per-sequence KV peak equal at the 16K cap (97.8 MiB): KV4 -> KV2 at 8K .433 vs static KV2 .325, +.108 [.033, .183], 17 / 4; KV4 .458 at 162 MiB. PI-7's objections: recent-token protection is identical in both arms here (the same KIVI 32-token window), so it cannot explain the gap.
- root_question: Peak memory is set at the last token, so earlier tokens can be held wider for free. A rejected derivation said this slack has no value because the end state equals the static one. E-0078 suggests it has. Is that gain real on fresh items, does it survive against the strongest STATIC allocation at the same peak (per-layer K/V widths in {2,3,4} with cheaper scales, not only uniform KV2), and does re-quantizing stored values cost nothing only for nested widths (15 = 3 x 5 levels, so 4 b -> 2 b is nearly a fresh 2 b quantization; 3 b -> 2 b, 7 vs 3 levels, is not nested)?
- contribution: Win: the peak-memory allocation problem for long generation gets a time axis that static grid / knapsack search cannot express, with a rule (nested widths, shrink point where the wide peak equals the final narrow peak) usable without a length predictor. Loss: a better static allocation closes the gap, so static search stays sufficient.
- source_type: pi (user 2026-12-09: extend PM-KVQ; "peak memory matters, so why dynamic"; E-0078)
- thesis: T-4 (and T-3)
- hypothesis: on MATH-500 at a 16K cap, the nested 4 -> 2 b schedule beats the best static allocation of the same measured peak by >= .05; at matched peak the non-nested 3 -> 2 b schedule gains less than half as much as a 3 -> 2 b schedule re-quantized from full-precision values (an oracle that isolates re-quantization loss).
- rival: (a) the static comparator was weak: scales and zeros are about a third of KV2 bytes, so group-64 scales or per-layer widths at the same peak close >= 2/3 of the gap; (b) the gain is only faster completion inside an arbitrary cap and vanishes at 32K.
- estimand: paired accuracy, schedule minus best static allocation, at equal measured peak KV bytes; secondary: the same at a 32K cap on a subset.
- poc: 4B, W4, PACE48; static comparator picked on MATH train only; 450 fresh MATH-500 problems x 3 arms at 16K (~11 GPU-h by E-0078's walls) + 100 x 2 at 32K (~5 GPU-h) + oracle arm (~4 GPU-h).
- win_kill: Win: schedule - best static >= .05 with lower 95% > 0. Kill: upper 95% < .05.
- cost: ~20 GPU-h.
