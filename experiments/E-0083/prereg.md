# E-0083 — which long-context benchmarks can tell hybrid compression recipes apart? (screening, development items)
kind: feasibility / measurement (no win / kill predictions). Where: gs15 GPU 1 (more when idle); <= 8 GPU-h.

## Why
E-0068's 16K / 64K retrieval is at 98-100% in every arm, so T-4 rests on GSM8K alone. The user asked which benchmarks to
run. A benchmark is usable only if full precision is below ceiling, runs rarely hit the token cap, and KV4 and KV2
differ by more than noise.

## Arms (Qwen3.5-4B, W4 as E-0068, state PACE48): KV16, KV4, KV2 (KIVI). Non-thinking, greedy.
## Candidates, 50 development items each at 32K and (where it exists) 128K
- RULER, own seeds: multi-key NIAH (niah_multikey_3), multi-value NIAH, variable tracking, common words, frequent words.
- HELMET, items outside every project verdict set: json_kv, kilt_nq, kilt_hotpotqa, icl_banking77, icl_clinic150.
- MRCR (openai/mrcr, local), 8-needle, shortest lengths >= 32K.
Prefill in two ways on one task per family: whole prompt then quantize (E-0068), and 1,024-token chunks quantized as
they are written (E-0080: the only one whose peak falls with KV bits).

## Report
Per task x length x arm: score, KV4 - KV2 and KV16 - KV4 paired with 95% interval, cap rate, output examples, seconds per
item, and the items needed for a paired half-width of 4 points. Label: USABLE (KV16 in [.20, .92], cap rate < 10%,
KV16 - KV2 lower 95% > 0), SATURATED, FLOOR, or INSENSITIVE. Items used here never enter a verdict set (ids saved).
