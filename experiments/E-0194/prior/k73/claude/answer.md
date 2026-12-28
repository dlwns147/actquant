```
VERDICT: GO
No published work prices a per-head state or KV width cut by its effect on free generations: whether the text still fits the memory left, the KV bytes of the tokens it adds or saves, and whether its answer matches the uncompressed model's. Fixed-text prices miss a large failure: at a 6-bit state, 99.5 % of GSM8K generations ran to the 4,096-token budget, against 48.5 % for bf16 (2611.38968 §6.6). How much per-head pricing on free text gains over fixed-text pricing at the same cap is size unknown. That gain (X vs G/N at equal cap) is the first measurement.

Closest works (full text opened)
- BreadthKV, arxiv.org/abs/2610.05685 (2026-10). §3 reports KV memory-time, which "counts both the budget and the output length". Shared: the bytes of longer outputs are charged. Differs: one bit width per model ("one bit-width per model and budget", §2), KV only, eviction, a token cap. Warning: "the per-head version scored below a fixed 4-bit width" (§5.2).
- MetaKV, 2609.07966 (2026-09). §3.1 scores "the proportion of test prompts answered correctly without exceeding the user's constraints". Shared: value = fits × right. Differs: needs correctness labels; picks one of 10 whole-prompt configs from predictions; no attribution to heads; no state.
- RLKV, arxiv.org/abs/2510.08525 (2025-10). Heads are scored on the model's own samples, with a reward "based solely on final answer correctness" (§3.2). Shared: head value comes from free generation. Differs: needs labels, evicts rather than lowering precision, prices no bytes or length.
- 2611.38968 (2026-11, arm S). It reads widths off "the Pareto frontier of memory against loss" at 512 tokens (§4.5), uses uniform widths, and cites the 99.5 % above.
- ThinKV 2510.01290 (2025-10): "pure quantization can inflate generation length by up to 5.1×" (§6.3). Precision is set by thought type and does not account for length.
- PM-KVQ 2505.18610: block sensitivity by a first-order Taylor score on 2,048-token RedPajama text (§3.2, §4.1.1). This is a fixed-text price.

Is the need real? Yes. Long-reasoning serving on hybrids under a per-request cap. Today people use uniform widths, or fixed-text sensitivity (GGA+PW, PM-KVQ) plus a token cap.

Baselines a plan must beat
- GGA+PW DP (arm G) and PM-KVQ.
- Plan-level search on the same free-generation value (MetaKV/EvolKV style), to show that attributing value to heads adds anything.
- A single global width (BreadthKV).
- Noise risk: 166/200 suffixes changed from cache construction alone (2607.28495), so per-head attribution needs paired seeds.

Settings (each also marked inherited or ours)
- Exit: ours (natural end, no forced end). Forcing an answer recovers a median 20 % of lost accuracy (2612.11997, listing).
- Cap: ours (by ledger). MetaKV measures peak (MAPE 7.7 %); BreadthKV charges memory-time.
- Items: ours (chosen because the original ends). bf16 itself hit the budget 48.5 % of the time (2611.38968).
- S arm: ours (S without error feedback). With feedback, 6-bit state rises from .105 to .560 on GSM8K (2611.38968).
- PM-KVQ widths: inherited (user). Paper uses 16>8>4>2 and shrinks only once the budget is full (§3.1).
- Added forgetting: hand-found, kappa 2 planned (step 193). Doubling decay cut length 11.7–18.6 % and raised accuracy from 66.5 to 76.0 (2611.40077, listing).
- Sampling: inherited (model card; engine side still OPEN). A fixed seed gives about 12× the per-token KL of fresh draws (RER-Q, listing).
- Exact window: inherited (user). Sinks matter: up to 81 % key error cut (2508.04257, listing).
- Running state precision: inherited (PW). BF16 running state lost 11.1 points (2612.07603, listing).
- Others (W4 AWQ, KIVI g128 + Hadamard, PW queue 8): no published work sets them otherwise for this comparison.

ids
2610.05685 part (one global width)
2609.07966 part (labels, whole-prompt configs)
2510.08525 part (labels, eviction)
2611.38968 different (fixed-text grid)
2510.01290 different (fixed type-to-precision rule)
2505.18610 different (fixed-text Taylor)
2610.39931 different (FP snapshot cost)
2509.08315 part (labelled fitness, layer groups, no length)
2510.10964 part (memory counts tokens; global configs)
2607.16892 different (reservation only)
2612.29580 different (diagnosis, listing)
2611.37751 part (termination-aware, weights, listing)
2606.02011v2 different (listing)
2612.11997 different (listing)
2608.04771 different (listing)
2612.07603 different (listing)
Seen only in listing: all marked "listing", plus 2611.40077 and 2508.04257.
Would not open as PDF: 2610.05685 and 2510.10964 (HTML read instead).
```

Sources:
- [BreadthKV 2610.05685](https://arxiv.org/html/2610.05685)
- [MetaKV 2609.07966](https://arxiv.org/html/2609.07966)
- [RLKV 2510.08525](https://arxiv.org/html/2510.08525)
- [Joint KV + state quantization 2611.38968](https://arxiv.org/html/2611.38968)
- [ThinKV 2510.01290](https://arxiv.org/html/2510.01290)
- [PM-KVQ 2505.18610](https://arxiv.org/html/2505.18610)
- [EvolKV 2509.08315](https://arxiv.org/html/2509.08315)
- [Not All Bits Are Equal 2510.10964](https://arxiv.org/html/2510.10964)
