# Survey 2026-12-12: termination, loops and reasoning length under KV / state compression (user D-076: '4는 gap 이 뭔지 정확히 파악')

Sources: scouts/261212-0441-survey-termination/codex.md (Codex reader), scouts/261212-0441-survey-termination/claude.md (Claude reader). Both newest-first through 2026-12-12.

## Merged open gaps
1. Cap / loop rates under KV QUANTIZATION are not reported anywhere (measured only for eviction or weight quantization; Kitty KIVI-2 -41 MATH points at a 4K cap with no cap count). Same-positions precision change split into completion / delayed completion / persistent loops: unmeasured (BreadthKV changes coverage and precision together).
2. Early exit / stop-or-continue under a quantized cache: untested (ReCo = eviction; spurious-termination 2609.03633: weak attention to an injected </think>; nobody tested low-bit KV weakening that read).
3. Loop- or termination-aware KV precision promotion: nothing (Kitty boosts by magnitude, LoopGuard prunes, RTAQ protects weights).
4. Hybrid state rounding x KV bits at equal memory by length: unmeasured (HybridQuant adds the two only teacher-forced); sub-8-bit state has no cap / loop breakdown; Qwen3.5-4B already loops 22.9% under greedy (Antidoom).
5. Calibration that predicts eventual cap / loop per allocation from a short prefix, validated on held-out long generations: none (teacher-forced KL ranks near-baseline quality at rho ~ 0; QDA lowest-KL still 12/191 caps).

## Codex reader: What is open
## What is open

1. **KV precision, length, loops, and termination.** The closest byte-matched study already continues capped traces and reports exactly how many finish. What remains unresolved is the effect of changing KV precision **at the same retained positions** on three distinct outcomes: ordinary completion, delayed completion, and persistent periodic repetition. BreadthKV changes both token coverage and precision. [BreadthKV, §5 and Table 11](https://arxiv.org/html/2610.05685)

2. **Early exit under compressed memory.** Candidate-level early exit exists. The missing comparison is a single-trace stop-or-continue decision under KV or state compression that reports premature exits on solvable items, final-answer accuracy, and total runtime memory including any helper. KV-Rescue screens only base candidates and can continue from a full-context helper. [KV-Rescue, equations 5–7 and Table 1](https://arxiv.org/html/2608.15797)

3. **Loop-aware eviction or precision promotion.** Sentence repetition already drives eviction, and uncertainty already changes the amount pruned. I found no matched-memory result in which an impending-loop signal promotes specific KV entries or heads, with an ablation showing fewer persistent loops at the same byte budget. The closest evidence measures generation length for sentence-aware eviction and accuracy for reversing uncertainty-guided pruning. [SkipKV, Figures 2–4 and official results](https://github.com/TTTTTTris/SkipKV) · [RoCoKV, §3.4, Table 2](https://arxiv.org/html/2611.25433)

4. **Recurrent rounding in hybrids.** State-only rounding effects, head-selective recovery, and low-precision checkpoint feedback all have published evidence. The unfilled comparison couples them to attention-KV allocation under fixed quantized weights and equal measured runtime memory, with both long input and long output. Which cap hits persist also depends on the model, so a single aggregate cap rate cannot settle this comparison. [Lost in Rounding, Tables 2–3](https://arxiv.org/html/2611.12127) · [ReplaySSM, Tables 12–13](https://arxiv.org/html/2610.13778)

5. **Calibration that predicts generation failure.** A calibrated online failure alarm exists, and end-to-end calibration already selects KV bit-width. I found no disjoint, held-out evaluation showing that a short prefix predicts **separate eventual cap and loop probabilities** across KV or state allocations, with reported lead time and false-alarm rate. This distinction matters because a detector can recognize repetition after it starts, and an allocator can select a width by running calibration problems to completion. Neither result establishes advance prediction. [Calibrated e-CUSUM, §§6.3–7](https://arxiv.org/html/2607.11317) · [BreadthKV, §3, end-to-end calibration](https://arxiv.org/html/2610.05685)
## Claude reader: What is open
## What is open

**1. Effect of KV quantization on reasoning length, loops and termination.** No paper reports cap or loop rates under KV *quantization*. Every measured cap or loop rate is for eviction (EpiKV cap table; Random Attention Table 7) or weight quantization (2612.11997, already in the map). Kitty reports KIVI-2 losing 41 points on MATH at a 4,096-token cap but never says how many runs hit that cap (Kitty Table 1). VaSE links large-range values both to loops under eviction and to HQQ reconstruction error (§4.3), but leaves the quantized end-to-end run as future work (Appendix E).

**2. Early exit or thinking-length control under KV or state compression.** No method has been tested on a quantized cache. The closest are ReCo (eviction plus early stopping, abstract only) and the spurious-termination paper. That paper shows an injected `</think>` fails when attention to it is too weak (2609.03633 abstract). Nobody has tested whether a low-bit cache weakens that read.

**3. Termination-aware or loop-aware KV allocation, eviction or precision promotion.** There is still nothing. The closest pieces are:
- Kitty's runtime channel boost, ranked by magnitude rather than termination.
- LoopGuard's pruning (already in the map).
- RTAQ's termination experts, for weights only (already in the map).

Nothing raises KV precision when a loop starts.

**4. Recurrent-state rounding and reasoning length in hybrids (the area you asked to pin down).**

What is now established:
- RNE rounding of the state at 16 bits lengthens output: +37–40% tokens on Nemotron 3 Super with accuracy flat (§4.3, Table 9).
- bf16 on Qwen3.5-9B: −0.079 MATH-500 and cut-offs 285→370 per 1,000 (sglang#51531).
- Stochastic rounding (SR) or per-block scales fix it.
- The gap the next study must close is specific:
  - **(a) The fp16 result can't be explained yet.** fp16 RNE on Qwen3.5-9B still costs −0.021±0.008 pooled, with cut-offs +29–31. Under the pure-bias account in 2611.12127 (already in the map), 3 extra mantissa bits should shrink this. Nobody has measured how bias versus resolution scales between bf16, fp16 and INT8 with length or caps as the endpoint. Only the Weyl-dither paper compares rounding rules, and only on teacher-forced KL with ≤1.4B models (2609.39185 limitations).
  - **(b) No sub-8-bit state has a cap or loop breakdown.** LeapQuant 4-bit averages 78.3 and counts repetition-stopped runs as truncated, but reports no separate rate.
  - **(c) No study mixes KV bits in the attention layers with the state rounding rule** at equal memory on length. 2611.38968 (already in the map) adds the two errors only under teacher forcing.
  - **(d) The unquantized baseline is already high.** Qwen3.5-4B loops 22.9% of the time under greedy decoding (Antidoom). No paper reports excess length *over* this baseline for Qwen3.5-2B or 4B under state rounding.
  - **(e) The Nemotron case lengthens output without losing accuracy.** It is not split into loops, extra checking or a late EOS (§4.3).

**5. Calibration metrics that predict generation failure under quantization.**
- Proxies so far only catch grossly broken builds: truncation or repetition statistics, and perplexity at ≥10× (2609.05881).
- Teacher-forced KL shows the misses. The lowest-KL QDA checkpoint still hit the cap 12/191 times versus 3 for the original model (QDA, already in the map). Near-baseline KL already ranks quality at ρ≈0 (byteshape, also in the map).
- Steering Under Compression finds failure is a step function in length.
- No paper predicts cap or loop rate from calibration-time signals and validates it on held-out long generations.

Not verified: the Nemotron 3 Ultra checkpointing passage, and the numbers for AMS, RoCoKV, ReCo and the spurious-termination paper (abstracts only, or PDFs I couldn't read). The search index had no December-2026 KV-quantization papers beyond those already in the map.
