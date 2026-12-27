# Codex: GO
```text
VERDICT: GO — Whether switching decay according to remaining post-compression capacity improves naturally completed correct answers over fixed faster forgetting at identical memory remains unmeasured, size unknown.

The steps are (1) share bytes between KV and state, (2) calculate tokens still affordable after planned reductions, (3) increase recurrent decay during decoding from that countdown, (4) score correct natural completion before exhaustion.

Closest full texts

[Forget Faster](https://arxiv.org/pdf/2611.40077), 2026-11, p.4. “An edit is applied once, before serving, and adds no operations at inference.” Establishes the intervention and outcome. Table 1, 4B AIME, κ=2 reduces budget hits 46.7→21.7%, accuracy +20 points. Missing step 3’s timing.

[Cannot Forget](https://arxiv.org/pdf/2612.29580), 2026-12, Appendix E, Table 16. “fp32, slowest 10% shortened” gives 9B accuracy 58.3→65.8%, budget hits 41.0→30.2%. Selective decay without the countdown.

[Joint quantization](https://arxiv.org/pdf/2611.38968), 2026-11, Eq.14. “Given a total memory budget B (in bits) for the two caches at context length T”. Optimizes widths at specified T, no decay control.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), 2025-05, revised 2026-07, §3.1. “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Responds to occupancy by changing KV precision.

[Budget Guidance](https://arxiv.org/pdf/2506.13752), 2025-06, Eq.1. “predict the remaining length distribution”. Conditions token probabilities on remaining allowance, without recurrent decay.

Need and decisive comparison

Hybrid inference operators already lose correct completions to prolonged reasoning. Compare fixed κ=2, fixed slow-head acceleration, and tuned fixed κ under identical codecs. Crucially, if final capacity is deterministic, the proposed countdown equals a precomputed token-position schedule. Compare that schedule too. First measure paired accuracy gains on fresh unselected questions at measured peak bytes.

Settings

Weights — Forget Faster Appendix A uses BF16 and FP32 state. W4 transfer unknown.
Items — Its 2B edit finishes 79/161 previously unfinished questions. Selection excludes that opportunity.
Sampling inherited — Appendix A uses 1/.95/20 plus presence penalty 1.5. Engine unverified.
Cap — Cannot Forget §4.3 doubling to 64K recovers roughly half the loss.
Exact window — PM-KVQ p.3 additionally protects first token. Effect unknown.
KV code — PM-KVQ Table 4 shrinking implementation changes pass@1 12.08→38.33%.
State codec inherited — [GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, §5.1 uses eight FP8 writes. Clip/lambda unverified.
Forgetting — κ=2 effect above.
PM-KVQ — 16→8→4→2, channel reparameterization. Port effect unknown.
GGA+PW — 32 FP16 pivots retained. Table 1 @4+PW beats STEP+PW 69.83→63.67 in reverse comparison.
U — Joint §6.6 feedback raises KV4/S6 accuracy .100→.555, requiring extra storage.
Metric — Forget Faster counts 34K hits wrong. Completion effects above.

IDs († listing/notes only)

2611.40077 | part | fixed decay
2612.29580 | part | fixed selective decay
2611.38968 | part | shared allocation
2505.18610 | part | occupancy-triggered demotion
2505.18610v2 | part | revised progressive demotion
2610.39931 | part | offline state allocation
2612.12491 | part | risk-scheduled answer probes
2612.12635 | part | forced terminator threshold
†2611.12127 | part | rounding changes completion
†2604.12374 | part | stochastic rounding reduces verbosity
†2608.27513 | part | decay determines precision
†2608.30386 | different | decay predicts checkpoint lifetime
†2610.14754 | part | decay informs KV eviction
†2610.14754v2 | part | same eviction direction
†2603.08727 | part | online demotion and eviction
†2612.18060 | part | pressure triggers KV demotion
†2610.18642 | part | budgeted KV allocation
†2610.05685 | part | bytes determine sample count
†OpenReview:b6qQmQ2F13 | part | memory determines reasoning allowance
†2607.16892 | part | reserves uncertain output lengths
†2607.05316 | part | predicts remaining generation
†2603.10335 | part | predicts length before decoding
†2510.01290 | part | thought-conditioned compression
†2608.04771 | part | compression changes output length
†2610.03007 | part | eviction changes cap hits
†2609.06473 | part | compressed-model length steering
†2606.00206 | part | suppresses hesitation tokens
†2609.39801 | part | static token penalties
†2610.19934 | part | restores termination through steering
†2611.37751 | part | protects termination experts
†2612.11997 | part | measures nontermination
†2609.03633 | different | repairs forced exit
†2605.05561 | different | prevents premature stopping
†2607.11317 | different | monitors repetition risk
†2611.21946 | different | intervenes to extract answers
†2604.10044 | different | prunes looping history
†2608.15797 | different | aborts and replaces candidates

All five closest PDFs opened.
```

# Claude: GO
```
VERDICT: GO — nobody has published a decay (forgetting) increase triggered by remaining memory. The only published decay edit is a fixed κ=2. It gains at long budgets (Qwen3.5-4B MATH-Dev at 16K tokens: +12.5 pp, unfinished 17.0→9.0 %) and loses at short ones (2B GSM8K: −1.4/−2.1 pp at 1K/2K; κ=3: −5.5/−8.4 pp at 2K/4K; 2611.40077 App. E, Tables 11–12). What a trigger adds over fixed κ=2 under a joint KV+state memory cap with quantized state is size unknown. Measuring it is the first experiment: triggered vs fixed κ=2 vs none, at equal cap.

Closest works (full text opened unless marked):
- Forget Faster, Think Shorter, arXiv 2611.40077 (2026-11). §3: the decay edit applies to "every recurrent head in every recurrent layer", "once, before serving, and adds no operations at inference". FP32 state, token budgets only, no memory cap or quantization. Shares: added forgetting shortens reasoning so more traces finish before the cap. Differs at the decision step: fixed, never switched mid-generation. Its Limitations name only random-sign and per-layer edits as next steps.
- Budget Guidance, arXiv 2506.13752 (Findings ACL 2026). §3.1: "use the remaining length distribution to modulate the unconditional distribution and then renormalize", applied at each paragraph start. Table 1: DS-7B AIME24 33.3 vs 16.7 for budget forcing. Shares: an online controller that reads the remaining budget. Differs: it steers sampling, not memory, and has no KV or state.
- Cannot Forget, Cannot Stop, arXiv 2612.29580 (2026-12; seen only in the file note and a listing). Rounding slow-decay heads to bf16 raises budget hits, and FP32 for 10 % of heads removes 88 % of the excess. Shares the cause; differs: it is a fix for precision, not a controller.
- How Compression Breaks Long CoT, arXiv 2612.11997 (file note only). Forcing an answer recovers a median 20 % of lost accuracy, and a loop detector matches forcing with 29–64 % fewer tokens. This is the trigger-then-act pattern, applied to weight compression.

Ids from the files:
2611.40077 part (decay lever, fixed) | 2612.29580 part (cause, no controller) | github inside-deltanet-hybrids part (imposed half-life, short passages) | 2611.12127 part (bf16 lengthens) | 2607.05316 part (remaining-length probe) | 2603.10335 part (length forecast) | 2612.11997 part (triggered forcing) | 2610.19934 part (stop failure) | 2605.05561 part (controller, weights) | 2607.11317 part (monitor) | 2609.03633 part (injected exit) | 2510.01290 part (length × cache) | 2611.38968 different (fixed widths) | 2610.39931 different (state codec) | 2505.18610 different (KV widths) | 2606.26472 different (eviction) | 2608.15797 different (rescue) | 2608.30386 different (static horizon) | 2609.04098 different | 2607.16892 different (reservation).

Is the need real: yes. Two published fixes exist for traces that run past the cap: fixed κ=2 and budget forcing or guidance. Nobody ties either one to a memory ledger shared by KV and state.

Strongest baseline: fixed κ=2 (already planned for step 193). Add Budget Guidance or a forced answer at the cap as the non-decay rival.

Settings:
- Added forgetting: the paper picks κ=2 on MATH-Dev, fixed, FP32 state, 34K budget. Larger κ hurts at small budgets (above). Our .50/.60 caps may sit in that loss region.
- Cap and metric: the paper scores by token budget and counts unfinished traces as wrong, which matches our "natural end" rule. A memory cap is not tested anywhere.
- Weights, items, sampling, exact window, KV code, state codec, PM-KVQ, GGA+PW, 2611.38968: no published work sets these otherwise for this question. All inherited.

Not opened: the 2611.40077 PDF (the HTML version was read); the 2612.29580 and 2612.11997 full texts.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077v1) · [2506.13752](https://arxiv.org/html/2506.13752v1) · [2612.29580](https://arxiv.org/html/2612.29580) · [2612.11997 (file note)](https://arxiv.org/abs/2612.11997)

