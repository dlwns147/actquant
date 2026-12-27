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