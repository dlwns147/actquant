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
