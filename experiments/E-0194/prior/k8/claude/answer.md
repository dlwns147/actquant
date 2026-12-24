```
VERDICT: STOP

Closest works
1. arXiv:2612.29580, "Cannot Forget, Cannot Stop" (Dec 2026), full HTML opened, App. E and Tables 11/14/16.
   "scale the log decay of the slowest 10% by 1−l, where l is each head's bf16 update-loss share."
   - Qwen3.5-9B, shortening the memory of the slowest 10% of heads (77/768): budget hits −10.7 [−13.3, −8.2], accuracy +7.5 [5.1, 9.8], token ratio 0.87 (Table 16).
   - Lengthening the memory of the same heads: +16.4 hits. Next 10% of heads: +7.1. Random 10%: +3.9 to +4.7 (Table 14).
   - Table 11: change in log p(</think>) per arm, e.g. 4B −0.61 stretched vs +0.07 shortened.
   - Shares: the per-head link from forgetting to stopping, measured on log p(</think>), and the intervention (more decay on chosen heads).
   - Differs at step 1: heads are ranked by decay / update-loss share (rank correlation with update loss ≥0.96), not by an estimated d p(stop)/d forgetting per head. I found no per-head ranking by stop effect.
2. arXiv:2611.40077, "Forget Faster, Think Shorter" (Nov 2026), HTML opened (first ~100K of 154K chars).
   - §3: "For every recurrent head in every recurrent layer we set A_h ← A_h + ln κ."
   - κ=2: MATH-500 thinking 11.7–18.6% shorter, "no detected loss of accuracy". 2B MATH-Dev 66.5→76.0, mainly from traces finishing within the budget.
   - Limitations: "We count only generated tokens and do not measure wall-clock time or memory." Restricting the edit to some layers is listed as untested.
   - Shares: the intervention and the outcome. Differs at step 2: all heads instead of selected ones.

What is left
A stop-gradient ranking would mainly re-select heads that decay already identifies. The steep gradient from slowest 10% to next 10% to random (Table 14) shows the slow-decay heads carry the effect. Neither paper measured how much a gradient-ranked subset would add over slowest-10% or global κ=2 (size unknown). Bounded by the results above, it would not change what a practitioner does: apply κ=2, or shorten the slowest heads.

For the stated goal (allocating runtime memory), decay frees no state bytes, since the per-head state size is fixed. It only shortens generation, which shrinks the KV cache in proportion to tokens. Neither paper measured memory. The method is a length control, not a memory allocator.

Ids from the files
- 2612.29580: same (steps 1–2, ranking criterion aside)
- 2611.40077: same (step 2, global instead of selected heads)
- github:Jeevash23/inside-deltanet-hybrids: part (imposed half-life, measured by NLL, no stopping); listing only, not seen
- 2611.37751 RTAQ: part (components active before </think> get protected bits; MoE weights, not state decay); listing only
- 2608.27513 DAMP: part (decay drives state precision allocation); listing only
- 2608.30386 DASC: part (decay horizon used for state compression); listing only
- 2611.12127 Lost in Rounding: part (bf16 state lengthens thinking; no head selection); listing only
- 2610.15139 / NeurIPS2026:173810: different (scale feedback, per layer)
- 2610.19934, 2612.11997, 2606.02011: different (weight compression; steering or forced stop)
- 2607.05316, 2603.10335: different (length probes, no intervention)
- 2609.04098: different (weight/activation quantization)

Is the need real?
Yes, for shorter reasoning in Qwen3.5 GDN hybrids. Both papers meet it today with a checkpoint edit: global κ=2, or shortening the slowest 10% of heads. Neither measured memory.

Baseline any plan must beat
2612.29580's "fp32, slowest 10% shortened" (−10.7 budget hits, +7.5 accuracy, 0.87× tokens), and 2611.40077's global κ=2. Compare at equal token reduction and equal measured peak memory.
```

I had no search access beyond these pages. A general web search for per-head decay tied to end-of-thinking probability found only Gated DeltaNet background ([2412.06464](https://arxiv.org/abs/2412.06464), [2605.22791](https://arxiv.org/html/2605.22791), [2604.19021](https://arxiv.org/html/2604.19021v1)).

Sources:
- [arXiv:2612.29580](https://arxiv.org/html/2612.29580)
- [arXiv:2611.40077](https://arxiv.org/html/2611.40077)
