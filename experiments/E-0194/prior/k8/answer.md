# Codex: GO
```text
VERDICT: GO
Whether ranking recurrent heads by their causal effect on reasoning termination saves more tokens at matched accuracy than accelerating the slowest 10% remains unmeasured. Size unknown.

The proposed steps
1. Perturb forgetting separately in each recurrent head and estimate the resulting increase in termination probability.
2. Rank heads by that signed effect.
3. Accelerate forgetting in the highest-ranked heads during generation.

Closest published work

Qin & Shao, Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/pdf/2612.29580
Appendix D, Table 11, change in log p(</think>) at the reference stopping position:
“fp32, slowest 10% shortened +0.07 [0.00, 0.18] +0.16 [0.07, 0.28]”
Appendix E, Table 16, Qwen3.5-9B:
“fp32, slowest 10% shortened 30.2 −10.7 [−13.3, −8.2] 65.8 +7.5 [5.1, 9.8] 0.87”
They already demonstrate selective forgetting, increased closing probability, 13% fewer tokens and 7.5 percentage points higher accuracy. They select by memory timescale and measure the group's effect afterward. Steps 1–2 remain open.

Mia & Amini, Forget Faster, Think Shorter (November 2026)
https://arxiv.org/pdf/2611.40077
§3, p.6: “one factor multiplies every rate in every head and layer”
§4.3 reports MATH-500 thinking reductions of 11.7%, 17.2% and 18.6%. Uniform intervention skips both selection steps.

Huang et al., Unlocking Native Fine-Grained Controllability (December 2026)
https://arxiv.org/pdf/2612.10965
§III-A, Fig. 3: “Suppressing boundary attention in the top-sensitive heads yields 3,258 average tokens and 93.8% accuracy”
They rank attention heads by attention to an inserted reasoning boundary and selectively mask them. Different observable, memory and intervention.

Choi et al., RTAQ (November 2026)
https://arxiv.org/pdf/2611.37751
§3, Eq. 6: “We call position t a closing position if the next token is </think>”
They identify closing-associated experts and protect their precision. Association replaces causal forgetting sensitivity.

Weng et al., Lost in Rounding (November 2026)
https://arxiv.org/pdf/2611.12127
§6, Table 3: “bf16 SR on all heads, same storage as bf16 RTN.”
They recover termination through rounding and investigate decay bands, without ranking causal closing effects.

Local candidate IDs
arXiv:2612.29580 | part | Step 3 and group-level Step 1, timescale ranking
arXiv:2611.40077 | part | Step 3 uniformly
arXiv:2611.12127 | part | Decay-band localization and rounding
arXiv:2611.37751 | part | Closing-associated component selection
github:Jeevash23/inside-deltanet-hybrids | part | Imposed decay, likelihood outcome
arXiv:2608.27513 | part | Decay-ranked precision allocation
arXiv:2608.30386 | part | Decay-ranked checkpoint compression
arXiv:2612.12939 | part | Memory-adjusted pruning sensitivity
arXiv:2610.39931 | part | Gradient-based state allocation
arXiv:2609.38169 | part | State perturbation propagation
arXiv:2609.30950 | part | Readout-error sensitivity
arXiv:2510.08525 | part | Learned head-specific KV retention
arXiv:2610.19934 | part | Restores stopping through steering
arXiv:2609.06473 | part | Length steering under compression
arXiv:2607.05316 | part | Predicts remaining length
arXiv:2603.10335 | part | Predicts reasoning length
arXiv:2612.11997 | different | Detects loops and forces answers
arXiv:2612.12635 | different | Preset termination threshold
arXiv:2612.12491 | different | Answer-branch early exit
arXiv:2609.03633 | different | Attention after forced termination
arXiv:2606.00206 | different | Hesitation-token intervention
arXiv:2606.25519 | different | Prompt-based shortening
arXiv:2611.21946 | different | Estimates harm from continuing
arXiv:2609.20511 | different | EOS alignment during distillation
arXiv:2609.04434 | part | Recurrent-memory intervention
2026.findings-emnlp.2061 | part | Same memory-intervention study
sglang#51531 | different | Serving precision and cutoff measurements

All local candidates except the four linked local papers were assessed from listings only. All five targeted PDFs opened.

Need and decisive comparison

Hybrid-model operators already encounter excess generation and budget exhaustion. Selective acceleration already addresses both. Compare against Qin & Shao’s slowest tenth, uniform doubled decay, random matched heads and unmodified inference. Measure held-out accuracy, tokens, budget hits and actual peak memory including calibration overhead. Decay alone leaves recurrent-state storage unchanged. The first experiment must establish an incremental benefit from causal ranking before claiming a new runtime-memory allocation method.
```

# Claude: STOP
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

