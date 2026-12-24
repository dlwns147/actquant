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