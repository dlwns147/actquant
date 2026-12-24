```text
VERDICT: GO — Whether signed stopping sensitivity improves completion at fixed recurrent-state bytes without sacrificing required answer fields remains unmeasured, size unknown. Measure this first against GGA+PW.

The proposed decision
1. Replay full-precision self-generated texts and estimate each head/width’s gradient damage, signed forgetting effect on </think>, and required-field margin loss against premature closure.
2. Find the minimum-damage allocation, then maximize stopping benefit subject to byte, damage and baseline-relative margin constraints.
3. Enforce the retention restriction during recurrent writeback.

Closest full texts

[Huang et al., October 2026](https://arxiv.org/pdf/2610.39931), §4.2, Appendix B.3. “Calibration for standalone GGA allocation uses 32 frozen token sequences from the WikiText-2 training split”. Already solves global head-width allocation with squared gradient-weighted residuals. Forgetting enters gradient propagation, but its signed stopping effect and answer-completeness constraint are absent.

[Qin & Shao, December 2026](https://arxiv.org/pdf/2612.29580), Appendix D, Table 11. “fp32, slowest 10% shortened +0.07 [0.00, 0.18] +0.16 [0.07, 0.28]”. Directly measures signed changes in stopping log probability on identical prefixes. Intervenes on head groups, without candidate-width optimization. Stochastic rounding repairs stalls but permits individual updates to retain excess history.

[Choi et al., November 2026](https://arxiv.org/pdf/2611.37751), Table 5. “None 69.7 85.2 14.0 42.1K” versus “𝒫 (ours) 70.2 90.1 9.4 37.0K”. Already combines termination-aware precision protection with Fisher allocation at equal budget. Uses expert routing near closure and weight precision.

[Zhang et al., August 2026](https://arxiv.org/pdf/2608.27513), §5.1. “The score favors key channels with large local quantization errors and weak subsequent decay.” Allocates high precision within heads using unsigned accumulated error.

[Mia & Amini, November 2026](https://arxiv.org/pdf/2611.40077), §3, Table 3. “one factor multiplies every rate in every head and layer”. Doubling decay shortens MATH-500 thinking 11.7–18.6%. No precision allocation.

Need and decisive comparison

Hybrid inference operators face a real memory–generation tradeoff. Huang Tables 7–8 show Qwen3.5-4B GGA@4+PW-S8 at 5.784 effective bits, 29.07K versus FP32 24.94K tokens, yet FEWER missing answers (5.30% versus 7.54%). Empty answers cannot establish required-field loss.

Compare against GGA+PW-S8 at identical packed bytes, including scales and window. Add a GGA-plus-rounding control. Measure paired budget hits, missing required fields, correctness and generated length on held-out free generation. The actionable uncertainty is whether reallocating bits improves that frontier.

File candidates (arXiv unless prefixed, * listing/notes only)

2610.39931 | part | gradient allocation and recent-write protection
2612.29580 | part | signed stopping replay and stalled decay
2611.37751 | part | termination-aware Fisher allocation
2608.27513 | part | decay-weighted channel allocation
2611.40077 | part | causal forgetting intervention
2610.15709* | part | directional rounding preserves net updates, not separately decay
2611.12127* | part | stochastic rounding restores reasoning length
2609.38169* | part | propagated writeback sensitivity
2609.30950* | part | readout-weighted state error
2611.01864* | part | coherent rounding error analysis
2609.39185* | part | dither controls accumulated rounding error
2610.15139* | part | scale-state feedback
NeurIPS2026-LCFM-173810* | part | same feedback study
NeurIPS2026:173810* | part | same feedback study
2611.38968* | part | uniform-width error feedback
2609.04490* | part | lost writeback updates and feedback
2610.29545* | part | periodic writeback
2611.07552* | part | budgeted per-head rank allocation
2612.12939* | part | memory-adjusted Fisher pruning
2611.35589* | part | Fisher compression-rate allocation
2605.18475* | part | global mixed-precision budget
2506.08018* | part | gradient-based KV allocation
OpenReview:Ha1JYBbjAn* | part | per-head KV precision
OpenReview:34VlQmtqkM* | part | composable decision margins
NeurIPS2026-156960* | part | margin-crossing prediction
2608.06564* | part | quantized decision-margin changes
2610.29378* | part | self-generated trajectory calibration and recovery
2612.11997* | part | compression-induced nontermination
2610.19934* | part | stopping recovery after pruning
2609.03633* | part | closing thought need not produce an answer
2612.12635* | different | externally imposed thinking budget
2606.02011v2* | different | runtime loop rescue
2606.02011* | different | same loop-rescue study
2606.25519* | different | token inflation diagnosis
2609.04098* | different | weight and activation quantization
2611.36893* | different | checkpoint compression

All five selected full texts opened. No complete equivalent found.
```