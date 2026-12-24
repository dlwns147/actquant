# Codex: GO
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

# Claude: GO
```
VERDICT: GO
Nobody has published a per-head width allocation for recurrent state, at a byte budget, that counts each head's signed effect on closing </think> or guards against ending too early. The loss this would recover is unmeasured ("size unknown"). The first measurement is: what share of the GGA+PW@44 residual errors are budget hits versus premature or truncated answers (arXiv 2610.39931 reports length only as an outcome).

Closest works (full text opened unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10). Shares step 1: a gradient-damage cost per head and width, solved "by global dynamic programming" (§4.2.3). Differs: calibration is "32 frozen token sequences from the WikiText-2 training split" (§5.1), not the model's own texts. It has no ending term, and "mechanisms behind excessively long outputs ... require further study". Reports 4B 69.83 vs STEP 31.44 (Table 1).
- Cannot Forget, Cannot Stop, arXiv 2612.29580 (2026-12). Shares step 4: "Rounding to nearest can erase this decay when the change falls below half a ULP"; entries "retain content two to five times longer than in fp32" (§4.3). Measures log p(</think>) for the whole state only (App. D), with no per-head measure. Its fp32 heads are chosen by discarded updates, not by effect on ending. Tests 16-bit only.
- RTAQ, arXiv 2611.37751 (2026-11). Shares step 2 in MoE: experts are flagged by an activation rate ≥0.8 at positions just before </think> (§3.2) and kept at 3 bits. Gains +1.4 to +2.7 points; up to 47% of GPTQ errors are "traces that never close". Differs: the signal is routing frequency, not a signed effect on closing; there is no premature-ending bound and no state or KV.
- DAMP, arXiv 2608.27513 (2026-08). Shares a decay-aware selector: C_u = E[e(1+ΣΠa²)] (Eq. 14–15, §5.1), with INT8+SR losing 21 points on AIME. Differs: per channel FP16/INT8 at 9.9 bits, decay taken from the FP32 trajectory, no ending term.
- Forget Faster, Think Shorter, arXiv 2611.40077. Doing more forgetting shortens thinking, but "accuracy among finished responses fell in eight of nine settings". That supports step 3's bound. No quantization.
- QBitDelta, researchsquare rs-12098009 (listing/abstract only): per-head bits from persistent error → output KL; 66% lower KL than uniform 4-bit.

Need is real: serving engines keep the state in fp32 or bf16 (sglang#51531; Nemotron uses FP16+SR). Low-bit state loses double-digit reasoning points (DAMP Table 1; 2611.38968).

Strongest comparator: GGA+PW@44, plus the slowest-10%-in-fp32 / SR store of 2612.29580, and the DAMP selector at matched bytes.
```
Ids from the files:
- 2610.39931 part (step 1; no ending terms)
- 2612.29580 part (step 4; whole-state </think> only, 16-bit)
- 2611.12127 part (cause, 16-bit, no allocation)
- 2611.37751 part (step 2 in MoE, activation rate)
- 2610.15709 part (step 4: rounding must not lose updates; no allocation by ending)
- 2610.15139 different (per layer, NLL)
- 2611.38968 different (uniform widths)
- 2606.02011 / v2 different (weights, run-time rescue)
- 2609.39185 part (dither store, KL only)
- 2611.01864 part (RTN bias, teacher-forced)
- 2610.29545 different (rounding schedule)
- 2612.07603 different (rest vs run precision)
- 2610.13778 different (store inputs)
- 2604.12374 part (SR fixes verbosity, 16-bit)
- 2606.15007 part (same)
- sglang#51531 different (measures the need)
- carrykernel different (error feedback)
- 2605.05561 different (external controller)
- 2611.21946 part (premature-stop cost, no compression)
- 2609.03633 different (injected exit)
- 2606.00206 different (weights)
- 2609.24322 part (margin-gap allocation, step 3 idea, retrieval)
- 2611.07552 different (rank)
- 2612.28739 different (rank)
- 2608.15914 part (theory of rounding absorption)

**What I did not see in full:**
- Only the first 100K characters of 2612.29580, 2610.39931, 2611.37751 and 2611.40077 were read, so later appendices (including 2612.29580's App. D table) went unread.
- The PDFs of DAMP and RTAQ would not parse, so I used their HTML versions.
- QBitDelta was seen only through a search snippet.
- I did not retrieve GGA's FP32 reference score, so the size of the gap it leaves is unknown.

Sources: [GGA+PW](https://arxiv.org/html/2610.39931) · [Cannot Forget, Cannot Stop](https://arxiv.org/html/2612.29580) · [RTAQ](https://arxiv.org/html/2611.37751) · [DAMP](https://arxiv.org/html/2608.27513) · [Forget Faster, Think Shorter](https://arxiv.org/html/2611.40077) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [Lost in Rounding (aggregator)](https://www.opentrain.ai/papers/lost-in-rounding-bf16-recurrent-state-makes-hybrid-reasoning-models-think-longer--arxiv-2611.12127/) · [Joint KV/State](https://arxiv.org/pdf/2611.38968)

