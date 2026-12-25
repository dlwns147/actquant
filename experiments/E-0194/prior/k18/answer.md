# Codex: GO
```text
VERDICT: GO — Whether selectively accelerating forgetting during thinking improves completed-answer accuracy over the best existing allocator at equal runtime bytes remains unmeasured, size unknown. Both constituent ideas are published.

Closest works

1. STEPQuant (September 2026)
https://arxiv.org/pdf/2609.38169
§3, Eqs. 7–8, Appendix p.18: “The lifetime weight Lu is applied to the candidate-format distortion after that distortion is averaged over state samples.”
Exactly the proposed allocation objective, including whole Qwen heads and a global bit constraint. No deliberate forgetting.

2. DAMP (August 2026)
https://arxiv.org/pdf/2608.27513
§5.1, Eq.15: “The score favors key channels with large local quantization errors and weak subsequent decay.”
Same accumulated-error principle using observed future decay products. Fixed high-precision channel count per head. Table 8 reports 83.82 versus 82.19 AIME26 for state-energy selection.

3. Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/pdf/2612.29580
Discussion: “When we let the slowest heads forget faster, the models stopped sooner.”
Table 16, Qwen3.5-9B FP32, slowest decile shortened: budget hits −10.7 points, accuracy +7.5 points, tokens ×0.87. This already separates forgetting from rounding and targets heads. Selection uses decay characteristics, without estimating individual completion benefits or switching off at thinking’s end.

4. Forget Faster, Think Shorter (November 2026)
https://arxiv.org/pdf/2611.40077
Figure 1: “Only recurrent A_log is shifted by a shared ln κ”.
§4.3 reports 11.7–18.6% shorter thinking on MATH-500. Global checkpoint edit, including answer generation.

5. Global Gradient-aware Allocation (October 2026)
https://arxiv.org/pdf/2610.39931
Table 1: “GGA@4+PW-S8 74.00 57.58 62.12 81.10 97.30 56.50 60.25 69.83”.
STEP+PW scores 63.67. Appendix Table 3 gives 5.784 versus 5.790 actual bits/value. Future-loss sensitivity already beats the proposed allocation principle by 6.16 points on 4B.

Need and decisive comparison

Hybrid-model operators face genuine memory and completion losses. Existing remedies include stochastic rounding, selective FP32, and GGA+PW. The actionable question is whether measured head-specific forgetting improves their accuracy–completion tradeoff. Low precision can suppress forgetting, so its presumed direction requires measurement.

Compare GGA+PW and STEP+PW crossed with unchanged decay, global doubling, slowest-decile acceleration, and calibrated thinking-only extra decay. Match packed bytes including queues and scales. Measure accuracy, budget hits, and answer quality after </think>. Test whether the proposed allocator actually earns its place.

File screening — five PDFs above opened. Remaining classifications are listing-only. No selected PDF failed to open.

arXiv:2609.38169 | same | Lifetime-weighted head allocation.
arXiv:2608.27513 | part | Persistent error, within-head selection.
arXiv:2612.29580 | part | Selective explicit forgetting and stopping.
arXiv:2611.40077 | part | Global explicit forgetting.
arXiv:2610.39931 | part | Future-loss-weighted head allocation.
arXiv:2609.30950 | part | Gramian-weighted precision allocation.
arXiv:2612.12939 | part | Memory-length-corrected pruning.
arXiv:2608.30386 | part | Decay-aware checkpoint compression.
arXiv:2611.12127 | part | Rounding-induced thinking inflation.
sglang#51531 | part | Serving-level completion loss.
github:Jeevash23/inside-deltanet-hybrids | part | Imposed memory half-life.
arXiv:2611.01864 | part | Temporally correlated rounding errors.
arXiv:2610.15139 | part | Persistent scale feedback.
NeurIPS2026:173810 | part | Layer allocation and feedback.
NeurIPS2026-LCFM-173810 | part | Same feedback study.
arXiv:2611.38968 | part | State precision and error feedback.
arXiv:2610.15709 | part | Preserves disappearing updates.
arXiv:2610.29545 | part | Controls writeback frequency.
arXiv:2609.39185 | part | Controls accumulated rounding noise.
arXiv:2609.04490 | part | Recurrent writeback and error feedback.
arXiv:2611.07552 | part | Budgeted head ranks.
arXiv:2612.28739 | part | Head rank selection.
arXiv:2610.36617 | part | Spectral recurrent rank allocation.
arXiv:2611.37751 | part | Termination-aware expert precision.
arXiv:2612.11997 | part | Compression-induced nontermination.
arXiv:2612.12635 | different | Forced thinking termination.
arXiv:2606.00206 | different | Reasoning-length recovery.
arXiv:2606.02011v2 | different | Loop rescue.
arXiv:2606.25519 | different | Weight-induced token inflation.
arXiv:2610.19934 | different | Pruning-induced stopping failure.
arXiv:2612.12491 | different | Probe-based early exit.
arXiv:2609.03633 | different | Forced boundary behavior.
arXiv:2604.10044 | different | Removes repetitive suffixes.
arXiv:2605.22791v2 | different | Learned erase/write gates.
arXiv:2609.04098 | different | Intrinsic impulse contraction.
arXiv:2610.39418 | different | Recurrence-preserving rotation.
arXiv:2609.33477 | different | Decay-based prefix replay.
arXiv:2608.18578 | different | Weight quantization and interference.
arXiv:2510.08525 | part | Rollout-selected KV heads.
arXiv:2605.08317 | part | KV rate-distortion allocation.
arXiv:2605.06675 | part | KV rate-distortion precision.
arXiv:2505.18610v2 | part | Progressive reasoning KV precision.
arXiv:2505.18610 | part | Same progressive KV approach.
OpenReview:Ha1JYBbjAn | part | Equal-byte head precision.
arXiv:2611.35589 | different | Fisher-weighted weight allocation.
arXiv:2605.18475 | different | Global weight-bit optimization.
```

# Claude: STOP
```
VERDICT: STOP
Both halves are already published. Bits by "one-write error × memory length" are DAMP Eq. 15 and the Gramian-weighted widths of arXiv:2609.30950. Extra decay on heads whose forgetting was measured is arXiv:2612.29580 App. E. The only new parts are switching the decay off at </think> and running the pair at 2–4 bit. Nobody has shown either has a cost worth fixing: Forget Faster applies its edit through the whole generation and detects no accuracy loss.

Closest works (all opened in full text)
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). App. E: "Memory-stretching arms scale the log decay of the slowest 10% by 1−l … Shortening uses the inverse factor." Table 16: Qwen3.5-9B budget hits −10.7 [−13.3,−8.2], accuracy +7.5, tokens 0.87×. Table 1: keeping the slowest 10% of heads in fp32 removes 88% of bf16's excess budget hits. Shared: picking heads by measured decay for both the precision and the extra forgetting. Differs: only fp32/bf16/fp16 tested. It does not say whether the decay is applied only while thinking.
- Forget Faster, Think Shorter, arxiv.org/abs/2611.40077 (2026-11). §3: "For every recurrent head in every recurrent layer we set A_h ← A_h + ln κ." κ=2 gives 11.7–18.6% shorter MATH-500 thinking "with no detected accuracy loss." Shared: a fixed extra decay. Differs: applied to all heads, not selected ones; fp32 state; no byte cap; stays on for the answer.
- DAMP, arxiv.org/abs/2608.27513 (2026-08). §5.1 Eq. 15: C_u = E[e_{t,u}·(1+Σ_j Π_r a²)], H=256, which is error power × memory length. Uses FP16/INT8 at 9.9 b. Differs: 8–16 bit only; decay left unchanged.
- Low-Bit Recurrent States, arxiv.org/abs/2609.30950 (2026-09). Eqs. 3–4: c_i = Γ̂_i·R̃_i² with Γ̂=1/expm1(2(ŝ+r)), and b_i = b̄+½log₂(c_i/GM(c)) under a layer budget, at 2–6 bit. Differs: excess NLL and RULER only; no generation or thinking length; no forgetting intervention.

Ids from the files
- 2612.29580: same (decay boost on measured heads plus per-head precision)
- 2611.40077: part (fixed extra decay; all heads, not gated by phase)
- 2608.27513: same (the allocation rule)
- 2609.30950: same (allocation at 2–6 bit)
- 2608.30386 DASC: part (decay-horizon compression; seen only in a listing)
- 2612.12939: part (memory-length-aware pruning; seen only in a listing)
- github inside-deltanet-hybrids: part (imposed half-life; not opened)
- 2611.12127, 2604.12374, 2606.15007, sglang#51531: different (they diagnose bf16 RTN and fix it with SR; no allocation)
- 2609.39185, 2610.29545, 2610.15709, 2611.01864, 2610.15139: different (rounding or scale codecs)
- 2611.38968: different (uniform widths with error feedback)
- 2609.04098, 2605.22791: different (no state-storage allocation)
- 2610.19934, 2611.37751, 2606.02011: different (stopping failures under weight compression)

Is the need real?
Yes. Serving engines store the state in bf16 by default, and sglang#51531 measured −7.9 pp on MATH-500 from that. Today people keep the state in fp32, keep the slowest heads in fp32, or use SR. At 2–4 bit they would use Gramian or DAMP widths. The decay edit is one cheap checkpoint change (κ=2) on top. The byte saving from shorter memory follows directly from the published rule: halving the memory length saves about ½ bit per head. That needs arithmetic, not a new method.

If work continues anyway, the first measurement (size unknown) is accuracy with the decay switched off after </think>, compared with leaving it on, at 2–4 bit.

Strongest baseline to compare against
Gramian widths (2609.30950), or DAMP, at the same byte cap, plus the decay shortening from 2612.29580 App. E or κ=2 from 2611.40077, with the state stored in an fp32-scale or SR format.

Notes: I did not open the full text of DASC, 2612.12939 or the GitHub repo. A web search found no work that switches extra decay on only during thinking.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580v1), [2611.40077](https://arxiv.org/html/2611.40077), [2608.27513](https://arxiv.org/html/2608.27513), [2609.30950](https://arxiv.org/html/2609.30950), [2604.07658](https://arxiv.org/pdf/2604.07658), [2605.07755](https://arxiv.org/pdf/2605.07755)

