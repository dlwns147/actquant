# Codex: GO
```text
VERDICT: GO
Whether a head’s measurements predict when forgetting improves solving, merely improves finishing, or destroys needed memory under HX1017 remains open. Size unknown. Measure that distinction first.

The steps
1. Observe each recurrent head’s decay, writes and quantization errors without task accuracy.
2. Predict which heads benefit from forgetting and which need protection.
3. Exchange precision between heads at fixed runtime memory and intervene on decay separately.
4. Measure first correct answer, natural completion and final correctness on paired questions.

Closest published work

December 2026 — [Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), Table 1, “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting those heads removes 88% of excess budget hits. Appendix D finds correct answers already present in 14.9 of 37.9 excess percentage points without preemption. This establishes both mechanisms at bf16, but leaves the signed low-bit decision open.

November 2026 — [Forget Faster](https://arxiv.org/pdf/2611.40077), Appendix B, “Accuracy among finished responses did not rise along with completion”. Doubling decay globally on 2B MATH-Dev gains 19 correct answers and 24 completions. No individual head decision.

October 2026 — [GGA+PW](https://arxiv.org/pdf/2610.39931), Table 8, “GGA@4+PW-S8 94.93 4.61 0.46 5.30 29.07”. On 4B, cap hits fall from STEP+PW’s 8.36% to 4.61%, accuracy rises 63.67→69.83%. Squared sensitivity cannot distinguish beneficial errors.

August 2026 — [DAMP](https://arxiv.org/pdf/2608.27513), Appendix D, Table 8, “DAMP (C) 83.82 82.05 85.67”. Decay-weighted errors select protected channels without accuracy at 9.9 bits. No solving-versus-finishing test.

November 2026 — [Joint KV/state](https://arxiv.org/pdf/2611.38968), §7.2, “The decay half-life does not order the layers.” Layer sensitivity correlations −0.08 and +0.13 caution against decay alone.

Relevant file IDs
arXiv:2612.29580 | part | Steps 1–4, bf16 slow-head intervention.
arXiv:2611.40077 | part | Steps 3–4, global forgetting.
arXiv:2611.38968 | part | Steps 1–3, uniform state grid.
arXiv:2610.39931 | part | Steps 1–4, unsigned gradient allocation.
arXiv:2608.27513 | part | Steps 1–2, error retention.
arXiv:2612.12939 | part | Steps 1–2, memory-corrected Fisher pruning.
Remaining IDs below were assessed from listings or supplied notes only.
arXiv:2611.12127 | part | Step 4, rounding-induced length.
arXiv:2609.30950 | part | Step 1, propagated error.
arXiv:2609.38169 | part | Steps 1–2, readout sensitivity.
arXiv:2610.15139 | part | Step 1, scale feedback.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback mechanism.
arXiv:2611.01864 | part | Step 1, accumulated rounding bias.
arXiv:2610.15709 | part | Step 3, preserving writes.
arXiv:2609.39185 | part | Step 3, rounding intervention.
arXiv:2610.29545 | part | Step 3, periodic encoding.
arXiv:2510.08525 | part | Step 2, reasoning-head selection requires rewards.
arXiv:2611.37751 | part | Step 2, termination-sensitive expert protection.
arXiv:2612.11997 | part | Step 4, forced-answer recovery.
arXiv:2606.00206 | part | Step 4, correct answers inside failed traces.
arXiv:2610.19934 | part | Step 4, pruning and stopping.
arXiv:2612.12635 | part | Step 4, forced termination.
arXiv:2606.02011v2 | part | Step 4, loop recovery.
arXiv:2606.25519 | part | Step 4, length inflation.
arXiv:2609.03633 | part | Step 4, failed forced exits.
arXiv:2611.21946 | part | Step 4, harmful overthinking.
arXiv:2609.04434 | part | Step 3, recurrent memory ablation.
2026.findings-emnlp.2061 | part | Same recurrent ablation.
arXiv:2612.20573 | part | Step 3, recurrent recall attribution.
arXiv:2612.23920 | part | Step 3, recurrent information transfer.
arXiv:2602.02195 | part | Step 2, head rank and ablation.
arXiv:2612.28739 | part | Step 2, per-head rank selection.
arXiv:2608.30386 | different | Compressed checkpoints, not active reasoning.
arXiv:2609.33477 | different | Prefix reconstruction.
arXiv:2505.18610 | different | KV allocation only, methods checked.

The need is real. Hybrid serving operators already protect slow heads or change rounding. Compare against GGA+PW, DAMP-style ranking, slowest-10% protection and shortening, global κ=2, and shuffled equal-byte assignments. Require held-out prediction before observing accuracy.

Settings that matter
Sampling inherited — Forget Faster Appendix A uses 1/.95/20 plus presence penalty 1.5. Separate effect unknown.
Correction inherited — clip .5 and λ .05 remain unverified.
State — GGA Table 3 charges 5.784 bits for 4B @4+PW including pivots and queue.
Forgetting — global κ=2 gains 9.5 points on 2B MATH-Dev.
Joint baseline — error feedback raises S6 accuracy .105→.560.
PM-KVQ — [May 2025, §2](https://arxiv.org/pdf/2505.18610) retains the first token at INT16. Port omissions have unknown effect.
Other settings — W4, selected items, cap, KV codec and natural-end scoring need matched validation. Measure actual peak and include previously unfinished items.

All five closest PDFs opened. HX1017’s actual head assignments and measured advantage were absent from the permitted files.
```

# Claude: GO
```
VERDICT: GO — the "solving or only finishing" part is already published: it is finishing. What is still open is which heads may forget and which must remember, at 2–8-bit state, told from the head alone. Nobody has measured that (size unknown). The only measured head-subset effect is the slowest 10% of heads shortened at fp32: +7.5 pp on Qwen3.5-9B (2612.29580 App. E, Table 16).

Closest works (full text opened):
- 2612.29580 Cannot Forget, Cannot Stop (2026-12), https://arxiv.org/html/2612.29580. App. E Table 16: "fp32, slowest 10% shortened" 65.8% vs 58.3%, budget hits −10.7 pp. §4.3: decay "predicts each head's measured update loss with a rank correlation of at least 0.96". App. C: "The accuracy loss … stems from answers that never finish". Shares: slow heads are where forgetting matters, and the gain comes from finishing. Differs at the head-map step: only the slowest 10% are shortened. No fast or random heads are shortened. No low-bit state.
- 2611.40077 Forget Faster (2026-11), https://arxiv.org/html/2611.40077. §4.3: "most of the 2B model's net gain … comes from responses that now finish". Limitations: "accuracy among finished responses fell in eight of the nine development settings". At an 81,920-token budget there is no accuracy change (App. D). It edits every head; "edits restricted to some layers" are untested.
- 2611.38968 Joint KV/State (2026-11), https://arxiv.org/html/2611.38968. §7.2: "The decay half-life does not order the layers" (Spearman −0.08, p=.78). This warns that a head rule based on decay alone may fail at low bit.

Ids:
2612.29580 part (head step) | 2611.40077 part (finishing settled; no head step) | 2611.38968 part (decay does not predict layer sensitivity) | 2611.12127 part (finishing, not heads) | 2611.37751 RTAQ part (termination-critical parts, MoE weights) | 2510.08525 RLKV part (head value needs reward labels) | 2610.39931, 2608.27513, 2609.38169, 2609.30950, 2610.29545 different (they reduce damage; none allows forgetting) | 2610.15139, 2612.11997, 2612.12635, 2606.02011 different | 2612.07603, 2608.30386, 2612.41054 different | Jeevash23 part (imposed half-life, short text; listing only) | 2504.16053 LongMamba part (global vs local channels) | 2612.33476 FisherQuant part (static </think> probes fail, §6.2; via note) | 2612.13272 part (a few heads dominate retention; seen only in a listing).

Is the need real: yes. Anyone at a fixed cap with 2–8-bit state must choose where to spend state bits. Today they keep the slowest heads high (2612.29580), shorten them, or apply κ=2 globally.

Strongest baseline: κ=2 on all heads (2611.40077) plus the slowest 10% shortened by update-loss share (2612.29580). A head map must beat both, and also a random-subset shortening arm.

Settings that published work sets differently or shows to matter:
- Cap / metric ("right by natural end"): the forgetting gain is a budget effect. It vanishes at 81,920 tokens (2611.40077 App. D). At 64K, half of the bf16 loss returns (2612.29580 §4.3). At your class lengths, the forgetting gain will mostly measure finishing.
- Item choice (the original ends near the class length): 14.9 of 37.9 excess budget-hit points already contain the correct answer (2612.29580 App. C). Your reach190 split is needed.
- Added forgetting: κ=2 on every head (2611.40077) vs per-head shortening by the 1−l share (2612.29580). Both are published, and they differ in kind.
- State codec error feedback: 6-bit state .105→.560 with it (2611.38968). It was left out in S (inherited).
- Exact window: PM-KVQ keeps the first token exact too (inherited).
- Weights, KV code, sampling, PM-KVQ/GGA ports: no published work sets these differently.

Not opened: the 2612.29580 App. G rows for 9B (Table 21 has none). The last part of App. F in 2611.40077 was cut off.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580), [2611.40077](https://arxiv.org/html/2611.40077), [2611.38968](https://arxiv.org/html/2611.38968), [2612.13272 (search listing)](https://arxiv.org/pdf/2612.13272), [2611.32039 (search listing)](https://arxiv.org/pdf/2611.32039)

