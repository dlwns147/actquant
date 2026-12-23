## Evidence

The quantity closed to this design is **the bit width assigned to each recurrent head**. Gradient, replay, divergence and gain-based approaches differ in how they value it. They share the assumption that the relative influence of historical state and recent writes should follow automatically from the stored representation (`facts.md:12,21,30–33`; `tried.md:17,25–31`).

At 7 MB, W4, KV3 and identical rounding, HX1017 beats W5S by 16.4 points in completion and 10.7 points in correct completion on non-benchmark maths. W5S has lower forced KL, virtually identical late rechecking frequency and no literal loops. Even an exact reader judges its generated text substantially less likely to close (`facts.md:7–12,18,27–29`).

The original closing-versus-continuation question is largely answered for DB7. Continuation carries 12.2 [8.8,15.9] of 13.5 completion points. Cue substitution explains only part of that. Reversing stored error reverses HX1017’s cue shift, but reversal of completion itself remains unproved (`facts.md:14–17`).

The strongest causal clue is that reproducing **forgetting** in exact state recovers 11.0 [7.5,14.8] of HX1017’s 15.3-point advantage over W5S in the gain experiment. Conversely, restoring most lost updates in 43 early heads predicts an eight-point improvement but delivers 0.75 [−3.0,4.5] (`facts.md:31–32`). This contradicts a general prescription to preserve more updates.

### Published evidence

- [Huang et al., GGA+PW, abstract](https://arxiv.org/abs/2610.39931) separately retain recent FP8 writes and propagate them through the transition. PW-S8 reduces mean generation length by 32.32% and 36.77% over GGA@4 on Qwen3.5-4B and 9B. Their storage comparison establishes the importance of recent information.
- [Qin and Shao, abstract](https://arxiv.org/abs/2612.29580) reproduce bf16 reasoning failures by suppressing stalled updates in fp32. Slow GDN heads lose decay. Restoring those updates recovers fp32 performance in their main experiments.
- [Li et al., abstract](https://arxiv.org/abs/2610.15709) preserve small updates through a low-rank buffer and correct direction reversals across four recurrent architectures.
- [Lotfi et al., abstract](https://arxiv.org/abs/2606.00206) find excess rechecking after weight quantization across five models. W5S provides a case where that observable fails locally.

These results leave open whether the benefit of forgetting here comes from changing the **relative strength of information at retrieval**, even when its storage remains unchanged.

## Question and gap

**Does HX1017 win because its reader gives recent writes greater influence relative to historical content, or because its recurrence preserves different information?**

The first answer would make the historical-to-recent read balance a target for a benchmark-free width model and potentially a separately controllable part of the codec. The second would direct the model toward which historical associations survive successive updates. A null result would retire this distinction as an explanation of HX1017’s advantage.

The practical deficit is 4.1 accuracy points between HG7, the strongest listed accuracy-independent plan, and HX1017 on 634 items. HX1017 itself trails exact state by 2.8 points there, while beating it on MATH. Neither difference establishes attainable improvement over HX1017 (`facts.md:6–12`). The measured ceiling for reproducing its advantage over W5S is 10.62 [6.25,15.0] correct-completion points on the diagnostic maths set. The paired interval has approximately 4.4 points of uncertainty (`results/acc_01.json:19–35`). Gain beyond the incumbent is unknown.

## Hypothesis and decisive measurement

**Hypothesis.** Requantization can beneficially weaken retrieval of older associations relative to recent writes. This changes subsequent reasoning even without a common lexical signature. W5E fails because rescuing early writes need not restore that balance where the reader uses it.

**Strongest rival.** The direction of the retrieved historical vector carries the relevant associations. Scalar forgetting succeeds indirectly by changing subsequent writes and therefore which associations remain retrievable.

The distinction matters because two-bit heads retain only about 28% of old content after 64 tokens, while most error energy remains unsystematic (`facts.md:30`). The existing gain experiment changes both retrieval and future state.

### Intervention

Use W5S and DB7 separately as recipients and HX1017 as a diagnostic donor. Freeze widths, rounding, prefill, sampling and KV3. Run a shadow HX1017 recurrent state driven by the recipient’s actual per-layer keys, values and gates throughout generation. Only the recipient produces tokens.

For each head before output normalization, expose the historical read \(o=Mq\) and the propagated PW read \(p\). Denote the shadow historical read by \(d\). Run two interventions.

1. **Magnitude transplant** — return \(p+o\|d\|_2/\|o\|_2\).
2. **Direction transplant** — return \(p+d\|o\|_2/\|d\|_2\).

Leave zero-denominator cases unchanged and count them. Neither intervention directly modifies the recipient’s stored matrix, PW queue or merge. Subsequent model activations respond naturally. Verify that identity donor/recipient reproduces baseline tokens. Include a full historical-read transplant \(p+d\) as the positive control.

First replay the existing 32 shared maths texts. Record per-head historical/recent norm ratios, their cosine, post-normalization read changes, logits, entropy and cue shifts. Check whether magnitude transplantation actually changes normalized reads. If it does not, stop. Forced replay costs approximately five minutes per 128 × 4,096 rows before shadow overhead (`facts.md:12,22`).

Then use the existing 200 off-benchmark prompts, paired seeds and 16,384 cap. Report completion, correct completion, wrong finishes, lengths, first answer occurrence and generated-text diagnostics. Bootstrap paired prompt clusters. Smoke-test throughput and stage within 64 GPU-hours (`CHARTER.md:117–124,136–137`; `user_words.md:155,160–162`).

Predict magnitude transplantation beats direction transplantation in correct completion for both recipients. Retire the common mechanism if direction wins with a positive paired lower bound in either recipient, or a successful full transplant accompanies a precisely null magnitude effect. If the full transplant fails, the comparison cannot establish retrieval sufficiency.

**Stop at this measurement.** The observed gain-only recovery does not identify the fraction recoverable by read correction or its direction-only control. Both are unknown. Shadow storage is diagnostic overhead, outside the deployment budget. A deployable correction and its width-cost derivation require this distinction first (`CHARTER.md:14–23`; `gap.md:28–35`).