## 1. Evidence

The common decision is **how accurately to encode the historical state on each write** through head widths, rounding, or the interval between encodings. I would leave all three fixed and investigate what error the recurrence subsequently reads (`tried.md:10,32–35,48–50`, `user_words.md:153–154`).

- Huang et al. keep recent writes separately in FP8 and propagate them through the GDN transition. Adding PW-S8 to GGA@4 reduces mean generation length by 32.32% and 36.77% on Qwen3.5-4B and 9B across seven tasks. This establishes that maintaining recent information matters, leaving the mechanism of stopping unresolved. [Paper, abstract and §3](https://arxiv.org/pdf/2610.39931)
- Jiang removes scale-driven norm explosion with full-precision reference scales but recovers only 1.8 of 5.4 lost nats. Numerical stability alone is insufficient. [Paper, abstract](https://arxiv.org/pdf/2610.15139)
- Nazari et al. derive the disappearance of cross-write error terms in expectation under stochastic rounding for scalar decay without the delta correction. Their endpoint is state error and prediction quality. Our deployed quad already beats ordinary stochastic rounding by 10.4 points on MATH and 6.8 on Zebra (`tried.md:32`). [Proposition 3 and Table 6](https://arxiv.org/pdf/2611.01864)
- Lotfi et al. find that aggressive PTQ increases reconsideration at uncertain tokens. Their marker penalty shortens reasoning by 12–23%. This supplies a serious rival explanation, although changing sampling is outside our investigation. [Abstract and Table 1](https://arxiv.org/pdf/2606.00206)

Our Q9 reduces forced divergence from 0.0213 to 0.0089 at equal bytes, yet loses 1.7 accuracy points [−4.1, +0.6] against HX. Every observed Q9-only accuracy loss involves a cap (`question.md:15,38`).

The strongest evidence is the frozen solved-grid intervention. Continuing HX writes costs 1,422 tokens [1,091, 1,743] relative to exact updates from the identical corrupted state. Retaining the earlier corruption actually saves 485 tokens [205, 760]. KV history contributes approximately zero (`question.md:62`).

## 2. Question and gap

Replace the deferred-commit question with **does repeated disruption of the readout erase evidence that verification is complete, even when the accumulated state remains sufficient to recover the solution?**

The concrete failure is a trace that checks every clue successfully, then begins again from an empty grid. Across 546 Zebra texts, HX repeats 46 additional correct cells without appreciably increasing false statements. The effect survives requiring complete grid coverage (`E-0187/step6a_text.md:3–15`).

The answer changes the engineering objective.

| Cause | Quantity a subsequent codec should preserve |
|---|---|
| Large individual errors | Magnitude of each new readable residual |
| Changing readout | Temporal consistency of errors across successive reads |
| Accumulation | Propagated residual remaining after many transitions |
| Decision-local noise | Read fidelity specifically at reconsideration decisions |

**Potential gain.** Repairing only HX caps following a detected correct grid can recover at most 25/546 = **4.58 Zebra accuracy points** on these records, assuming every repaired case becomes correct. This is an exploratory ceiling. The broader exact-state advantage is 8.7 pooled points [6.3, 11.2]. The cheapest causal scorer resolves a 1,422-token effect with approximately ±326-token paired uncertainty and a 10.8-point closure effect with [6.7, 15.4] points of improvement (`step6a_text.md:9–10`, `question.md:50`, `results/step6b.json:33–42`). The attainable equal-byte gain and MATH transfer remain unknown.

## 3. Hypothesis and decisive measurement

**Hypothesis.** Verification requires a succession of mutually consistent reads. A standing distortion can remain compatible with that succession. Fresh write errors repeatedly change the direction of the distortion, causing another verification pass even when individual facts remain accessible.

The strongest rival is accumulated damage to progress information. ST allows its initial error to decay. Consequently, 6b does not distinguish recovery through decay from recovery through consistency. Neither does Q9, whose individual commits introduce approximately 5.9 times the error (`facts.md:21–30`).

### Intervention

Reuse the frozen 6b prefixes, seeds, sampler and 8,192-token horizon. Begin every diagnostic arm at the deployed HX boundary. Maintain two shadow states per head receiving identical current keys, values and gates from that arm.

\[
F_t=T_t(F_{t-1}),\qquad H_t=Q_{\rm HX}(T_t(H_{t-1})),
\qquad F_0=H_0.
\]

Use the complete deployed HX representation, including its queue. Define \(E_t=H_t-F_t\), the write innovation \(e_t=H_t-T_t(H_{t-1})\), and the readable error \(d_t=E_tq_t\), using the implementation’s actual read timing. Inject the following errors into the exact read before normalization. Keep both shadow updates unchanged.

| Intervention | Prediction and falsifier |
|---|---|
| Half amplitude, \(d_t/2\) | A monotone size account predicts shorter reasoning. Failure to shorten challenges that account. |
| Latest innovation only, \(e_tq_t\) | If this reproduces HX delay, long accumulation is unnecessary. |
| Latest innovation rescaled to \(\lVert d_t\rVert\) | If this remains substantially shorter than HX, accumulated direction or history matters beyond current magnitude. |
| Fixed direction, \(\lVert d_t\rVert u_h\), versus fresh direction, \(\lVert d_t\rVert u_{h,t}\) | Draw uniform unit vectors independently per head, once per sequence or once per token. Both arms match instantaneous magnitude and marginal direction law. The hypothesis predicts longer reasoning with refreshed directions. |

For zero innovations use zero injection and report their frequency. Verify zero injection reproduces ST and native injection reproduces HX before interpreting synthetic interventions. Record read norms, adjacent directional correlations, correct-cell repetitions, truncated length and closure. Bootstrap paired differences by item, retaining seeds together.

For the decision-local rival, replay existing solved continuations first. Identify positions where the exact sampler’s retained support contains both a published reconsideration marker and an alternative. In free generation, remove native read error only there using an exact shadow forward pass, versus the same number of randomly selected positions on matched replay traces as a preliminary control. Confirm any apparent effect with a prospective randomized control matched for expected intervention frequency. Keep sampling unchanged. Failure of selective protection to outperform random protection weakens this rival.

Start with one-item parity and timing, then the fixed-versus-refreshed contrast. The synthetic contrast establishes sensitivity to temporal correlation. Require the native innovation controls to connect it to HX. Retire the hypothesis if refreshing directions produces no appreciable delay at sufficient precision while accumulated native error restores the delay. An imprecise null remains unresolved.

These are diagnostic shadow computations, requiring additional state and arithmetic. Profile before funding further arms within the 64 GPU-hour limit (`CHARTER.md:115–123,135`).

## 4. Design decision

**Stop at the intervention.** No recorded result yet establishes that changing read direction causes the delay. A persistent correction buffer would consume bytes currently protecting recent writes, and its expected accuracy is unknown. The experiment determines whether such a representation deserves an equal-byte implementation and throughput test under `CHARTER.md:22–23`.