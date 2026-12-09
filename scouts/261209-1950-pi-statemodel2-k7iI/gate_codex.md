**K1 — PARK · strong question · `strawman-rival` in H1.** The open question is whether errors at *different write times* reinforce or cancel in the future-loss gradient direction often enough to change which heads should receive extra storage. The proposed comparison can declare a win even when every cross-time term is zero.

Let \(x_{ti}=g_{ti}e_{ti}\) for state coordinate \(i\) at write \(t\). Up to common normalization, three scores matter:

| Score | Expression | What it retains |
|---|---|---|
| Published GGA, Eq. 8 | \(\sum_{t,i}x_{ti}^2\) | Individual coordinate contributions |
| K1’s stated diagonal rival | \(\sum_t(\sum_i x_{ti})^2\) | Also permits coordinates to reinforce or cancel within one write |
| K1’s full score | \((\sum_{t,i}x_{ti})^2\) | Also permits reinforcement or cancellation across writes |

With **one write**, two codecs giving \(x=(1,-1)\) and \(x=(0.6,0.6)\) already reverse rank. GGA prefers the second (0.72 versus 2). Both of K1’s scores prefer the first (0 versus 1.44). Thus a win over published GGA can come entirely from within-write cancellation. Conversely, a win over K1’s stated diagonal rival would test temporal terms, but would leave the comparison with published GGA open. The paper explicitly describes Eq. 8 as weighting residuals “at individual coordinates.” Appendix B.3 also calibrates GGA@6+PW on the historical writeback state with the FP8 queue active, so some codec dependence already enters the published comparator. [GGA §4.2.2 and Appendix B.3](https://arxiv.org/html/2610.39931v1)

**What remains novel.** Li et al. already derive off-diagonal temporal terms for accumulated *state error* and trace their coherence to lost updates. Jiang already shows that breaking scale feedback reduces INT4 excess NLL while leaving substantial residual damage. Neither result says which of two equal-byte exchanges will lower *future loss* on a held-out reasoning trace. K1’s squared projection is a second moment of a first-order loss perturbation. It can predict that signed loss ordering empirically, but the ordering does not follow from the expansion. Bias is already in the second moment, and measured on-policy write errors already reflect scale feedback. Adding either again would require a separately defined residual. [Li et al. §§2.2–2.3](https://arxiv.org/html/2610.15709v1) · [Jiang §5 and Table 3](https://arxiv.org/html/2610.15139v2)

**The internal record supports neither MERGE nor PASS.** C-0146/E-0050 tested direction-count allocation against GGA and lost 14 accuracy points at four bits. G-0165’s revival condition remains unmet. Keeping the adjoint motivates a different comparison. C-0155/E-0072 tests rounding × scale control at six bits, while C-0153/E-0067 measured whole-codec differences and short-lifetime concentration. None tested temporal loss-weighted exchange rankings. E-0067 also places PACE48 at **6.44** effective bits and GGA+PW at **5.78**. Its PACE48 result therefore cannot establish a matched-byte win at K1’s budget.

**The fact that decides admission** is whether temporal terms alone produce enough statistically distinguishable, budget-feasible exchanges to change the locked allocation. On the existing E-0067 dev traces, score the same codec menu three ways as above, with identical trajectories and byte accounting. Select disputes on the calibration half and replay them on the held-out half. Count distinct heads and estimate uncertainty across shared traces. Counting all pairwise exchanges from one head as independent would exaggerate precision. For strictly opposed sign predictions and untied outcomes, accuracies are complementary, so a 70% full-score hit rate means 30% for its rival. The rival’s decisive prediction concerns these same exchanges.

If the temporal term changes the allocation and its held-out sign advantage clears noise, advance to the equal-byte reasoning test. If the picks coincide, disputes fall below K1’s 5% floor, or only within-write cancellation explains the advantage, retire the temporal allocator. At 300 items, a three-point gain is nine net wins. An approximate paired 95% lower bound clears zero at that margin only with roughly 21 or fewer discordant items. E-0067’s 19/4 split concerns a different contrast at 8K and cannot establish that precision at 16K. A decisive loss would retire this score for the tested codec menu and budget. It would leave other refinements of GGA open.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: "Does cross-time weighting alone produce resolvable exchanges that change the equal-byte pick? Compute the three scores on existing E-0067 split dev traces and replay calibration-selected disputes on held-out traces. Advance if the temporal term changes the pick and predicts the disputed loss signs above noise. Retire if disputes are too rare, the pick is unchanged, or the gain is entirely within-write."
  searched: "2026-12-09. GGA Gated DeltaNet gradient-guided allocation PW-S8 implementation; recurrent-state temporal covariance, off-diagonal error, coherent accumulation, adjoint and mixed-precision allocation; scale-state feedback, replay and checkpointed quantization. Searched internal claims, outcomes, graveyard and literature by mechanism and ID."
  nearest: "arXiv:2610.39931 §4.2.2 Eq. 8 and App. B.3; arXiv:2610.15709 §§2.2–2.3; arXiv:2610.15139 §5/Table 3. C-0146 refuted, E-0050 audited kill, G-0165 closed with revival condition unmet. C-0153 parked, E-0067 feasibility done. C-0155 hypothesized, E-0072 running."
  shown: "GGA prices coordinatewise squared residuals with the writeback adjoint. Temporal coherence of state error and dynamic-scale feedback are established. Direction-count allocation lost to GGA. The internal codec comparisons do not identify the value of temporal loss weighting."
  open: "At the same resident bytes and on identical exchange opportunities, do cross-time terms improve held-out signed future-loss rankings beyond within-write projection, change the pick, and improve 16K GSM8K accuracy over faithful GGA+PW?"
  reason: "The current H1 misidentifies GGA and can attribute a spatial ranking reversal to time. The relevant disagreement rate and precision require trace data. The recorded PACE48 configuration exceeds the target budget."
  contribution: "A win would show when temporal coherence in loss-sensitive directions justifies moving bytes between recurrent heads and codecs and improves reasoning accuracy. A decisive loss would retire this temporal score at the tested budget."
```