## 1. DB7 — test excessive forgetting

The leading suspect is clipping-induced loss of old content. The deterministic law reproduces essentially the entire deficit without noise. Correcting lost updates in the codec recovers no detectable closure. Together these implicate \(a\), but leave interactions unidentified.

**Run DB7’s 2-bit \(a\) alone in exact arithmetic**, all other coefficients zero, no noise, paired prompts and seeds. One arm, 1.2 GPU-h. This avoids the instability confound of widening the range.

Predict approximately 33–36% closed and 12–16% right if old-content loss is sufficient. Predeclare half the observed closure deficit (5 points) as the minimum effect for a dominant explanation. Kill standalone dominance if the paired 95% interval excludes that much harm. An intermediate result warrants testing interactions.

The physical magnitude matters. Along an otherwise preserved direction, \(0.96^{17}\approx0.50\). A head designed to retain information for hundreds of tokens can effectively forget it within tens.

## 2. HX1017 — distinguish forgetting from noise

First establish the phenotype. The supplied 63.3% continuation result is deployed HX1017. Corrected HX1017’s higher free-generation closure establishes more finishes by the cap, but does not establish earlier departure on identical histories.

Three rivals are plausible.

- **Beneficial forgetting.** Attenuation clears stale evidence sustaining repetitive reasoning.
- **Noise.** Perturbations break persistent trajectories or increase the probability of sampling a rare closing token.
- **Interaction.** Attenuation stabilizes noisy states, producing behavior neither component generates independently.

Use identical exact-written prefixes and paired 1,024-token continuations. Complete a \(2\times2\) factorial with \(b=c=0\), crossing HX1017’s \(a\) with matched injected residual noise. Exact already exists. Include corrected real codec as a fidelity check.

Measure cumulative closure and immediate closing-token log odds on teacher-forced prefixes. A shift before trajectories diverge supports a direct stopping bias. A continuation-only effect suggests altered trajectory dynamics. Check correctness separately. Earlier surrender can also raise closure.

If noise alone runs away, report the interaction as unresolved beyond the stable horizon.

## 3. Which heads need protection?

Count ignores memory demand, downstream influence and cancellation. HX1017 could suffer substantial damage in some heads while benefiting elsewhere.

My benchmark-free score is **future predictive sensitivity to old-content attenuation**. On unlabeled long text, teacher-force exact and single-head \(a=-0.04\) trajectories. Rank heads by

\[
D_h=\mathbb E_t\,D_{\rm KL}
\big[p_{\rm exact}(\cdot|x_{\le t})\Vert
p_{a_h}(\cdot|x_{\le t})\big].
\]

Use short attenuation windows followed by exact updates to measure persistence separately. This captures whether retained information survives, gets queried and matters downstream. KL measures disruption, not benefit.

Validate prospectively by restoring \(a=0\) in equal numbers of high- versus low-ranked DB7 heads in the deterministic model. Hold allocations fixed. Compare against layer and native decay baselines.

## 4. Novelty

[Qin and Shao](https://arxiv.org/abs/2612.29580) already establish stalled forgetting and stopping failure. [Li et al.](https://arxiv.org/abs/2610.15709) establish coherent update loss. [Jiang](https://arxiv.org/abs/2610.15139) separates instability from functional degradation.

The opportunity is demonstrating **opposing causal errors in memory lifetime**, with head identity predicting which dominates at equal bytes. Stronger still would be identifying when excessive forgetting improves reasoning. The present evidence motivates both claims but establishes neither.

```text
DB7 TEST / Exact + DB7 2-bit a alone, paired full generation.
HX1017 TEST / Shared-prefix attenuation × noise factorial, corrected codec check.
KILL / Exclude ≥5-point DB7 harm, reject HX mechanisms missing their predicted contrasts.
NEW OR NOT / New if opposing lifetime errors and selective rescue predict unseen outcomes.
```