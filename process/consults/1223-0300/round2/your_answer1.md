# Recommendation

**Finish DB7+RSR, then prioritize the joint allocation experiment over further refinement of state widths unless the frozen rule triggers.** In parallel, treat adaptive-basis compression as a serious competing state representation. Its published 4B result is considerably more relevant than the brief suggests.

## 1. Nearest related work and remaining novelty

| Work | What it establishes | What remains open |
|---|---|---|
| [Optimal Brain Compression, NeurIPS 2022](https://arxiv.org/pdf/2208.11580) | Independently compress each layer at candidate widths, measure calibration losses, then solve a budgeted DP. | Recurrent errors accumulated under deployed rounding. |
| [RateQuant](https://arxiv.org/pdf/2605.06675) | Measures distortion at 2–6 bits under the actual KV quantizer. Transferring another quantizer’s distortion model can worsen allocation substantially. | Recurrent dynamics and generated reasoning accuracy. |
| [PACE](https://arxiv.org/pdf/2610.29545) | Measures one-rounding error under its state representation and estimates persistence to select 8-bit heads. | Empirical multi-write distortion curves, flexible widths and global byte optimization. |
| [KVTuner, ICML 2025](https://proceedings.mlr.press/v267/li25dd.html) | Searches heterogeneous layer-wise KV precision configurations. | Joint allocation with recurrent memory. |
| [Shin, Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968) | Explicitly studies both memories under one budget. | Heterogeneous joint allocation and generated-answer interaction measurements. |

The nearest methodological precedent is **OBC combined with RateQuant**. PACE is the nearest recurrent-specific precedent. The [Gramian paper](https://arxiv.org/pdf/2609.30950) itself documents correlated write errors, strengthening the case for empirical recurrent distortion measurement.

I found no direct precedent combining deployed-rounding-aware recurrent allocation, per-layer KV allocation, a common physical byte budget and long generated-answer evaluation. That combination is the defensible research contribution. Measuring candidate quantizers before allocation already has precedent.

## 2. Is separability justified?

**As an initial computational approximation, yes. As an empirical conclusion, no.**

Shin’s 4B interaction estimate is +0.003 nats at **KV4/S6**, without a paired interval. Its main evaluation uses 256 teacher-forced decode tokens, with a 1,024-token check. Crucially, its joint configuration was never evaluated on GSM8K. [Paper, §§5–6](https://arxiv.org/pdf/2611.38968)

Long generation introduces trajectory divergence, repetition and budget exhaustion. Both memories influence subsequent writes through the residual stream. Small average NLL interactions can coexist with large answer-level interactions.

**Cheapest decisive test:** reuse the existing KV3 exact-state and selected 7 MB RSR results. Run those same two state configurations at KV2. Compute the paired difference-in-differences,

\[
I=[A(S_7,K_2)-A(S_{16},K_2)]
-[A(S_7,K_3)-A(S_{16},K_3)].
\]

Bootstrap the four outcomes jointly by item. Predeclare ±2 percentage points as practical equivalence. An interval wholly inside supports local separability. An interval wholly outside rejects it. Otherwise remain undecided. Report cap exhaustion and task-specific effects alongside accuracy.

This diagnostic deliberately varies bytes. Final allocation comparisons must match bytes.

## 3. Recommended experimental sequence

The following thresholds are proposed decision rules.

| Step | Hypothesis and crude test | Kill criterion |
|---|---|---|
| **1. Finish DB7** | RSR makes width selection less consequential. Compare both width maps with and without RSR. | Preserve the frozen 3-point rule. Below 3, adopt DB7+RSR. Above 3, proceed to step 2. |
| **2. Conditional state refinement** | Residual sensitivity changes under RSR. Replay independent calibration trajectories at each candidate width using actual quad+RSR writes. Measure accumulated, output-projection-weighted read error against exact state. Solve byte DP. | Abandon refinement if it recovers less than half the HX–DB7 accuracy gap. |
| **3. State frontier** | State marginal returns decline near 7 MB. Generate benchmark-free maps at approximately 5, 7 and 11 MB. | If 11 MB gains under 1 point over 7 MB, deprioritize additional state spending there. |
| **4. Interaction** | Independent optimization is adequate locally. Run the factorial above. | Reject practical independence using the ±2-point criterion. |
| **5. Joint allocation** | Selective KV downgrades finance more valuable state upgrades. Compare three preregistered equal-byte configurations around KV3/S7. | Stop developing a more complex joint optimizer if its gain is below 1 point with a paired upper confidence bound below 2. |

At 16,384 tokens, one KV layer’s 3→2 downgrade releases approximately **4.19 MB**. At 6,000 it releases **1.5 MB**. This makes a single-layer exchange the natural first experiment. Define the budget at the declared context length and include all metadata, residuals and buffers.

If interaction is substantial, calibrate state costs conditional on a few KV configurations and search their combined frontiers. Avoid directly summing unrelated KV and state distortion units.

## 4. The basis threat is real

[Plane/Spectral](https://arxiv.org/pdf/2612.02307) reports **4B Plane INT8 at 6.655 MiB**, approximately 6.98 MB, with LongBench only 0.12 points below dense. Including workspaces raises measured allocation to 7.611 MiB.

Run Plane against DB7+RSR immediately after selection, under identical W4, KV3, prefill, generation and scoring conditions. Report persistent private bytes, amortized shared bytes, peak workspace and decode latency separately for both.

If Plane wins by ≥2 points at matched memory, shift priority toward rank allocation. If within 1 point, let measured throughput decide. Rank and coefficient precision can eventually share the same allocation framework.

## 5. What I would avoid

- Further analytical refinements of nearest-rounding Gramian costs before measuring RSR residuals.
- Benchmark-derived head sensitivities, short-window KL, or repeated optimization against the 634 verdict items.
- An exhaustive joint search before testing interaction.
- Claiming equivalence from an insignificant difference.
- Optimizing the 9 ms encoder deeply before establishing that the state representation survives the Plane comparison.