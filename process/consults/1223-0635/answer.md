## 1. Keep the failure. Allow one separately registered experiment.

W5S failed its frozen falsifier. Even perfect remaining results give 4/10. The signed X_0_12 result is particularly damaging to the allocation rationale.

I would nevertheless authorize one **explicitly post hoc, hypothesis-generating accuracy experiment**, provided the charter permits a documented amendment. The new question is whether substantial early trajectory fidelity buys free-generation accuracy despite poor local exchange predictions. The original experiment remains failed.

I would register the following before generation:

- Freeze the existing W5S file, decoder, seeds, item set, scoring and timeout policy. Run all 634 once, without interim inspection.
- Primary comparison against DB7 using paired accuracy differences and a 95% paired bootstrap CI. Require a gain of at least 3 percentage points with the lower bound above zero.
- Report HX1017 comparison, both task breakdowns, output lengths and timeout rates regardless of outcome.
- No W5S variants selected using these results. A win establishes an interesting candidate, with independent items required for confirmation.

The 3-point threshold is my proposed practical minimum. The early KL advantage motivates the experiment. It cannot rescue the exchange test. Also, percentages of two different costs are insufficient to establish statistical underpowering without calibrating their relationship.

## 2. Diagnose the late regime before optimizing again

**Late KL.** My leading hypothesis is accumulated recurrent error approaching a common downstream sensitivity regime, potentially amplified through attention-cache feedback. The large late cost separation with almost identical KL suggests substantial failure of the local-to-global mapping. Three similar means alone do not establish a floor.

At token 3072, fork each forced history into a 2×2 intervention independently restoring recurrent state and attention cache from its exact-state reference. Continue normal quantized writes and measure immediate and subsequent KL in short windows.

- State restoration gives a large drop followed by regrowth → recurrent accumulation.
- Cache restoration dominates → historical contamination carried by attention.
- Only joint restoration works → coupled feedback.
- Rapid convergence even after joint restoration → investigate fresh-write error and late-token sensitivity.

Because each reference already uses its own KV configuration, ordinary shared KV quantization error cannot directly explain the observed KL. Repeat a small subset with high-precision KV to identify interaction.

**Width inversions.** I suspect persistent rounding bias or small updates becoming trapped on recurrent quantization grids, compounded by width-dependent RSR error direction. Repetition across eight histories makes pure sampling noise less persuasive.

Replay the offending heads with identical recorded inputs. Cross **single-write quantization from exact previous states versus recursive quantization** with **RSR versus ordinary nearest rounding** as a diagnostic. Record raw state error, future-read projected error and signed error autocorrelation.

An inversion confined to recursion implicates accumulated bias or trapping. One confined to RSR implicates directional shaping. A single-write raw-error inversion warrants checking scale selection, clipping and implementation against an independent scalar reference.

## 3. Next cost and stopping rule

I would try one more cost, **downstream sensitivity-weighted recurrent replay error**.

On benchmark-free long texts, replay each width recursively. Measure the actual delivered perturbation and propagate it through a frozen downstream Jacobian to the final normalized hidden representation. Estimate squared displacement using random projections, retaining temporal correlations over short windows. Weight early, middle and late windows equally initially. Preserve reproducible nonmonotonic width curves in the DP.

This captures downstream amplification without teacher-distribution divergence. Validate first on held-out, deliberately large equal-byte exchanges spanning early and middle layers, with adequate precision to resolve them.

**Stop condition:** If substantially different allocations produce statistically equivalent downstream effects within a preregistered practical margin, while reallocating the same total bytes between KV and state produces clear, reproducible improvements, move to joint planning.

I would not declare width allocation exhausted from late KL alone. HX1017's accuracy advantage is strong evidence that something consequential differs between plans, although its accuracy-informed selection makes the magnitude optimistic.