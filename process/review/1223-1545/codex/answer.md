## Recommendation

**Continue E-0191, but make the next six hours about whether quantization changes the lifetime of old information relative to recent writes.** Finish the registered gain experiment, then distinguish this explanation from uniform shrinkage of the entire recurrent state.

This is the most promising route to the user's original deliverable, a benchmark-free state width cost that explains why HX1017 wins and can improve on it. The project now has unusually good evidence about what changes during generation. It still lacks a causal account of which rounding errors deserve extra bits.

The latest failed intervention offers a particularly useful clue. The codec stores a rounded matrix and a queue of eight recent writes. Removing the measured whole-state shrinkage through the matrix scales reduced the measured shrinkage by only 26%. That could mean the codec changes the balance between older and newer information in a way that the current whole-state measurement obscures (`experiments/E-0191/log.md`, r41, r44–46).

Investigate that distinction before developing another allocation rule or pursuing the isolated runaway head.

## What changed in six hours

### The previous review's chosen experiment succeeded

The missing DB7-at-KV2 cell was worth buying. The equal-byte HX1017 advantage over DB7 changed substantially with KV precision.

| Generated accuracy | KV3 | KV2 |
|---|---:|---:|
| HX1017 + RSR | 89.6% | 84.2% |
| DB7 + RSR | 82.0% | 65.6% |
| Advantage | 7.6 pp | 18.6 pp |

The interaction was **+11.0 points [7.1, 15.0]** on 634 items. More importantly, Zebra showed +13.6 [9.3, 18.0], while MATH showed −8.3 [−15.5, −1.1] over three seeds. The opposite signs persisted in log-odds. HX1017 still won in both tasks at both widths (`E-0190/log.md`, r67–68, 11:36).

This establishes that a fixed additive accuracy penalty for KV precision cannot describe these two state plans. It leaves open whether the optimal allocation changes. The task split is a valuable future prediction test for any proposed mechanism.

The accompanying decomposition also weakened the original explanation of HG7. Single-head costs already identify the 44 promoted middle-layer heads with AUC 0.92. The group factor alone achieves 0.28. The relative middle-layer cost changes from 0.15 to 0.27 before reaching 0.32 with joint measurement, with KV precision and measurement stride still confounded (`E-0190/plan.md`, CPU decomposition, `code/dec190.py`).

The matched factorial that would separate those effects remains undone. Deferring it was reasonable given the user's subsequent explicit priority for understanding the state mechanism (`process/goal_sources.md`, December 23).

### There is a credible benchmark-free allocation result, with an important limitation

HG7 + RSR reached 85.5% against DB7 + RSR's 82.0%, a gain of 3.5 points [0.5, 6.5]. It lost 4.1 [−6.8, −1.4] to HX1017 + RSR. HG7 and HX1017 reached the cap at almost identical rates, 8.7% and 8.5%. Their finished-wrong rates were 5.8% and 1.9% (`E-0190/log.md`, r65, 10:50).

That is progress toward the width objective. It also supplies a strong counterexample to optimizing termination alone. The existing structured-answer guard passed all 78 finished examples and missed the benchmark failure. Exact layer-0 state during answer writing recovered 9.2 points [1.3, 18.4] on selected failed histories in the corrected analysis (`E-0190/log.md`, r69–70, 11:54).

Keep the distinction between reasoning completion and answer fidelity in the final cost evaluation. Further investigation of capitalization itself would have low value now.

### The strongest new result is causal

E-0191 separated the probability of closing the reasoning process from the distribution over tokens written if reasoning continues. The two processes can be exchanged on identical prefixes.

| Source of closing probability | Source of continuation tokens | Closed by 16,384 |
|---|---|---:|
| HX1017 | HX1017 | 47.2% |
| HX1017 | DB7 | 36.0% |
| DB7 | HX1017 | 47.0% |
| DB7 | DB7 | 33.8% |

The continuation distribution carried **12.2 points [8.8, 15.9]** of the gap. Direct closing probability carried 1.2 [−1.0, 3.6]. The same-plan control passed, although its interval was wide (`E-0191/log.md`, r2–5, 12:16 and 12:39, `results/mix191.json`).

This substantially changes the research problem. The useful question is how recurrent rounding changes the reasoning trajectory enough to reach fewer opportunities to finish.

The follow-ups narrow it further.

- **Re-check language explains a minority.** Transferring most of the difference in cue frequency recovered 4.0 points [1.4, 6.8] of an 11.2-point gap. A neutral control recovered zero (`E-0191`, r7–10, `results/cue191.json`).
- **The effect is renewed by new writes.** For DB7, the later-write contribution to cue log-odds was +0.224 [0.133, 0.326] after the switch. KV and convolution history contributed +0.008 [−0.019, 0.034]. The stored state contribution faded (`E-0191`, r14–15, `results/step2b.json`).
- **W5S defeats a simple signed-token explanation.** Its cue shift was essentially zero despite frequent failure to finish. An exact-state reader on W5S-generated text found only 0.27 [0.08, 0.73] of the closing rate on HX1017-generated text. DB7's corresponding estimate was 1.11 [0.38, 3.02], too uncertain to establish the same mechanism (`E-0191`, r16–19).

These are meaningful advances. In particular, discovering that W5S violates the initial account prevented another premature width rule.

## Why the current gain experiment matters

The one-write measurements found that the component of rounding error aligned with the updated state accounts for only 0.9–1.2% of error energy, yet its per-head reproducibility across text halves is 0.997. Around 90% of heads shrink. In layers 10–14, the estimated shrinkage per write is approximately:

| Plan | Shrinkage |
|---|---:|
| DB7 | 0.5–0.9% |
| HX1017 and HG7 | 0.2–0.4% |
| W5S and W5E | 0.05–0.1% |

Source: `E-0191/log.md`, r27–31, `results/step4a.json`.

The gain-only injection reproduces the observed DB7 versus HX1017 difference in raw cue odds, +0.47. That agreement is encouraging but post hoc. The filtered closing probability was zero throughout those forced rows. The held-out residual predictions passed their windows, with W5S close to the boundary (`E-0191/results/step4b.json`, `step4b_W5S_HG7.json`, partner p6 reading in `log.md`).

There is a productive tension here. DB7 shrinks more than HX1017 and performs worse. W5S shrinks less and also performs worse. A scalar price proportional to shrinkage magnitude already faces a serious counterexample. The identity of affected heads, the age of the affected information, or interaction with the remaining error has to matter.

The registered free-generation experiment should finish. Its exact-state injection arms r42–43 can establish whether the observed gain difference is sufficient to change termination. Its corrected removal arms can establish whether an implementable scale change recovers the gap.

There is one important distinction in interpreting those results. The injection multiplies the entire exact state. The removal changes only the rounded matrix's column scales, leaving the queue untouched (`E-0191/code/gain191.py`, `gainm191.py`). These interventions can have different effects even when they achieve the same measured whole-state projection. A disagreement between them is scientifically informative.

## The cheapest decisive next comparison

### 1. Reuse the measurements already being collected

Write the updated state as \(U=M+Q\), where \(M\) is the matrix being re-encoded and \(Q\) holds the recent writes. Let \(e\) be the one-write error.

The current whole-state coefficient is

\[
\gamma_U=\frac{\langle e,U\rangle}{\lVert U\rVert^2}.
\]

Estimate separate coefficients for the matrix and queue directions by fitting

\[
e \approx aM+bQ+\epsilon.
\]

This requires no additional recording for HX1017 and DB7. The saved statistics in `E-0191/code/brg191c.py` contain the necessary inner products, since \(Q=U-M\). Fit on one half of the texts, measure held-out improvement over the single-coefficient model on the other half, and report conditioning where the two directions are nearly collinear.

The question is whether the plans differ reproducibly in \(a-b\), the relative distortion of accumulated information and the recent queue. Check its location and size separately from total error energy.

There is a cheap mathematical control. Under pure matrix shrinkage, the whole-state gain should approximately equal

\[
\gamma_U \approx
a\,\frac{\langle M,U\rangle}{\lVert U\rVert^2}.
\]

Use this to predict the original failed trim before interpreting the corrected one. If the measured geometry predicts the observed 0.97-to-0.72 slope change, the failure itself becomes evidence about the mechanism.

### 2. Make the rival explanations disagree on the same intervention

On the existing non-benchmark texts, compare two perturbations in an exact-state diagnostic replay.

- Apply the observed uniform whole-state gain.
- Apply the measured matrix-versus-queue distortion, adjusted to give the same projection onto the whole state.

The second can be implemented by adding the component of the matrix direction orthogonal to \(U\) while holding the original gain fixed. Reuse the queue representation from the deployed reference and verify that the intended projections are achieved. This is a diagnostic intervention with no deployment claim.

Measure the difference in the **sampled continuation distribution** and its agreement with the deployed HX1017–DB7 contrast. Include the residual after excluding the already-tested cue set. Keep raw logits, entropy and filtered probabilities separate. Require a prediction for W5S before opening its corresponding measurements.

If the two interventions are indistinguishable on held-out continuation distributions, further free generation for this hypothesis has little value. If they differ materially, carry the informative pair into a small paired 16K free-generation test using the existing non-benchmark prompts and scorer. Keep the registered step-5 sample for the original verdict. Reduce prompts or seeds for the new screen, preserving the cap.

The key outcome is whether changing the older-versus-recent balance changes completion at fixed whole-state gain. Track structured-answer correctness wherever it is available, including values and exact forms. HG7 showed why key presence alone is insufficient.

### 3. Decide what kind of cost is justified

- **Whole-state gain succeeds, and separating the queue adds little.** Develop the simpler signed per-head response model. Require it to predict the direction of a held-out plan difference before running another allocation.
- **Relative distortion explains additional behavior at matched gain.** Build the cost around the effect of a width on retained older information relative to recent updates. Test against decay-only protection and the existing HG7 measurement.
- **Neither transfers to free generation.** Retire gain as a sufficient mediator. Use the saved step-4c residual experiment to separate content-dependent error from generic noise, respecting the norm-matching correction already recorded by partner p6. W5S is the first case that explanation must cover.
- **The intervals remain wide.** Keep the causal question open. A noisy partial effect should not authorize a full benchmark allocation run.

This comparison is an extension of the current work, with a CPU-only first decision and a small incremental GPU budget. It is feasible within the next window if the existing jobs finish normally. I found no completed step-5 verdict in the available result files.

## Why this is the best use of the next six hours

Across the preceding three days, the most consequential experiments repeatedly identified the importance of **what new writes do to information already present**.

On December 21, protecting the middle layers recovered 33.3 points on selected capped histories, but funding those bits from early layers erased the benefit. After correcting the dither-decode issue, the donor experiment attributed +41.7 [20.8, 64.6] to future writes, with the past contribution uncertain (`E-0184/log.md`, 11:06–12:08).

On December 22, Q9 reduced forced KL from 0.0213 to 0.0089 in one stratum. Its generated accuracy was −1.7 points [−4.1, 0.6] relative to HX1017. All its additional paired losses were cap hits. Later writes added 1,422 [1,091, 1,743] reasoning tokens following an already solved Zebra grid, while stored state error shortened the continuation (`E-0187`, r9, r32, r51).

The read-shaped rounding idea then delivered the largest recent advance. RSR improved HX1017 from 83.8% to 89.6%, +5.8 [3.5, 8.2], at equal per-request bytes. But W5S had lower forced KL than HX1017 and achieved only 80.3% (`E-0190`, r16, r50). The shared 3.5 MB RSR table and step speed remain deployment questions.

Today's continuation swap and gain measurements finally put these results in contact with a causal mechanism.

**The main bottleneck is converting a successful physical measurement into a prediction about a finite allocation decision.** The project has generated several strong ideas. It has repeatedly lost time when a measurement of error magnitude or a next-token statistic became the basis for a new plan before demonstrating that it explains the important differences between existing plans.

The fastest improvement to the idea process is to require every proposed mechanism to explain a pair that its strongest rival misorders. Here the useful pair is HX1017 and W5S, with DB7 establishing the original effect and HG7 guarding against answer damage. Freeze the differing prediction and the cheapest intervention that can overturn it. This would make the existing collection of expensive generations substantially more valuable.

## Comparison with the alternatives

**Continuing step 5 exactly as planned** is worthwhile and should receive priority over unrelated work. Its limitation is that the add and trim interventions act on different parts of the state. The proposed decomposition is a low-cost way to interpret both outcomes and extract a stronger idea from the failed first trim. It also avoids assuming that clearing the registered gain threshold establishes a general width cost.

**The strongest external rival is decay-aware protection and preservation of small updates.** [DAMP](https://arxiv.org/abs/2608.27513) uses the stability of relative decay across prompts to guide mixed precision. [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) demonstrates that stalled decay in slow Gated DeltaNet heads can cause excessive reasoning under bf16, with causal reproduction and recovery through targeted interventions. That is a demanding precedent for the project's mechanism claim.

The new opportunity is that a low-bit codec with a recent-write queue may distort effective memory lifetime even where nominal decay remains correct. The cheapest observation capable of elevating the published explanation above the proposed one is a held-out comparison of measured decay stalling against the relative matrix/queue distortion on the same heads and writes. If decay alone predicts the affected heads and restoring the missing decay reproduces the continuation and completion recovery, adopt it as the strongest baseline and reassess whether an original cost remains necessary beyond it.

**The runaway HG7 head** deserves a small controlled check, especially because its three-bit version uses plain rounding while the two-bit version uses dither. Its energy reached millions of times the median in two of sixteen texts (`E-0191/log.md`, r27–31, 15:10). The proposed two-bit, three-bit and dithered-three-bit replay on those texts is cheap. It could establish that greater nominal precision worsens stability under this codec. It does not presently explain the HX1017–DB7 gap or W5S failure. Keep it secondary unless the effect replicates broadly or predicts a consequential generated failure.

**KV rounding and another benchmark contest** should wait. The previous review established a real interaction, and the user subsequently put KV2 behind the state question. The project still owes a matched comparison against the strongest published methods, an independent accuracy verdict and hardware evidence. None has yet been established by the current development wins.

The reasonable six-hour objective is a causal distinction that tells the researcher what quantity a width model should preserve, with a concrete prediction on an existing difficult plan. That would be a larger advance toward G-80 than another empirically selected allocation.

```review
direction: {next: "Finish E-0191 step 5 and distinguish uniform whole-state shrinkage from differential distortion of the rounded matrix and recent-write queue at matched whole-state gain.", why: "The continuation process carries most of the completion gap. The failed first trim exposes a distinction between old and recent information that could explain why error magnitude and scalar gain misorder equal-byte plans.", evidence: "E-0190 r65 HG7 85.5 vs HX1017 89.6 despite nearly equal caps; r67-68 KV interaction +11.0 [7.1,15.0]. E-0191 r2-5 continuation +12.2 [8.8,15.9] vs closing +1.2; r16-19 W5S exact-reader rate ratio 0.27 [0.08,0.73]; r27-31 gain reproducibility 0.997; r41 trim slope 0.97 to 0.72; r44-46 and code/brg191c.py provide matrix statistics.", test: "Fit matrix and queue coefficients from existing inner products on split texts. Predict the failed trim and compare whole-state gain with equal-projection matrix-versus-queue distortion on held-out filtered continuation distributions. Freeze a W5S prediction, then take the discriminating pair to paired 16K non-benchmark generation with answer-fidelity checks.", cost: "CPU first using r44-45, then an estimated 1-3 incremental GPU-hours for diagnostic replay and a small paired free-generation screen if warranted, alongside the registered runs.", decide: "If differential distortion adds reproducible held-out and free-generation explanatory power, derive a memory-retention width cost against decay-only protection. If uniform gain suffices, use the simpler model. If neither transfers, investigate content-dependent residual error before another allocation. Keep inconclusive effects open."}
blockers: []
```