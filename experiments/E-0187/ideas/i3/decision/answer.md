## Evidence

Huang et al. allocate GDN state widths using quantization residuals and sensitivity to future prediction loss. On Qwen3.5-4B/9B, adding PW-S8 to GGA@4 reduces mean generation length by 32.32%/36.77%. At similar storage, GGA@4+PW-S8 beats GGA@5 by 2.61/0.41 accuracy points. They measure repetition, truncation and natural termination, leaving the intervening reasoning error unidentified. [GGA+PW, Figures 6–11 and Tables 7–8](https://arxiv.org/pdf/2610.39931).

Tyagi et al. distinguish distorted clues, unsupported assumptions and propagation of earlier incorrect conclusions in grid-puzzle reasoning across models including GPT-4 and Llama-2. Their taxonomy provides observable error events without identifying their recurrent-state cause. [Table 2 and §3](https://aclanthology.org/2024.emnlp-main.1111.pdf).

Our evidence separates prediction fidelity from successful reasoning.

- At equal 6,997,760 bytes, Q9 reduces forced-window KL from 0.0213 to 0.0089 on T, yet increases caps by 3.3 pp [1.1, 5.5]. Every Q9-only accuracy loss involves a cap. Exact periodic loops are absent (`question.md:15,38,50`).
- Exact state solves 35 of 37 Q9-only caps. All-8-bit recovers 6.9 accuracy points over HX at higher memory. HX already has higher integrated closing propensity than exact on Q9-capped texts (`question.md:45,50,55`).
- Zebra accounts for the demonstrated lengthening. MATH mean lengths are effectively unchanged (`facts.md:10`).

**Concrete case.** On Zebra `187175`, seed 349176, the correct grid assigns Carol to house 1 and Eric to house 2. HX produces a JSON grid with those names reversed, also reverses the vacation assignments, then continues generating. Exact finishes correctly at 11,734 tokens and A8 at 8,156. Both HX and Q9 reach 16,384. This establishes an incorrect binding before the cap. Whether the binding was previously correct remains unmeasured.

Sources under `E-0187/out/` on the storage path in `facts.md:14` are `s2/HX_s2f_00.jsonl:26` and `ex/ex_00.jsonl:26`, comparing generated name tokens 47790/90058 against the exact grid and gold. Scores are in `E-0187/results/pu_{HX,Q9,EE,A8}_zebra.jsonl:176`.

## Gap

**Does recurrent-state corruption make the model abandon a deduction it has already established correctly, forcing it to search the same logical alternatives again?**

That would explain nonperiodic, lengthy reasoning despite locally normal closing propensity. It would also distinguish two allocations that preserve average predictive fidelity equally but differ in their ability to preserve established bindings across intervening reasoning.

The distinction matters for the per-head width cost (`question.md:4`). Existing recall-information modeling reduces to weighted readout MSE under its assumptions, and per-head rollout exit pricing proved prohibitively expensive (`tried.md:28,40`). Neither identifies which read invalidates a deduction.

HX has 68 capped Zebra outputs among 546. Perfect recovery of those alone bounds improvement at **12.45 Zebra accuracy points**. Exact-state accuracy exceeds HX by 8.1 points. The measured Q9−HX paired accuracy interval spans −3.5 to +1.3 points, approximately ±2.4 points of uncertainty at this sample size (`results/stage2_fresh.json:65–77`, `question.md:38,50,55`). The recoverable share attributable to abandoned deductions and the noise of a cheaper semantic scorer are unknown.

## Hypothesis

At a later use of a previously established binding, query-aligned accumulated state error changes the preferred entity or value. The model admits an already eliminated alternative, detects the resulting inconsistency and reopens the search. A small error at this decision can consume thousands of tokens. Larger errors elsewhere can leave the logical search unchanged.

This predicts that restoring the corrupted read **at reuse** will preserve the binding and improve subsequent correct completion. The strongest rival is incorrect initial inference or clue interpretation. Under that account, later reads faithfully reproduce an already defective reasoning history. Repair at first acquisition should outperform repair at reuse.

### Cheapest discriminating measurement

1. **Establish incidence without GPU work.** Blind the four archived arms and their outcomes. Annotate explicit, unconditional house–attribute assertions in textual order. Represent each as a `(house, attribute, value)` triple. Exclude hypotheses, quoted alternatives and assertions inside explicitly conditional branches. Use the gold grid and clues to distinguish first incorrect assertion, first reversal of a previously correct assertion, and repeated verification without reversal. Double-annotate independently and report disagreement. Start with `187175` and the 37 Q9-only caps alongside their paired trajectories, then establish prevalence over all 546 Zebra items without conditioning on termination (`facts.md:14–18`, `question.md:38`).

2. **Locate the decision prospectively.** On separate calibration puzzles, identify the first subsequent explicit use of each correctly established binding from the prefix alone. At the first token distinguishing the correct value from an incompatible one, replay identical prefixes with compressed and exact state. Record the signed correct-minus-incompatible logit difference before sampling. Include successful uses. Choosing positions exclusively because a reversal occurred would bias the comparison.

3. **Intervene.** At that decision, replace only the GDN read output with the exact-state read reconstructed on the identical prefix, retaining compressed stored state and KV. Resume ordinary compressed generation with paired randomness to the original cap. Compare against unchanged generation, the same intervention at first acquisition, and an equal-energy random read correction. Record immediate binding correctness, subsequent reopening, cap and graded accuracy. Use one-item smoke testing, then size the paired experiment from observed runtime within 64 GPU-hours. Preserve the 16K cap (`CHARTER.md:116–123,135–136`, `user_words.md:147`).

4. **Falsification.** Reject the reuse mechanism if reversals are too infrequent to explain meaningful cap damage, or if exact reuse reads restore the binding without reducing subsequent reopening and improving correct completion. Prefer the rival if acquisition repair alone recovers these endpoints. Report paired item-level intervals and retain an inconclusive verdict when they cannot discriminate.

The candidate state quantity, conditional on this test succeeding, is the **signed displacement of the correct-versus-incompatible binding decision caused by compressed reads at reuse**. Its predictive value must beat ordinary readout error on independent histories.

## Idea decision

Stop at measurement. The recorded case establishes a wrong grid, but does not yet establish loss of a previously correct deduction. A width-cost proposal based on that distinction would currently assume its central mechanism. No width swaps or codec changes are warranted (`facts.md:2,17–18`, `gap.md:28–34`).