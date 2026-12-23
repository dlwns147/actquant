## A. Best explanation

**Forgetting changes the decision to reopen a solved problem.** My leading hypothesis is that persistent state keeps the model in an analytical mode. Selective forgetting makes it more likely to commit to a conclusion instead of generating another verification, alternative derivation or qualification. These continuations create substantially different future opportunities to close.

Evidence from saved maths generations:

| Arm | Restart markers / 1,000 tokens | Closed |
|---|---:|---:|
| EX | 6.57 | 30.6% |
| T1 | 6.52 | 30.6% |
| L22 | 5.25 | 47.2% |
| S77 | 5.74 | 52.5% |

T1 affects an already imminent exit. L22 may change how often the model reaches one. S77 additionally raises closing propensity broadly, with measurable damage to token prediction.

The strongest rival is **direct state-dependent stopping at otherwise identical decision points**. Earlier termination itself changes the observed restart statistics. E-0191’s same-prefix continuations make this rival serious. The confirmation-counter explanation already failed there.

## B. Cheapest discriminating tests

- **PATH.** On saved generations, identify candidate-answer statements without gold labels. Classify the next paragraph as commitment, renewed checking, alternative reasoning or other. Compare transitions at matched prompt, elapsed time and statement order. Blindly audit examples. Test whether reopening falls *before* closing becomes likely.
- **STATE.** At those same boundaries, replay identical prefixes under EX and L22. Measure the actual sampler’s probability of closing versus restarting. Separate changes in `</think>` from changes in the conditional distribution given continuation.
- **BOTH.** Run short paired continuations from common boundaries, crossing the source of the closing probability with the source of the conditional nonclosing token distribution. This directly separates the two mechanisms at fixed allocation. Measure closing within 512 tokens and reopening.

Step 12 alone cannot identify causal mediation. Each writer determines its own exposure length, and the observed closing position is excluded.

## C. Benchmark-free rule

Predict **the probability of committing to an answer before reopening reasoning**, starting from common, independently selected candidate-answer prefixes on fresh nonbenchmark prompts. Estimate with short free continuations under each measured write law. Track ordinary-token likelihood separately as a damage control.

Freeze extraction, horizon and scoring before evaluation. Require the following retrospective contrasts:

- L22 and S77 above EX, T1 near EX.
- LUa above LP0 and LP1.
- LDf above LDa, LHf losing the HX-specific benefit.
- HX1017 and HG7 above DB7 and W5S.

Compare against native-memory and forced-hazard baselines with prompt-clustered uncertainty. These are falsification checks. Only a preregistered prediction on an unseen plan establishes generalization.

## D. Unsupported claims

The 52% concerns a **log hazard ratio**. Raw survival products do not reproduce nucleus sampling. The 0.3% denominator includes all EX maths texts. The 95% result concerns a different benchmark population. Four gradient decompositions cannot establish opening-content causality. Neither the proposed mechanism nor HX1017’s optimality is established yet.