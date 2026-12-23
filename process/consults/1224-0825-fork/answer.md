### 1. What step 13 tells us

My working explanation is that **forgetting weakens the tendency to keep checking after an answer is available**. The model still starts another check, but it becomes more willing to finish during or after that check.

The identical prefix rules out reaching a first answer sooner as the whole explanation. The small change in reopening frequency rules out simply skipping verification as the main explanation. The first 128 tokens show that the effect can appear quickly. T1 argues against a single dominant head, and the permutations argue against total forgetting alone.

One distinction remains open. L22 might directly raise the probability of closing at an existing opportunity, or it might change the subsequent reasoning so that more such opportunities arise. The forced-text results support a direct effect but leave room for both. We also do not yet know whether the decisive forgetting happened before or after the first answer.

### 2. Cheapest next causal experiment

**Switch the forgetting law at the first-answer cut, keeping the same 22 heads and loss rates.** Reuse the existing exact→exact and L22→L22 runs. Add only exact→L22 and L22→exact, carrying the recurrent state across the switch without resetting it. Use the same prefixes and paired sampling seeds. Measure closing by 128 and 1,024 tokens, including closes following reopening.

- **An accumulated brake from earlier thinking** predicts that L22→exact retains most of the early gain, while exact→L22 starts near exact.
- **Ongoing forgetting during verification** predicts the reverse, possibly with a delay while exact→L22 sheds old content.
- **Both contribute** if each switched arm retains part of the gain. If neither does, sustained forgetting across both periods may be necessary.

This experiment locates when forgetting matters. It cannot by itself separate a direct closing effect from changes in generated reasoning.

### 3. A predictive rule

Rank heads by **how much their actual low-bit readout error pushes the model toward closing**. On random exact-model texts, multiply each head’s readout change by the gradient of log closing probability with respect to that readout, taking the dot product. Weight by exact closing probability so that tiny probabilities with large relative changes do not dominate. Average over prefixes still thinking and sum across heads.

Freeze the rule before seeing new outcomes. At equal memory cost, construct an unseen plan where this score and the slowest-head rule disagree most. Register both predicted rankings, then compare finishing on fresh paired prompts without scoring answers. Include a matched permutation as a control.

The permutation overpredictions are the strongest warning. If the score again predicts gains there that fail to appear, I would reject the additive rule as sufficient, even if it picks the winner.