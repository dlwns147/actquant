## 1. Case-by-case reading

| Case | At the switch | A continues | B continues |
|---|---|---|---|
| 1 | Complement established, “invalid cases are exactly” one odd card. Final subtraction unseen. | Gets 450 immediately, repeatedly recounts. “Is there any catch?” | Same calculation and doubts, eventually delivers 450. |
| 2 | ½ derived. Scalar versus vector convention open. | Revisits terminology, geometry, derivation and presentation. | Revisits ambiguity, supplies both forms, selects ½. |
| 3 | 97 derived and checked. “Seems correct.” | “Final Answer: 97.” Then checks small factorials again. | Checks wording and arithmetic again, delivers 97. |
| 4 | 16 repeatedly confirmed. “Let's stop overthinking the date.” | Continues inventing date interpretations. | Does likewise until “Okay, I'm ready to answer.” |
| 5 | \(3-\pi/2\) verified numerically and by range. “The calculations align.” | Recycles identities, signs and ranges. | Investigates general formula, then gives principal-range proof. |
| 6 | \(2\sqrt3-4\) recovered after correcting algebra. “The calculation holds.” | Repeats substitution, domain and numerical checks. | Checks division validity and signs, presents substitution proof. |
| 7 | 16 established by calculus and AM-GM. Already at “Final Answer Formulation”. | “Final verification” becomes further substitutions, errors and section 19. | Also finds another AM-GM proof, presents both. |
| 8 | 10 counted and interpretation checked. Alternative count underway. | Confirms “12 - 2 = 10”, recounts, introduces mistakes. | “Let's stick to the case method.” Delivers 10. |
| 9 | 8 derived. Genuine consistency check pending. “Is that enough?” | Gets erroneous 15, repairs it, verifies every term, keeps deriving. | Same erroneous 15, repairs it, delivers pairing proof. |
| 10 | 10 established again by cases. | Invents interpretations, eventually “Let's try a simulation.” | Also searches for a “hidden trick”, then delivers 10. |
| 11 | Zero proved by commutativity and rereading. | Calculates both bills, imagines contrary recollections and rounding issues. | “I might be overthinking.” Rechecks, delivers zero. |
| 12 | 60 checked, including leading zero and parity. | Questions subsets, recounts correctly, then “24. Wait, no.” | Tests alternation and leading zero, delivers 60. |

## 2. Common pattern

- **11/12** explicitly contain the correct answer before switching. Case 1 has essentially all the reasoning needed.
- **12/12** show A obtaining or retaining the correct answer after switching, then reopening the problem.
- **12/12** show B also rechecking. Its median additional length is approximately 5,131 tokens. Cases 1 and 4 take nearly the entire remaining budget.
- Cases 2 and 9 have particularly legitimate outstanding questions. Cases 6 and 9 illustrate how checking itself can introduce errors.

The distinction is principally **eventual commitment**. Even explicit declarations of completion inside thinking do not reliably produce actual termination.

These are outcome-selected rescues, covering eleven distinct questions. They cannot establish how prevalent this mechanism is among all 296 texts. The aggregate completion improvement of 17.3 percentage points exceeds the accuracy improvement of 11.8 points.

## 3. Two rival explanations

Nothing uniquely identifiable must be missing from the recurrent matrices. Full attention provides access to evidence, but access alone does not ensure that evidence appropriately changes the next-action distribution.

**H1 — Stale progress representation.** A retains the problem and solution but inadequately updates the representation that a particular objection has been resolved, sufficient checks have accumulated, and the next phase is presentation. Lost decay preserves earlier uncertainty, while lost writes weaken subsequent confirmation. This fits your measurements particularly well.

**H2 — Distorted termination policy.** Progress is represented adequately, but ongoing quantization systematically favors another reasoning transition over `</think>`, even given equivalent progress. A small probability distortion repeated at many decision points could produce a large length difference.

H1 predicts dependence on accumulated state history. H2 predicts dependence primarily on the precision used during subsequent decisions.

## 4. Cheapest discriminating experiment

Run a **2×2 crossover** on 50 randomly selected prefixes from the 296, without selecting by continuation outcome.

| Recurrent state replayed under | Continue A | Continue B |
|---|---|---|
| A | AA | AB |
| B | BA | BB |

Hold the attention KV cache and convolution buffers identical across arms. Transfer dequantized recurrent matrices without immediately requantizing them. Pair sampling randomness.

First teacher-force identical short passages ending in successful verification. Measure `</think>` log odds and competing recheck probabilities at natural boundaries, immediately and after 16, 64 and 256 tokens. Then measure actual termination and correctness in free generation. Approximately **0.35 GPU-h** for 200 continuations, excluding replay.

- **Kill accumulated-state H1** if AB rapidly resembles BB and BA resembles AA, with negligible donor-state effect even initially.
- **Kill ongoing-policy H2** if BA inherits B’s stopping advantage and AB inherits A’s hesitation for substantial intervals despite reversed precision.
- If both matter, estimate the donor effect’s decay time. Repeat with B’s 106 comparatively protected heads exchanged alone.

A verified-answer text injection is a useful secondary probe, but both hypotheses could respond to it. The crossover is more informative.

## 5. Nearest published work

[TRACE, 2025](https://arxiv.org/abs/2510.07880) identifies **Late Landing**, where models reach the solution and repeatedly verify it. Its thought graphs distinguish over-verification from exploration. This is the closest behavioral match.

[Entropy After `</think>`, 2025](https://arxiv.org/abs/2509.26522) finds that forced-answer accuracy often saturates well before spontaneous termination, directly supporting separation of answer readiness and stopping.

[Quantization Inflates Reasoning, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2059/) finds increased reasoning length and semantic repetition under low-bit quantization, even when answers remain correct.

None establishes the recurrent mechanism here. My leading hypothesis is H1, specifically impaired updating of verification status. The strongest evidence against a simple forgetting account is that A can repeatedly reconstruct the correct answer and explicitly recognize its correctness while remaining unable to finish.