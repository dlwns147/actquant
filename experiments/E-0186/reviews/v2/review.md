**Keep the four-history pilot, but change the expansion decision.** The pilot can establish whether the directional effect transfers. The more important question for G-80 is whether that effect explains the cost of changing a head’s width. The existing evidence separates those questions sharply.

### What the record changes

- **The fold objection has already been resolved.** `E-0185/results.jsonl:46` reports the matched-energy replay passing at 22:31, before this plan froze. FBX beat FBR by +0.0194 and +0.0141 nats/token in the two strata, with energy discrepancies below 0.7%. Correct the disposition in `E-0186/log.md`. Keeping the independent correction channel for the initial geometry experiment remains reasonable.
- **The strongest counterexample is already available.** `E-0185/results.jsonl:41` shows that even the future-read oracle priced Wc above W+, opposite their measured rescue. Fisher weighting recovered that ordering but failed the broader plan test. A successful three-model oracle experiment would leave this central allocation failure unresolved.
- **The literature supports the question.** [BASS](https://arxiv.org/abs/2610.36617) establishes a distinction between stored-state and output subspaces. [Low-Bit Recurrent States](https://arxiv.org/abs/2609.30950) derives decay-based allocation from observability. Neither establishes that fresh rounding residuals have the proposed directional KL effect. Shared C vectors across heads also do not imply low temporal rank within a head.

### Make the pilot discriminate

Retain X, R, Xw and F. Use the existing `read_error_reduction` measurements to distinguish three outcomes.

| Pilot observation | Next decision |
|---|---|
| X reduces read error and rescues KL substantially more than R | Transfer is plausible. Prioritize explaining the W+/Wc reversal before expanding widths. |
| X reduces read error substantially but KL barely improves | Investigate downstream sensitivity and propagation through the codec. |
| X removes little read error despite concentrated reads | Check whether the common energy cap truncates the oracle projection before attributing failure to the architecture. |

For the last case, compute the **untruncated fixed-rank X projection** on the recorded residuals as an additional descriptive statistic. `code/h186.py:242–250` currently changes both rank and removal budget in Xa. Consequently, Xa succeeding where X fails cannot establish that rank eight was insufficient. This diagnostic requires no extra model forward passes.

The V, overlap and erase diagnostics are worth retaining. Deferring K-perp, symmetric INT4 and the S/P interventions is reasonable for this pilot. A positive overlap alone would still need an intervention before supporting a causal estimator.

The strongest alternative to full expansion is a Qwen experiment measuring actual width-change effects for the W+ and Wc head groups under the deployed codec. That directly targets the discrepancy between read distortion and allocation value identified in `CHARTER.md` and `process/goal_sources.md:115`. I would spend the remaining budget there unless the pilot reveals a specific cross-architecture discrepancy worth resolving.

```text
next: change the step: retain the smoke and four-history pilot, add uncapped rank-eight read-error diagnostics, and reconsider expansion against the W+/Wc allocation failure.
why: E-0185/results.jsonl:38,41,46 establishes directional rescue, rejects all five allocation prices, and resolves the matched-energy fold objection.
test: Compute uncapped rank-eight read-error reduction from existing pilot tensors, zero additional model forwards. If the cap explains failure, revise the intervention. If read rescue survives but KL does not, investigate downstream sensitivity. If both transfer, prioritize deployed-codec width-change measurements.
blocker: results/prereg.md and code/h186.py:242–250 cannot distinguish insufficient rank from insufficient removal energy using Xa versus X. No blocker to the primary matched-energy pilot.
```