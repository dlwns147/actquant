**What changed.** E-0018 (does the knapsack's advantage depend on each prefix's own competitor tokens?) could not be run. The archived data it needs does not exist, so both registered measurements have no data.

**What was run.** Nothing was computed. The executor checked every archive for Qwen3-8B prose hidden states (several text positions per document, for full precision, the knapsack allocation and the `s0le` allocation at 5.155 and 5.762 GiB). The only stored hidden states are from E-0011 (answer-direction error on synthetic prompts). Those cover 201 synthetic classification and retrieval prompts, each with a single answer position and no grouping by document. Without that grouping there are no "donor" positions from the same document to borrow competitors from. The prose files behind C-0065 (top-two logit gap error on 16 gov_report documents) store only summary numbers, not hidden states.

**Result.** Predicted: the own-minus-donor contrast is below zero at both 5.155 and 5.762 GiB. Observed: no data (0 eligible documents, 0 recipients, 0 donors). No GPU time was used.

**Checks.** The known-answer tests were not run, because there was nothing to analyse. The deviation is that the experiment was not executed at all. The ledger had already noted at iteration 34 that E-0018 cannot run as registered.

**Caveats.** The condition this experiment depends on, the knapsack showing lower answer-direction error but higher total error than `s0le` on prose, has never been measured. On synthetic prompts (E-0011, audited) the pattern held at 0 of 2 budgets. Running E-0018 would need a redesign with GPU budget that first saves prose hidden states and first tests that condition. The executor guesses this would take about 1 GPU-hour, but that is an estimate, not a measurement.

_E-0018 executed by claude. Codex audit: FAILED after 1 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._
