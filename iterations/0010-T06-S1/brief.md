**What changed.** Nothing new is measured yet. The test of whether key-cache precision predicts retrieval is now specified so that it cannot retire the idea on the wrong evidence.

**Question.** Among intact configurations at equal memory (5.155 and 5.762 gibibytes, GiB), does the mean bit-width of the attention key cache predict retrieval accuracy better than mean weight bit-width?

**Result.** The proposal is a 0 GPU-hour analysis of stored outputs on json_kv, a task where the model must return the value associated with a queried key in a long JSON object. It first counts how many configurations rank oppositely on key and weight precision. It then compares the two predictors on held-out configurations. The knapsack baseline (an allocation built from per-layer FP16 sensitivities) is excluded from every fit.

**Why we think so.** This is reasoning only. Earlier logged swaps showed a small change in gold-answer log-probability (−6.06 to −6.27) when key bits were swapped. We infer from them that the key effect may be small; they do not settle it.

**What would prove it wrong.** Key-bit slopes that are clearly opposite in sign at the two budgets, with adequate variation. If weight precision predicts better instead, that challenges the comparative prediction but is not the registered falsifier.

**Disagreements.** One model treated a local key-precision change on one configuration as decisive. That test changes memory, so it is kept as a follow-up only.

**Next.** Run the CPU analysis (0 GPU-hours). Then check whether 32K-token outputs exist for the same configurations, to test the 16K-to-32K-token length prediction.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._
