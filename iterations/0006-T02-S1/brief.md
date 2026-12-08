**What changed.** Nothing has been measured yet. We now have one frozen diagnostic that can tell apart three explanations of why the compressed model beats full precision on TREC coarse question classification.

**Question.** On 175 archived TREC coarse questions, the knapsack configuration scores 0.789 accuracy against 0.680 for the 16-bit full-precision model (FP16). Does it rank questions within each pair of classes better, or does it only shift label preferences?

**Result.** The plan is to score all six class labels for every question under four label renamings and three model configurations, all on L40S GPUs. The configurations are FP16, the knapsack, and the prose-search pick (a second compressed configuration whose accuracy matched FP16). From those scores we compute:
- the change in area under the receiver operating characteristic curve (AUROC) for each class pair;
- the comparisons that were corrected and spoiled;
- how strongly score changes vary from question to question.

Three FP16 passes set the noise floor.

**Why we think so.** Reasoning only. A constant preference shift cannot change ranking, so the ranking measurement separates the explanations.

**What would prove it wrong.** If the average ranking change lies within ±0.02, ranking did not improve on average for these 175 questions and four maps. Small or pair-specific gains would still be possible.

**Disagreements.** The two models disagreed on whether one run can separate the two preference-shift explanations. The design measures this directly.

**Next.** Archive check (0 GPU-hours), then at most 10 L40S GPU-hours.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._
