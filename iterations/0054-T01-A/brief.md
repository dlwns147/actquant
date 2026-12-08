**What changed.** The constant class-preference explanation for the knapsack's TREC coarse gain over the 16-bit reference is parked untested, because its only experiment failed audit and the PI ruled out further fixes.

**Question.** Does one fixed preference vector over the six TREC coarse labels (per budget and label map) explain why the knapsack beats the unquantized reference on this task (C-0024)?

**Result.** E-0002 (held-out class-offset rescoring of 175 archived TREC coarse questions at 5.155 and 5.762 GiB) ran, but its audit failed. The blocker was a reporting error about whether renamed inputs were token-identical. Per the PI directive the experiment counts as failed and its numbers are not used. Read without an audit, the stored outputs point against the constant-offset explanation in every cell: the knapsack stays ahead after the offset correction, and the score shifts depend almost entirely on the question.

**Why we think so.** Reasoning from unaudited data only. Nothing is established.

**What would prove it wrong.** An audited re-analysis in which the offset-corrected residual falls within ±2 accuracy points and the question-dependent share falls to 10% or less.

**Disagreements.** None in this solo stage.

**Next.** Stop this low-priority diagnostic thread. Optionally, the PI could approve a zero-GPU-hour re-audit of the stored original-map outputs, which would turn this into an audited refutation.

_Written by claude, checked by codex._
