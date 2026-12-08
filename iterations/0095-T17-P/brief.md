**What changed.** The gate review expanded the passage-order proposal into a long-context test with a direct check on the copying and question-answering failures it aims to predict.

**Question.** Can judgments about the original order of ordinary passages help select a compressed model under a hard memory cap?

**Result.** Ask the model about both passage orders and exchange the answer labels. Compare that score with the existing prose-divergence metric on up to 25 eligible archived configurations. The longer prompts put distractors between the passages and the question so the model must retain the evidence.

**Why we think so.** Verified papers show that sentence order is a usable learning and prediction task. The link to compression quality is reasoning only. Earlier project results show that a related continuation score ranked configurations poorly, so the test explicitly checks for that failure pattern.

**What would prove it wrong.** Reject the proposal if the archival data rule out a five-percentage-point gain in correctly ordered configuration pairs, or if the score reliably ranks the copying and question-answering tasks worse than the existing metric.

**Disagreements.** The review proposed rejecting any compressed model score above the 16-bit reference. The final design requires a concurrent downstream loss before treating that pattern as a failure.

**Next.** Run the readability and timing check, then the complete archival test within 16 graphics-processing-unit hours. We do not know yet whether a successful result would transfer to fresh configurations.

_Written by codex, checked by claude._
