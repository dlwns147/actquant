**What changed.** We now have a test for whether a fixed preference among six answer labels explains the knapsack comparator’s TREC coarse accuracy gain. The mechanism is still unknown.

**Question.** Does compression favor some labels by a constant amount, or does it change which questions the model distinguishes correctly?

**Result.** On the original label map, the knapsack scored 78.9% versus 68.0% for the 16-bit floating-point reference at both 5.155 and 5.762 GiB, with one fixed configuration per arm. We propose learning the preference shifts on half the archived questions and applying them to the other half, then swapping halves. We will also check whether the label scores reproduce the generated answers on the questions responsible for the gain.

**Why we think so.** The accuracies come from the project log. The diagnostic rests on mathematical reasoning: adding a constant to a class pair’s log odds preserves the ordering of questions for that pair. No audited experiment has established the explanation.

**What would prove it wrong.** A held-out accuracy gap clearly outside ±2 percentage points, a material ordering change, or score shifts that vary too much by question would contradict the explanation.

**Disagreements.** The models differed on how to fit offsets, how to normalize question dependence, and when to test fresh questions. The proposed test fits paired scores and reports both normalization scales.

**Next.** Inspect the archived score records at zero GPU cost. Missing scores may require about three L40S GPU-hours. A separate 500-question transfer test would cost about 12 GPU-hours.

_Synthesis by codex, checked by claude._
