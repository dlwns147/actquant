**What changed.** The corrected grid now has paired benchmark scores against the intact knapsack at both primary memory caps, and the ordering remains unresolved at both.

**Question.** Which baseline should set the planning margin for the prospective search trial under the repository memory cap?

**Result.** E-0023 (paired benchmark scoring of the corrected grid and intact knapsack) found that the grid scored 0.33 percentage points lower at 5.155 gibibytes and 0.50 points higher at 5.762 gibibytes. The 97.5% intervals were −2.67 to +2.00 and −1.17 to +2.33 percentage points, respectively. Each comparison used one decoding run per configuration and 100 paired questions per task across six equally weighted tasks.

**Why we think so.** The experiment passed audit, and an independent calculation from the raw outputs reproduced both intervals. All nine apparent first-token discrepancies were ties at the maximum stored logit.

**What would prove it wrong.** A verified replay that changes either interval would overturn the reported panel result. A separate valid interval wholly on one side of zero would resolve the ordering for that comparison.

**Disagreements.** Independent reviewer verdict pending.

**Next.** Carry both orderings into prospective power calculations using the measured paired variability. We do not know yet whether the older outputs support a matched historical comparison. A CPU inventory is the cheapest check if that comparison could change a decision. The planning handoff requires zero GPU-hours.

_Written by codex (owner, no review this stage)._
