**What changed.** The follow-up ideas about where the knapsack's protection comes from are parked, and the parent idea gets one corrected prose test.

**Question.** Does error along the directions that separate a position's likely next tokens favour the knapsack at 5.155 and 5.762 GiB (gibibytes), where the J-search pick looks better under the existing divergence score?

**Result.** One run of about 5 GPU-hours stores hidden states of the 16-bit model, the knapsack and the J-search pick on 4,096-token prose, aligned exactly to the existing evaluator's positions. The idea is promoted only if the knapsack has lower subspace error and higher total error at both budgets. A same-pass readout shows whether top-one next-token choices change.

**Why we think so.** Reasoning only. Archived prose evidence leans against it: the top-two gap error is larger for the knapsack at both budgets.

**What would prove it wrong.** The subspace error being resolved higher for the knapsack at either target budget.

**Disagreements.** None remaining; all five review points were accepted.

**Next.** Queue the run, then analyze. If it survives, test the parked own-versus-borrowed contrast at no GPU cost.

_Written by claude, checked by codex._
