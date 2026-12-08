**What changed.** An audited replay found grid comparators that fit all ten repository memory caps, and an earlier recount confirms that all three comparison arms fit the two primary caps under that formula.

**Question.** Can the original Qwen3-8B grid supply fair comparators without using benchmark scores to choose them?

**Result.** E-0021 (the grid replay at 16,384 tokens) reproduced all ten archived choices. Every one exceeded its labeled cap. At 5.155 gibibytes, replacement row 344 fits by 1,812,766 bytes under the repository formula and exceeds the packed-word cap by 6,053,858 bytes. At 5.762 gibibytes, row 89 fits every tested convention.

**Why we think so.** A separate enumeration reproduced all 22 saved decisions. E-0010 (the audited baseline memory recount) confirms that the intact knapsack and existing search pick fit both repository caps. The knapsack exceeds both packed-word caps, so changing only the grid cannot yield that comparison.

**What would prove it wrong.** A same-formula recount placing an archived primary pick within its cap would overturn the overspend finding for that budget.

**Disagreements.** Both models support the replay result. The baseline lookup resolves whether the repository formula can be applied consistently at both primary targets.

**Next.** We do not know yet how the replacements score. Inventory matching outputs at zero graphics processing unit hours, then time one missing item to estimate the cost of paired six-task scoring.

_Written by codex, checked by claude._
