**What changed.** An audited census showed that uniform sampling of layer assignments almost never reaches precision counts as rare as those used by corrected grid and the existing search pick.

**Question.** How often does uniform placement reach those precision counts within 0.05 gibibytes of each memory cap?

**Result.** In E-0030 (precision-profile rarity census), none of 4,096 draws per cap reached a profile as rare as either reference at 5.155 or 5.762 gibibytes. Each 95% upper bound was 0.094%, below the registered 10% cutoff. C-0094 (what limits fixed-cost joint compression search) stays open.

**Why we think so.** The audit passed and a read-only replay reproduced the counts. At 5.762 gibibytes, only three draws used as much memory as corrected grid. We do not know yet whether changing the proposal distribution improves answers at matched memory. The scheduler charged 0.753 graphics processing unit hours for the central processing unit computation, exceeding the registered zero graphics processing unit budget.

**What would prove it wrong.** An independently verified implementation of the same sampling law that places either primary reference at or above 10% with adequate precision would overturn the two-reference rarity conclusion.

**Disagreements.** The independent analysis agrees with the audit on the rarity decision. There is no second interpretation in this stage yet.

**Next.** Check a tighter byte band and inventory matched archive candidates in up to one central processing unit hour before designing a fresh task test.

_Written by codex (owner, no review this stage)._
