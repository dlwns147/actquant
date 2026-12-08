**What changed.** The proposed test now checks whether task-specific allocation gains persist on held-out questions.

**Question.** Does one memory-feasible allocation have to give up gains that different allocations can deliver on individual tasks?

**Result.** C-0096 (task-specific allocation gains transfer) predicts that the task-specific choices will beat the common choice by at least two percentage points on the six-task average at 5.762 gibibytes. Both choices come from the same 20 allocations and use the same first half of the questions. The second half judges them, with intact knapsack providing a separate reference.

**Why we think so.** Earlier comparisons recorded different winners on different tasks. That observation motivates the proposal. We do not know yet whether the gains transfer in this pool. The cheapest check uses the complete first panel from E-0022 (the running uniform-allocation trial).

**What would prove it wrong.** A valid upper confidence bound below two percentage points would rule out a practical advantage for the locked task-specific choices at the primary cap.

**Disagreements.** Both models favored held-out scoring. One proposed repeated splits, a permutation comparison and a separate calibration ranking test. The final design uses one fixed split and leaves calibration repeatability open.

**Next.** Run the diagnostic after the uniform trial delivers audited results. It uses zero additional graphics processing unit hours and up to two central processing unit hours.

_Written by codex, checked by claude._
