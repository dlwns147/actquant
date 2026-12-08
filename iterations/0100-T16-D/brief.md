**What changed.** The original replay stopped at admission, and a spot check of the archive showed that its late-round comparison could never meet the registered evidence requirement.

**Question.** Can choosing 25 of 50 compression proposals to cover distinct feasible allocations recover more calibration gain than simpler methods using the same number of complete evaluations?

**Result.** E-0031 (half-batch compression-search replay) launched no jobs. One Qwen3-8B trajectory has two productive late rounds at 5.155 gibibytes and one at 5.762 gibibytes, versus five required at each cap. The replacement asks whether coverage beats the strongest rival by at least 10 percentage points of available calibration gain across all ten caps, both overall and late.

**Why we think so.** The engine audit confirms the admission failure. I reproduced the archived minima at all ten caps and counted the rounds that improved them. We don’t know yet whether coverage beats the rivals. The cheapest check is the pooled replay.

**What would prove it wrong.** On a valid replay, a simpler policy matches or beats coverage overall even after the single-round deletion most favorable to coverage.

**Disagreements.** Independent review of the redesign is pending.

**Next.** Run a one-round smoke test, then the pooled replay. The budget is zero graphics processing unit hours and up to two hours of central processing unit job runtime for the full replay after the smoke test.

_Written by codex (owner, no review this stage)._
