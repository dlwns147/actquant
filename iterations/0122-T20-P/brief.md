**What changed.** The question about shared value errors (C-0136) now has a decisive test design that compares two ways of scoring value settings on complete answers, replacing a ratio measurement that could not decide anything.

**Question.** Four query heads read the same cached value in Qwen3-8B. Could a score that treats the heads independently pick the worse of two equal-memory allocations?

**Result.** Two experiments are queued. The first is a zero-GPU code and manifest check of whether any non-knapsack search actually uses a per-head value score. If none does, the idea is parked. If one does, a second experiment takes two byte-matched pairs of configurations on which the independent and the joint score choose opposite members. It compares them on 400 fresh lookup questions each at 16K tokens, about 12 GPU-hours at most.

**Why we think so.** Reasoning only, plus two papers that give the pieces separately. Nobody we found compares the two scores on complete answers. A reviewer showed our earlier ratio test could not decide, so we dropped it.

**What would prove it wrong.** If both pairs show a joint-choice gain below 3 points at the upper end of the 95 percent interval, the idea is dead. A per-head score absent from the code also parks it.

**Disagreements.** None open. The reviewer's three issues were accepted, with the alignment control kept secondary because it needs new code.

**Next.** Run the zero-GPU check first, then the pair test (up to 12 GPU-hours).

_Written by claude, checked by codex._
