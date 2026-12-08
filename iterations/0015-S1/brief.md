**What changed.** We now have a test for whether the historical advantage survives a change in benchmark composition, alongside two independent tests of why the winning configuration might answer more accurately.

**Question.** The knapsack, a sensitivity-based baseline allocator, outscored the project’s search-selected configuration at memory limits of 5.155 and 5.762 GiB. Do those wins survive a byte recount and a change from eight benchmark families to six tasks?

**Plan.** Re-score the same archived answers under both panels. At each target, measure the change in score difference and its paired 95% interval. Separately, use synthetic prompts to test whether the historical winner has less compression error along answer-separating directions or gives more consistent answers when demonstrations are shuffled.

**Why we think so.** The historical scores motivate the tests. The proposed mechanisms and runtime estimates are reasoning only. We do not yet know which mechanism predicts correctness when the two disagree.

**What would prove it wrong.** A target sign flip with an interval excluding zero for the panel change falsifies sign preservation there. A winning configuration that exceeds its byte limit loses its equal-budget interpretation.

**Disagreements.** The models differ on whether to prioritize the byte recount or score decomposition, and on how large a synthetic pilot is worthwhile.

**Next.** Run both archive checks at zero GPU-hours. Time one synthetic prompt, then run a classification-inclusive pilot. The shared pilot estimate is 2–4 GPU-hours, rising to 4–8 for the larger design.

_Synthesis by codex, checked by claude._
