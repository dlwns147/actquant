**What changed.** Nothing about the science moved: the planned redundancy test could not be run, because its two compressed models do not fit in the memory budget as specified.

**Question.** When the correct record appears twice in a 16K-token prompt instead of once, does the ranking of a cache-compressed versus a weight-compressed Qwen3-8B (both at 5.155 GiB) flip?

**Result.** No experimental result exists. With every weight at 3 bits the models already use 5.29–5.57 GiB, above the 5.155 GiB cap, so the arms cannot be built. The executor's fix is to start from 2-bit weights and upgrade some layers to 3 bits. That fix was only estimated by hand and not run through the memory calculator.

**Why we think so.** The memory table comes from the executor's own calculation and was not saved to a file, so it is reasoning plus a failed run, not an audited experiment. The failure itself is confirmed by the job log.

**What would prove it wrong.** A saved memory calculation showing an all-3-bit model at or under 5.155 GiB.

**Disagreements.** None; this is a single-model stage and the other model has not reviewed it yet.

**Next.** Redesign the arms. Add a cheap 30-item pilot (under 1 GPU-hour) that confirms both models answer between 15% and 85% of items correctly before the full run of about 6.5 GPU-hours. We do not know yet whether 2-to-3-bit weights can do this task at all, and the pilot is how we find out.

_Written by claude (owner, no review this stage)._
