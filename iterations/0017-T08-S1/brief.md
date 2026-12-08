**What changed.** We narrowed C-0040 (the hypothesis that a few module precision thresholds cause benchmark damage) to a calibration prediction we can test while holding memory and average precision fixed.

**Question.** Does lowering precision in a particular module produce a sharp increase in wrong answers, and does the same cutoff predict damage on fresh configurations?

**Result.** The proposed test redistributes a fixed collection of bit widths among compatible modules. It learns cutoffs on one inventory and tests them on another at 5.155 and 5.762 GiB. The cutoff must predict wrong answers better than both average precision and a straight-line effect of bit width in the same modules.

**Why we think so.** The design rests on reasoning. An earlier logged question-classification experiment found that the feed-forward placement effect was spread across three projections. An earlier calibration probe also reached 98.8% accuracy at the higher budget, so sparse wrong answers may limit what we can learn.

**What would prove it wrong.** A precise failure to outperform the straight-line control would count against the fitted cutoff at that budget. A change in logits alone would leave the error mechanism unresolved.

**Disagreements.** One model favored changing one group at a time to locate a knee. The other favored redistributing bits to test whether the knee survives at fixed memory.

**Next.** We do not know yet whether the available widths and error rates can distinguish these accounts. Check coverage and simulate paired errors on CPU first. If the design passes, the estimate is 8–24 L40S GPU-hours, subject to a timing run.

_Synthesis by codex, checked by claude._
