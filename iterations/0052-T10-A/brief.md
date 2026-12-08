**What changed.** The idea that the knapsack wins because its compression error avoids the directions that decide the next token is refuted on prose, pending a formal audit of the run.

**Question.** On 4,096-token report documents, is the knapsack's hidden-state error smaller than that of `s0le` (the pick of the search that minimizes prose divergence from the 16-bit model) along each position's answer-versus-competitor directions, at 5.155 and 5.762 gibibytes (GiB)?

**Result.** No, it is larger: +0.53 (95% interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB, on 16 held-out documents. A second set of 16 documents agrees. The knapsack's total error and logit-scale error are also higher at every budget, even where it wins on benchmarks. The follow-up E-0018 had no archived data and is moot.

**Why we think so.** All five preregistered sanity checks of the experiment passed, and both models independently reproduced the numbers. The formal audit record is missing, so the status changes wait on a zero-GPU-hour audit.

**What would prove it wrong.** The same measurement at the 16K benchmark length, or at real answer positions, showing the knapsack's projected error lower at both budgets.

**Disagreements.** None on the verdicts. One model wanted to graveyard the conditional follow-up claim about projected versus logit-scale orderings, and the other wanted it kept open. It is now parked as untested, and the related follow-ups stay parked rather than killed.

**Next.** Audit the finished run (0 GPU-hours), then close this thread.

_Written by claude, checked by codex._
