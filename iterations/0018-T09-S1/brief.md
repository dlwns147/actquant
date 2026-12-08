**What changed.** Nothing has been measured yet: the two models' proposals were merged into one zero-GPU archive analysis that can tell "compression fixes FP16's mistakes" apart from "the knapsack keeps FP16's right answers that s0le loses".

**Question.** At the two target memory budgets, 5.155 and 5.762 gibibytes (GiB), is the knapsack allocation's advantage over s0le (the allocation chosen by a prose-fidelity score) partly made of questions the uncompressed 16-bit model (FP16) got wrong?

**Result.** A planned analysis, not a completed result. On stored outputs, take questions only one compressed allocation answered correctly and split them by FP16 correctness. The claim counts as supported only if one task family other than TREC coarse question classification passes at both budgets.

**Why we think so.** The motivation is an earlier observation from the label-renaming comparison at 5.762 GiB: on TREC coarse, the knapsack scored 0.789 accuracy against 0.680 for both FP16 and s0le. A verified paper reports that compression flips individual answers both ways. Everything else is reasoning only.

**What would prove it wrong.** Every eligible family shows the knapsack's share of FP16-wrong wins not above s0le's at one or both budgets.

**Disagreements.** One model wanted a margin-symmetry test to be able to reject the claim. It is now a separate hypothesis that cannot.

**Next.** First, list which aligned three-model outputs exist. Then run the CPU job: 0 GPU-hours, or about 4–8 GPU-hours if an FP16 replay is needed (a guess).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._
