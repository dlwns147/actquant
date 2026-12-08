**What changed.** Allocation coverage failed its numerical test, and an exploratory check found that memory-cap proximity recovered every archived improvement with half the evaluations.

**Question.** Could we recover the calibration gain from 50 compression proposals by evaluating only 25, using diversity to choose them?

**Result.** In E-0034 (half-batch compression-search replay), allocation coverage recovered 34.95% of the gain overall and 9.15% late, versus 70.34% and 85.96% for ranking by historical scores. Even its most favorable overall comparison after removing one round was 18.71 percentage points behind. Selecting the 25 proposals with the least unused memory below a feasible cap recovered 100% in both slices in an exploratory calculation.

**Why we think so.** The figures were independently reconstructed from one archived trajectory. The formal audit remains failed because the checker treated 520 initial evaluations as independent trajectories. The cap-proximity result was discovered after examining the replay.

**What would prove it wrong.** A separate trajectory where the frozen cap-proximity rule recovers no more gain than uniform selection would falsify the proposed enrichment there.

**Disagreements.** No second-model verdict is available. The engine withheld its verdict even though the raw numbers meet the numerical kill rule.

**Next.** Preregister an independent archive test at zero graphics processing unit hours. Use cap proximity as the control before deciding whether allocation locality warrants a live test. Complete the already approved re-audit separately.

_Written by codex (owner, no review this stage)._
