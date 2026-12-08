**What changed.** The shuffle-stability hypothesis now has three rival explanations to rule out (fidelity to the 16-bit model, repeated wrong answers, document position), plus a plan to test them mostly from the running experiment's outputs.

**Question.** Does a compressed configuration's answer agreement across order shuffles (C-0042) predict the benchmark ranking, and why?

**Result.** No new GPU probe for now. First, read the locked protocol and output schema of E-0012 (the running experiment on C-0042). Then split its agreement into correct-answer repeats, wrong-answer repeats, different answers and invalid outputs. Also adjust for matching the 16-bit model and check gold-document position. Proposed follow-ups, run only if E-0012 does not falsify C-0042: a rerun of archived verdict items, compared within correctness strata (about 14 GPU-hours), and a rank test over a uniform configuration pool against J (up to 64 GPU-hours).

**Why we think so.** Reasoning only. One cited paper (Lu et al.) shows that demonstration order changes few-shot accuracy, without compression.

**What would prove it wrong.** C-0042 fails if knapsack-versus-s0le agreement is ordered opposite to the archived verdict at two or more of the four budgets, or if every arm's agreement exceeds 0.98. A gap that vanishes after adjusting for 16-bit matching would bear only on why agreement differs, not on that ranking decision.

**Disagreements.** One model wanted a new four-budget probe now; the other said E-0012 already covers it. Reading E-0012's protocol settles it at no GPU cost.

**Next.** CPU analysis after E-0012 finishes (0 GPU-hours).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._
