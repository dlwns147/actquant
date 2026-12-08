**What changed.** We identified a comparison that can explain why a compression allocation preserves likely answers if the running experiment confirms that it does.

**Question.** Does the knapsack allocation preserve the distinction between the next tokens competing at this particular position, or does its advantage carry over to other positions with the same likely answer?

**Result.** E-0011 (the running prose projection experiment) tests whether the knapsack has more total hidden-state error than the existing search pick but less error in answer-separating directions at both 5.155 and 5.762 GiB. The follow-up keeps each error fixed and substitutes competitors from another position in the same document with the same reference answer.

**Why we think so.** This is reasoning only. We do not know the outcome or whether the necessary states were saved. No literature search was performed, and the literature gap check is outstanding.

**What would prove it wrong.** A worse projected-error ordering at either budget would falsify the original prediction. A reliably larger advantage with substituted competitors would count against the narrower explanation.

**Disagreements.** The models differed over repeating the measurement and over orthogonal projection energy versus squared logit-gap error. We chose orthogonal projection for C-0039 (error energy in the spanned subspace) because it measures the quantity named in the claim. Gap error remains a control.

**Next.** Inspect the saved artifacts. If the reversal holds and paired states are recoverable, run the matched comparison on CPUs at zero additional GPU-hours.

_Synthesis by codex, checked by claude — not approved by the faithfulness check (claude); read with care._
