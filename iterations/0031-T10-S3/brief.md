**What changed.** We separated the question of whether compression preserves likely-token distinctions on prose from the question of whether the particular competing tokens at each prefix matter.

**Question.** Why does the knapsack allocation beat the search-selected allocation on benchmarks at two memory budgets while producing greater aggregate logit error on prose?

**Result.** C-0039 (protection of likely-token distinctions) remains open. E-0011 (the full prose comparison) tests whether knapsack has greater total hidden-state error but less error along directions separating the leading token from its alternatives at both 5.155 and 5.762 gibibytes. If so, E-0018 (matched competitor substitution) tests whether the advantage weakens when another prefix supplies the alternatives.

**Why we think so.** The benchmark and logit orderings are archived observations from one model per allocation per budget. The proposed explanations rest on reasoning. No audited experiment establishes the prose effect.

**What would prove it wrong.** A resolved contrary projected-error ordering at either budget defeats the two-budget claim. If borrowed alternatives give a larger advantage, that contradicts the narrower current-competitor explanation.

**Disagreements.** One model prioritizes exchanging competitors. The other prioritizes measuring how error changes as more tokens enter the comparison. Only the exchange directly tests competitor identity.

**Next.** Recover the archived top-two gap ordering and inspect saved states at zero additional graphics processing unit hours. We do not yet know whether the states needed for substitution are available.

_Synthesis by codex, checked by claude — not approved by the faithfulness check (claude); read with care._
