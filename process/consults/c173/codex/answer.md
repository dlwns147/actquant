1. **C is acceptable as a validation objective, with a qualification.** If the goal is to finish within budget while reproducing the uncut model’s answer, the natural value is
   \[
   V(a)=P(T_a\le H_a,\ A_a=A_0).
   \]
   This uses no correctness labels. Its nearest precedent is sequence-level knowledge distillation (Kim and Rush, 2016), with a resource constraint and exact agreement as utility. But the reference must exist independently of whether the uncut model finishes under the tested budget. With references for only 26 maths items, C cannot establish that the other 74 benefit. Its excellent correlation is partly guaranteed by selection. I withdraw my round-one proposal to credit unmatched new completions fully.

2. **I see no defensible single-unit estimator at this cost.** The relevant quantity is the paired difference in expected \(V\) between lowering a unit now and deferring it, following X thereafter under the same budget, divided by bytes freed. Estimate it by averaging paired free continuations with common random seeds. Even testing one moment for 768 state heads at .4 GPU-hours per plan costs about 307 GPU-hours before KV or replication. Random subsets could estimate average effects under a distribution of other cuts, but those need not transfer to the queue’s selected combinations. D makes this distinction consequential. Nothing yet establishes that the 162-head effect decomposes or that its puzzle damage is predictable.

3. **One remaining replay diagnostic.** My hypothesis is that W increases commitment at genuine branch points. Test the signed change in the leading token’s margin against all alternatives combined:
   \[
   S_a=\operatorname{mean}_{t:\,p^{\max}_{0,t}<.5}
   \left[\operatorname{logit}p^{\max}_{a,t}
   -\operatorname{logit}p^{\max}_{0,t}\right].
   \]
   Average within text first. The threshold follows B. This measures whether an uncertain choice becomes more decisive, even if the winning token changes. Predict \(S_D>S_W>S_C\) on maths. The sure-token entropy increase suggests simultaneous damage to precise copying. The stored summaries cannot identify whether the winner means proceeding, reconsidering or emitting an incorrect grid entry. Consequently this is a falsifiable predictor, not yet a causal explanation.

4. **Spend zero new GPU-hours.** Freeze that formula and rank the ten existing arms against free completion rates separately on each task. Kill the diagnostic if Spearman correlation is below .7 on either task or W fails to exceed C on maths. Forecast .6 maths, .2 puzzles. Even success establishes plan discrimination only.

5. **STOP the present method search.** My ranking for a new contribution is:

   1. **(b) Shared memory.** Shortening one text frees capacity for another. The benefit becomes measurable through other texts’ avoided cuts, even when the shortened text itself had ample memory.
   2. **(c) Widths may rise.** Separate damage inherited from earlier rounding from damage to future writes. Raising precision cannot recover erased assignments, which makes the distinction experimentally important.
   3. **(a) Token position.** Opens the dominant KV expenditure, but needs evidence that state precision changes which cached positions matter to distinguish it from existing KV allocation.
   4. **(d) Finish X.** Strongest immediate publication fallback, lowest chance of a new method by definition.

   I would finish X now and reserve (b) for the user’s later stage.