1. **Yes, for a fixed continuation.** X already buys nearly all the available length at .60. At .50 there is some room, but even much better prediction of damage on random plans fails under selection. I would stop improving the queue price. The remaining opportunity is that two plans ending at the same widths can produce radically different demands for memory along the way.

2. **The queue treats future memory demand as independent of its own decisions.** Cutting a state head saves its bytes once, but changing the continuation saves or costs KV bytes at every subsequent token. A state cut can therefore prevent future KV cuts, including cuts much more damaging than itself. None of the listed methods prices this effect.

   My hypothesis is that repeated rounding selectively destroys small updates to persistent associations. A large old entry survives while successive corrections smaller than half a quantisation interval disappear. In maths this may suppress the retrieval of competing earlier solution paths that trigger reconsideration. In puzzles it may suppress corrections to individual assignments while preserving the broad solution pattern. Both produce earlier commitment. The comma errors suggest a second possibility, general disruption of precise next-token prediction.

   Replay identical prefixes. For each affected head measure the signed read error \(q_t^\top(S_t^W-S_t^X)\), separating writes lost to rounding from errors already present before each write by propagating their contributions through the recurrence. Patch these reads back individually. Test whether restoration raises the log odds of reopening a previous calculation versus proceeding to the answer, and restores probability to the previously established grid entries and delimiters. Compare against equally large read errors in fast heads. If restoration changes neither preference, or the effect comes mainly from the initial conversion, reject my mechanism.

3. **Price the continuation induced by a cut.** Start with two available schedules, X and the early cut of XW. Learn when to exercise the early cut from existing paired generations, without correctness labels.

   For schedule \(a\), let \(T_a\) be natural completion time and \(H_a\) the earlier of the token limit and memory exhaustion. Define \(C_a=1[T_a\le H_a]\). Let \(D\) indicate different final answer strings after whitespace normalisation when both close. Choose W when

   \[
   E[C_W-C_X-C_WC_XD\mid z,B]>0.
   \]

   Fit the conditional mean directly by ridge regression with cross-validated regularisation. \(B\) is the byte budget. \(z\) contains prompt length, per-head read perturbations from a shadow early conversion on the prompt suffix, and the resulting next-token logit differences. No task identity. Cross-fit by problem across all budgets.

   This values one additional completion at one unit and charges one potentially lost existing answer at one unit. It is an optimistic estimate of the value of new completions and pessimistic about changed answers. Neither coefficient needs tuning. The distinction from XW is that shortening an already finishable text earns nothing. Puzzle preservation depends on predicting disagreement before committing to the cut. That is the central empirical risk.

4. **First test the decision itself.** Reuse paired X/XW traces, extracting prompt features in a short replay. Score held-out decisions by selecting the corresponding stored continuation. This needs no fresh generation, provided paired traces and prompt states or reproducible prompts remain available. Compare with a prompt-length-only predictor and the best constant schedule. Use correctness only after freezing decisions.

   Kill if at 8K .50 it fails to beat XW by **3 total points** or loses more than **3 puzzle points** against X at either budget. Forecast, maths/puzzles respectively, **86/73 at .50, 85/87 at .60**. The .50 forecast is only 79% overall, **below my kill threshold**. I would expect the first version to fail there. The decisive question is whether read features predict *within-task* gains beyond simply separating maths from puzzles.

5. I would run this test before changing the setting. If it fails, the smallest extension is to permit a short reversible state trial before committing the bytes, charging its temporary storage to the same budget. That exposes actual changes in continuation behaviour which prompt reads may not predict.