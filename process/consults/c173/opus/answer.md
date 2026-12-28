1. **Is C acceptable?** I accept check A: my round-1 term, the end-of-thinking hazard on given text, is refuted. C is acceptable as a verdict but not as a goal that follows from "as the uncut model would."
   - **It is close to right answers.** On these items, agreeing with the uncut answer means being right. That is stated in the limits and shown by the rank correlation of .99 to 1.00.
   - **It rewards beating the uncut model.** Only 26 of 100 uncut maths texts end, yet W ends 76. What W gains on maths is a change in behaviour (less overthinking), not faithfulness under memory.
   - **Nearest published work.** The agreement half is the "flip" metric of Dutta et al. 2024 ("Accuracy is not all you need"). The ending half is work on overthinking and early exit of reasoning, such as DEER-style early exit and 2611.40077.

2. **Single units: not affordable.** Two seeds over 200 items give a standard error of about 2.5 points per plan, at .4 GPU-hours each. A single head's effect is well below that. Any per-unit estimator would be fitting noise, so I give none. C can only choose among a few whole plans, which is again a hand-picked menu. Puzzles cannot be kept this way either: W is worse than doing nothing on puzzles (38 against 47).

3. **One quantity from the replays on file: entropy drop at forks.** Fact B suggests W shortens texts because it makes the model commit at the points where it is unsure. Of texts with the right answer on the page, W closes 83 % and nothing-lowered closes 23 %. Define, for each arm:

   σ = mean over tokens with p_uncut(given token) < .5 of (H_uncut − H_cut) − mean over tokens with p_uncut ∈ [.9, .99] of (H_cut − H_uncut)

   - The first term is how much sharper the model is at forks. The second is how much more spread out it is where it was sure.
   - Read the other way round: σ > 0 means sharper at forks while it gets noisier only where it was already sure. That pattern predicts shorter texts.
   - From B, W gives .075 − .083 ≈ −.01. So the difference form may cancel, and the first term alone, σ_fork = E[H_uncut − H_cut | p < .5], is the cleaner single number.
   - Prediction: σ_fork > 0 for W and D, and ≤ 0 for C and for harmful cuts, since they raise entropy everywhere.
   - It needs only the full next-token entropy and the p of the given token per arm and token, both already on file.

4. **Test: zero GPU-hours.** Compute σ_fork for the ten arms on the stored replays.
   - **Kill:** Spearman between σ_fork and the share of free maths texts that close is below .6, or the sign does not separate W and D from C.
   - **Forecast:**
     - Maths Spearman about .7, with W and D positive and C near zero.
     - On puzzles σ_fork will not predict ending. Sharpening there sits on grid and separator tokens, which fits W's wrong grids.
   - Even if it passes, σ explains the effect but does not make a method. Using it per unit needs a weight to put σ and KL in one currency. That weight is a knob, and in effect a "commit more" rule, close to published work on curbing overthinking.

5. **STOP the one-text, bits-only line after the free σ check.**
   - **What is left:**
     - What X can still win on one text at fixed length is small (fact 2).
     - The large gain is a change in behaviour that beats the uncut model, not a memory method.
     - Price learning is closed (D).
     - Any value that can tell W from C uses whole plans and is close to correctness.
   - **If you want to tell the user:** report X as the method, and report the W/σ finding as an analysis, not a contribution.
   - **Ranking of the changes of setting, most likely to give a real method contribution first:**
     1. **(c) Widths that may also go up again.** This follows directly from the diagnosis. Sharpening helps the model commit while thinking but hurts exact copying in the answer. Raising the slow heads for new writes once the answer starts could keep maths and give puzzles back their precision. The trigger is the model's own end-of-thinking token, so no threshold has to be set. No published method raises state widths again.
     2. **(a) Token position as a unit.** KV makes 71 to 95 % of the damage, so this is where the bytes are. Joint per-token KV widths with per-head state widths is new as a combination. However, per-token mixed-precision KV is crowded (ZipCache, MiKV, KVQuant), so our own part would be thin.
     3. **(b) Memory shared between texts.** This makes the byte value of a saved token measurable. But it is mainly scheduling for serving, close to vLLM-style admission control, and does not change much in the method.
     4. **(d) Finish X on a second model with measured peak memory.** By definition this adds no method contribution. It is still the surest way to a finished, honest result and should run alongside whichever of (c) or (a) is chosen.
