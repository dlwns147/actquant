1. **The rule.** Only part of it can be derived from label-free measurements.

   - **Derivable part.** At every 128-token block, solve one knapsack over all units, state and KV together. Minimise Σ_u d_u(w_u; H) subject to Σ_u bytes_u(w_u) ≤ cap. Here d_u is X's damage on closed-loop replays, measured over the horizon H of the current phase.
     - During thinking, H is the token budget.
     - After `</think>`, H is the answer budget: the median answer length of the model's own unlabelled texts.
     - So the rise falls out of the same queue. When H shrinks at `</think>`, KV growth stops being the main buyer of bytes. The queue re-solves and raises the units with the most damage per byte for the answer, paid by the least.
     - Moment: the first block boundary, which is engineering granularity, not a tuned value.
     - Target width: whatever the knapsack can afford, set by the answer-horizon prices. I expect 4 to 6, not a hand-set 6.
   - **Not derivable: which heads go to 2 bit early, and from when.** No label-free number forecasts which cut shortens a text, as you already established.
   - **Simplest rule with nothing chosen by labels: "anticipated end state."** At token 0, run X's queue to the cap at maximum length. Every state head that X ends at 2 bit goes there at once, fast and slow heads alike. KV is left to the normal queue.
   - **Why a hard reviewer should accept it:**
     - State bytes are fixed, so a state head's final width is known at token 0. KV's final width depends on length, so it is not. The state/KV split comes from bytes, not from a choice.
     - The rule has zero free parameters.
     - The calibration result that fast heads gained too (+14 | +11) means dropping the slow-head filter loses little.
     - The rule changes no end state, only timing.

2. **Why 2 bit shortens and 3 bit mostly does not.**
   - **Most likely cause:** the codec itself shrinks old content.
     - Losing 4.7 % per write gives an effective half-life of about 14 tokens (ln 2 / 0.048).
     - At 3 bit, 0.14 % per write gives about 500 tokens.
     - The 30× jump in loss matches the jump in behaviour.
     - So the slow heads can no longer carry the long-range "still checking" state that keeps re-verification loops going.
   - **Checks on existing runs:**
     - **State:** per head, regress Ŝ_t on Ŝ_{t−k} and split the error into shrink (the component along S) and orthogonal noise. Compare XW and XF3.
     - **Tokens:** compare re-check phrases and repeated 8-grams in X's unended maths texts against XW's. Then test whether the hazard of reaching `</think>` follows the measured effective half-life.
     - **Codec:** run 2 bit with dither off, an existing codec option. If it shrinks equally and shortens equally, the cause is shrink, not dither noise.
   - **Is it "faster forgetting" (2611.40077)?** Probably mostly yes. It would be shown **not** to be if a gate-shrink of 0.953 on the same heads at 3 bit fails to shorten texts, or if the gain lasts under a 2-bit write correction that keeps the loss below 1 %.

3. **Two rivals that could still take the method away** (8K, cap .60):
   - **(a) Published forgetting.** Stronger decay on the slow heads at 3 to 4 bit, raised back at `</think>`. Forecast: 87 (88 | 86). This is the real threat. If it matches XR, the method reduces to "2 bit is a forgetting gate."
   - **(b) Budget forcing on X.** Force `</think>` at the token where memory would run out, then answer with full widths. Forecast: 80 (68 | 89). This keeps puzzles but leaves maths short.

4. **Next experiment:** the label-free rule from part 1, called XA. All heads in X's end state at 2 bit from token 1, rise set by the answer-horizon queue. 8K, caps .60 and .50, 400 texts each, about 3 to 4 GPU-hours.
   - **Kill number:** XA at .60 below 85, i.e. XR minus 5 (the CI half-width of XR minus the best fixed width). Kill also if XA is not at least 5 above XF3 (77.2).
   - **Forecast:**
     - .60: 88 (90 | 86)
     - .50: 85 (89 | 82)
   - Rival 3(a) runs next, at equal cost.

5. **The claim, if XA succeeds.** Under one fixed memory, a fixed-size recurrent state should be put at its end-state width from the first token, and widths should be re-solved per phase in the same queue as the KV. Doing so turns the 2-bit codec's per-write loss into a label-free brake on runaway thinking, and restores precision for the answer, raising 8K right answers from 66.5 to about 88 with no hand-chosen heads, moment or width.
