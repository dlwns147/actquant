1. **Price the memory at the predicted end of the text, and revise that prediction as the text runs.** Let \(T\) be the final length of an unlabelled generation, \(L\) the generation limit, and \(s_t\) the model’s native thinking/answer state. Use
   \[
   H_t=\min(L,\lceil E[T\mid T>t,s_t]\rceil).
   \]
   Estimate this from unlabelled generation traces, counting censored runs at their limit. For each adjacent width cut \(e\), queue
   \[
   p_e(t)=\frac{D_e^X}{B_e(H_t)},
   \]
   where \(D_e^X\) is X’s replay damage and \(B_e\) the bytes saved at that length. State bytes are constant, KV bytes grow with \(H_t\). Rebuild from maximum state widths and current KV widths, respecting adjacent cuts, until projected memory fits. Apply the resulting state widths immediately. Defer KV cuts until actually needed, paying for promotions before making them. Recompute every token.

   Thus cheap heads reach 2 early when projected KV demand warrants it. A fall in predicted remaining length releases state precision according to the same queue. No half-life threshold, selected heads, promotion width or delay. The native delimiter supplies information about remaining demand.

   **The limitation is real.** Nothing measured derives the benefit of early rounding from X’s damage. This is a prospective allocation hypothesis. Even the expectation estimator may project too short a horizon to reproduce XW. A reviewer should accept the rule as independently testable, with no claim of optimality.

2. **Most likely, repeated 2-bit rounding attenuates old state enough to interrupt persistent reasoning patterns.** A retention factor of .953 gives roughly 14 writes to halve old content, against 495 at .9986, before native decay. Dither is confounded with this difference.

   On identical prefixes, decompose each rounding residual into its projection along surviving old state and the orthogonal remainder. Propagate both through subsequent updates and measure their first-order contributions to logits for repeated reasoning spans, closing tokens and answer punctuation. Check against actual 2/3-bit logit differences. If attenuation accounts for the change, concede the shortening mechanism to faster forgetting. If orthogonal errors dominate reproducibly, that explanation is insufficient. Either way, promotion cannot recover erased information. XR suggests that preventing *new* answer-time errors matters substantially.

3. **Strongest simple rivals**, forecasts at .60, total (maths | puzzles):

   - All heads X ends at 2 there immediately, no restoration: **78 (91 | 67)**.
   - Same early cut, restore all to 6 at the delimiter with X paying: **89 (91 | 87)**.

   The second could eliminate the need for adaptive pricing.

4. **Run the proposed rule against rival two**, paired on 400 whole generations each, 2–4 GPU-hours. Freeze the estimator using existing unlabelled traces. Log widths, predicted lengths, actual bytes and closing times. Forecast **86 (86 | 86)**. Kill the adaptive contribution if its paired accuracy advantage is **≤0 points**. Require a positive lower confidence bound before claiming superiority. I expect this test to kill it.

5. **If it succeeds:** “Under a growing KV budget, recurrent precision changes both generation length and the accuracy of subsequent answer writes. Repricing both memories against predicted final length permits early compression and selective restoration, outperforming fixed-width and fixed-switch policies without correctness labels or additional forgetting.”