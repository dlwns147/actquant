1. **Root cause.** Rounding the state at every write is not small, independent noise. It is a dead zone: any decay or add step smaller than half a rounding step is lost, so the state lags behind the text. The lag points the same way in every head: each head is missing its newest small writes. Downstream, these errors add together coherently instead of cancelling, and the read-out turns them into confident wrong tokens.

Your table shows two regimes, both against a squared, per-head, summed price:
- **Small errors add more than linearly.** At 4 bit, L against T is 2× the heads for 2.4× the FK, and RK/FK is about 2.5 for every 3–4-bit set. Q at 4 bit is about as bad as P at 3 bit (FK 214 against 250), where X says 2×. So 4 bit is far too cheap.
- **Large errors saturate.** At 2 bit, J against Z is 16× in X but −32 against −37 in answers. FK goes K→Z ×1.8 for 2× the heads, and RK/FK falls to about 1.2–1.5. Once a head's content is gone, more noise costs nothing extra, so dear heads at 2 bit are priced far too dear.
- **Layers 0–5 against 18–23.** An early-layer error changes the keys, values and decay gates written into every later recurrent state, and stays there for those states' memory length. A first-order price over 2,048-token replays catches only part of this: X's ratio is 7×, FK's is 30×.

**Measurement that refutes me (under 1 GPU-hour).** Re-run L at 4 bit with stochastic rounding (unbiased, but more variance) on the same 141 texts, in the same batch as L with round-to-nearest. If FK does not drop by at least 2×, or RK/FK stays above 2, the cause is variance, not coherent bias, and this account is wrong.

2. **Method.** When memory is full, lower the unit and width with the smallest *in-context* marginal FK per freed byte. In-context means the extra damage of that move given the current plan, measured, not summed from separate cells.

- **Why groups:** one head is under the bf16 floor (A's 10 over 192 heads may be floor alone), so single cells cannot be measured.
- **Group testing:** each row = current plan + a random 32 one-width-down moves (state heads and KV units together), on one 7k-token text. Pair each row with a plan-only row in the same batch to cancel the floor and the batch spread. A ridge regression of the paired FK on move indicators gives each move's price.
- **Stages:** five memory levels (0.9 → 0.5) along the greedy path, each about 1,000 rows (about 2.3 GPU-h), about 11.5 GPU-h in total. That covers 768 heads × 4 widths and 64 KV units × 2 widths; each move appears about 38 times per stage.
- **Additivity:** the table says prices add only locally. They are super-additive at 3–4 bit (L/T, P≈Q), saturate at 2 bit (K/Z, J≈Z), and early-layer errors compound with horizon. So prices are re-measured at each stage and never added across stages. Plain FK is the score, per the frozen rule; RK comes free from the same rows.

3. **What is new.** Proposed sentence for a reviewer: "Every-write rounding of recurrent state fails by coherent bias, which puts a single head under the noise floor and makes cost a property of the set. So LoopKV's single-cell summed KL cannot be measured for state, and GGA+PW's squared gradient misorders widths both ways (4 bit cheap, 2 bit dear). Only marginals measured on the plan do not."

If stochastic rounding does not cut L's FK, nothing here is new beyond LoopKV with state heads added. What would be new instead is a set whose summed single-cell price ranks it wrongly while its plan-conditioned price ranks it right.

4. **Cheapest decisive test (about 2 GPU-hours, no accuracy).**
- Stochastic-rounding diagnostic: 0.5 GPU-h.
- Take X's final plan at cap .50 and run one group-testing stage on it: about 400 rows, about 1 GPU-h.
- Make a swapped plan at equal bytes by replacing the cut heads that are dearest in context with the cheapest uncut ones.
- Score X against swapped on 141 held-out texts in the same batches: about 0.6 GPU-h.

**Kill if** the plans differ in fewer than 10 % of their bytes, or the swapped FK is less than 15 % below X's.

**My forecast:** 25–35 % lower FK. Layers 0–5 and quarter C stay at 3 bit or more; layers 18–23 and the fastest quarter go to 2 bit.

**Accuracy test.** 160 fresh puzzles, online cuts at caps .50 and .60. Compare the new method with X, PM-KVQ and the best mixed rival, with forecasts frozen before grading.

**Kill if** the new method gains less than 3 points over X at .50, or loses at .60.

**My forecast:** 63 against 58.2 at .50, and +4 at .60.
