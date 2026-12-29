## Answer

**1. Is the choice of which unit goes down, and when, at its ceiling? Yes, at both settled caps, within one condition named below.**

Under the user's rules, accuracy splits into two factors: accuracy ≈ p_right·F_arm(T_wall).
- p_right is the share of finished texts that are right. It is .95 to 1.00 in every arm (facts, RESULTS).
- T_wall is the token at which memory is full with every unit at its lowest width. It is set only by bytes: (cap − 5.75 MB of 2-bit state − 4.2 MB exact window) / (.59 MB per 128 tokens of 2-bit KV).
- F_arm(T) is the share of texts that end before token T.

An order of cuts can change only F, through how long its damage makes the texts. Fact 5 bounds that: a nearly uncut arm (.80) counted at the tight cap's reach beats X by only +1.5 / +3.2 / −3.2 (N4 / N8 / N16), and no interval lies above 0. At .60 on counters, X equals the uncut model (70.6 each).

Three accounts compete:
- **(a) A better price would gain.** It predicts that per-text or reshaped prices help. Per-text prices save 1 to 8 % of forecast damage, delayed pricing .2 to 1.2 %, change of base 0 to 1.5 %. Dead.
- **(b) A better search would gain.** It predicts a gap between greedy and the exact optimum. Greedy is within 1 % of exact and cross terms are about 0. Dead.
- **(c) The wall decides.** It predicts that every order ends at the same token and that the loss is exactly the texts still running there. Both are measured (facts 5; "texts that end are 95 to 100 % right").

(c) is best supported. The bound does not depend on the order, so the untested "lowered state base" cannot change it.

**The condition: the bound is written in ledger bytes.** Peak memory has never been measured.
- The cap charges a full 128-token window. KIVI holds only T mod 128 exact tokens, on average about half of the 4.2 MB.
- A cut re-encodes stored data. If that needs a temporary copy, X's real peak exceeds the ledger while static rivals have no such peak.

Either error moves T_wall, and moves it differently in each arm. So this is the one open error in the score. It does not change the ranking of cuts. It changes the position of the wall and whether the arms are equal in memory.

**2. What follows**

*Cheapest test: measured peak, before anything else.*
- Run X, N (PM-KVQ on 8-bit + PW) and G on the packed engine at N4, cap .50, 20 items.
- Record the cache's peak allocated bytes (weights subtracted) at every cut and at the stopping token, against the ledger.
- Cost: under 1 GPU-h.
- It kills the ledger (and the ceiling verdict as stated) if, in any arm, measured peak minus ledger is more than one 2-bit KV block (.59 MB), or differs between arms by more than that.
- Forecast: unknown, measure it. MetaKV (2609.07966) reports peak violations when admission relies on predicted memory. The PM-KVQ abstract states memory only as "the same memory budget" and says nothing about converting stored KV in place.

*What could still improve the method.* Within the limits, no change to the decision rule can gain more than about 3 points, by the bound above. The only lever left is the bytes of the lowest setting. What 1 MB off that floor buys is the slope of X from .50 to .60:

| Length | Full memory | .10 of it | X gain .50 → .60 | Slope |
|---|---|---|---|---|
| 4K | 54.3 MB | 5.4 MB | 11.0 points | ≈2.0 points/MB |
| 8K | 89.8 MB | 9.0 MB | 8.3 points | ≈0.9 points/MB |
| 16K | 160.8 MB | 16.1 MB | 3.0 points | ≈0.2 points/MB |

Full memory here is 14.6 MB state + 1.11 MB per 128 tokens of 4-bit KV + 4.2 MB window. The slopes are averages, not marginal values.

The floor's items, and why each is closed:
- **Exact window, 4.2 MB** (about 900 tokens of 2-bit KV). Fixed by the user at most 128 tokens.
- **fp8 write queue, about 2,048 of the 2,112 B** a 2-bit head spends on queue and scales: 8 writes × 256 B, which I derived; the records do not split the 2,112 B. That is 1.57 MB over 768 heads. The user fixed it as "the published fp8 write queue", and shortening it (V) lost −5.0 / −8.2 at 8K / 16K.
- **KV code.** "ONE KV code in all arms."

So no floor change can be recommended inside the limits. Changing any of them is the user's decision, and each would need its damage measured against the slope above.

*Order of work:* measured peak, then Qwen3.5-9B, then any method change.
- Measured peak comes first because CHARTER 1.1 / D1 make it the acceptance unit and because the wall is a statement about bytes.
- 9B comes second. G-1 asks for "one procedure… for every model". It needs only the 32-text prices and one cap (N8 .50), and it tests generality rather than improving the method.

**3. Against the record**
- **Forgetting.** `question.md` says "no added forgetting". The later quotes allow it if it helps long-output tasks in general, with its trade-off weighed (12-29 15:2x). The quote holds over the question. But 12-29 15:1x says gains from ending sooner belong to the original model too and are not credited to allocation. So it cannot be the improvement asked for here.
- **Rule tweaks.** "Better score, method… measured to be better" than X (12-29 17:00), together with the ≤3-point bound, rules out any new which/when rule at these caps.
- **Nearest published work.**
  - PM-KVQ lowers bits in stages per transformer block, with a fixed state. It has no wall decomposition and no measured peak for cuts made during generation.
  - 2611.38968 uses one width for the whole state and one for the whole KV.
  - MetaKV picks one configuration at admission and never reselects during generation.
  - None separates the order effect (F) from the byte effect (T_wall). That separation is the part still useful to report, as an analysis rather than a method.

Requirements:
- 12-28 01:15 ("비율로 해라", window at most 128 tokens): T_wall uses the ratio caps and the 128-token window; the window is not proposed for change.
- 12-29 17:0x (caps .50 / .60 for new tests): the peak test and the 9B check use .50.
- 12-28 06:13 (the contribution is the criterion for which unit goes down next): judged at its ceiling by the bound, which does not depend on the order.
- 12-29 17:00 (a better method, measured against X): no rule change is recommended because the bound leaves less than 3 points.
- 12-28 07:49 ("더 낮출수 없으면 끝내야"): this end rule defines T_wall.
- 12-29 15:1x / 15:2x (forgetting not credited to allocation; allowed if general on long-output tasks, trade-off weighed): the quote overrides the question's flat exclusion, but forgetting is not recommended here.
- 12-28 08:28 + facts CONDITIONS (PW in every arm; published fp8 queue): the queue bytes are fixed, so not proposed.
- 12-27 03:23 (KV 2/3/4) and 12-27 02:4x (8 bit + PW is the state ceiling): the menu is unchanged.
- 12-29 23:41 (no token positions): nothing proposed works on token position.
- CHARTER 1.1 / D1 (equal measured peak memory): the measured-peak test comes first.
- G-1 (one procedure for every model): 9B comes next, using prices only.
- 12-28 10:46 (shared memory pool later): not used.
