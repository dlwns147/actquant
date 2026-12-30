I've finished reading the records and checked one model fact (how the key heads are laid out). Here is the answer.

**1. Mechanism: damage builds up while a cut is held, and X's price only sees a fresh cut**

There are four competing explanations for why X underprices the 2-bit cut of slow heads by 2.4:

- **(A) Age.** Rounding error in a head stays stored for that head's memory horizon. At 2 bit, slow heads also lose old content (a ≈ −.01 a write), which makes the stored error larger. So the damage rate keeps rising long after the cut. X's price is the mean over the first 2,048 tokens of a fresh cut taken from the exact model. At the end of the queue, heads have been held at 2 bit for thousands of tokens.
- **(B) Text shift.** The prices come from 32 calibration texts, and the 8 test texts weight slow content more heavily.
- **(C) Redundancy among slow heads.** Cutting one slow head is cheap because the others cover for it.
- **(D) Feedback through the model's own words.** Step 296 rules this out: it was measured on fixed tokens.

(A) is best supported, by three facts on record:

- **The size matches.** If the damage rate grows as 1 − e^(−t/τ), the build-up curve (.18 / .36 / .81 at 64 / 256 / 1,024 tokens) fits τ ≈ 600. The price window's mean is then about 1 − τ/W = .71 of the late rate, an underprice of 1.40. The measured state part is 26.9 against a forecast of 19.2, also 1.40.
- **Fast heads are priced right.** That is what (A) predicts, since τ is small for them.
- **Ages rebuild the real KL.** Adding up the held plans with each cut at its real age gives .974 of the real gradual KL (step 294, test 0b).

(C) runs against the user's own finding that units are nearly independent.

(A) makes a per-head prediction: the underprice is r(τ) = 1/(1 − (τ/W)(1 − e^(−W/τ))), with W = 2,048. A ratio of 2.4 needs an effective τ ≈ 1,700 in the slow heads that carry the damage.

**The deciding measurement** (minutes of GPU time): use step 296's 8 texts and X's last plan. Hold the 162 slow heads at 8 bit up to token 4,436, cut them to 2 bit there, and log KL per token for 4,096 tokens. Step 296's already-aged run is the comparison.
- (A) forecasts a mean of 4.3 to 5.5 m nats over the first 2,048 tokens, rising toward 10.2.
- (A) is killed if the first window is at least 8.5. Then B or C remains, and re-pricing the single heads on these 8 texts tells those two apart.

(A) explains why the price is wrong. It does not change which cuts get made: pricing the curve with real ages gained only .2 to 1.2 %. At .50 the cuts have to come anyway.

**2. What can take ≥10 % off: no score or search; a lossless byte saving might**

*Proof that no change of score or search can:*
- 80 orders replayed on real gradual queues, plus a direct search, give at best .991 [.974, 1.009] of X's KL. The interval excludes 0.90.
- At the last plan, the bytes still freeable are 301 × 1,280 + 27 × 3,328 + 6 × 7,424 + 1 × 11,520 ≈ 0.53 MB. That is less than one 2-bit KV block (.59 MB). The final set of widths is therefore forced, so an order can only move cut times. Moving cut times is the age effect, which is worth at most 1.2 %.
- Cutting the slow heads early (XW) changed answers through ending, not through KL. Under the user's word of 12-29 15:1x, gains from ending are not credited to allocation.

*What can: bytes at the same codec values.* Qwen3.5-4B's GDN has 16 key heads and 32 value heads per layer, so each k is shared by two value heads ([config](https://huggingface.co/Jackrong/Qwen3.5-4B-Python-Coder-GGUF/blob/main/config.json), [config](https://huggingface.co/curtist/v4/blob/main/config.json); these are community copies, not Qwen's official file). The per-head ledger of 2,048 B for the queue is 8 writes × (128 k + 128 v) in FP8. That means each k is stored twice.

- **Change:** store the queue's k once per key head. Both value heads read the same buffer at fold time.
- **Bytes saved:** S = 24 × 16 × 8 × 128 B = 393,216 B ≈ 0.39 MB. Codes, scales, dither and v are unchanged, and outputs are bit-identical. Memory traffic falls, so it is hardware friendly. Every arm with a queue, the baselines included, should get it.
- **How the bytes are spent:** X's own queue, unchanged. The ledger is just charged 7,488 − 512 B per 2-bit head on average, and the same for every width. Equivalently, the queue reaches each cut about 0.39 / 0.59 × 128 ≈ 85 tokens later.
- **Forecast, from step 296's measured points** (−9.7 % for .18 MB with the 16 dearest heads to 8 bit; −22 % for .55 MB with all 2-bit heads to 3 bit): interpolating linearly gives about −16 % of the last plan's 37.7. That is about −18 % of the part owed to the queue's second half (37.7 − 3). The source is step 296, not a model.
- **Cheapest test, no GPU:** read the engine's queue layout.
  - If k is already stored once per key head, S = 0 and this idea dies.
  - Otherwise, run step 296's held-plan replay with S given to X's price. It is killed if KL falls by less than 10 % (above 33.9).

This is an accounting fix, not a new mechanism. The user asked for a measurably better score, method or solution (12-29 17:00), and this qualifies as one. It is not a claim of contribution.

**3. Against the record**

- **Excluded by the user's words:**
  - Dropping or shortening the queue for slow heads (3-bit codes with no queue, 6,720 B, would be smaller than a 2-bit head with its queue): every arm keeps PW (12-28 08:28), and V failed on answers.
  - Key-row pruning: the user sees it as pruning (12-30 05:43).
  - Added forgetting (12-29 15:1x).
  - Token-level units (12-29 23:41).
- **Nearest published work:**
  - 2611.01864 shows coherent step errors and a scale loop under teacher forcing. It has no age-dependent price and no allocation.
  - 2611.12127 and 2610.15709 cover lost writes and longer thinking, not pricing over time held.
  - Sharing one KV copy across query heads (GQA) is standard in attention caches. The same principle applied to a recurrent write queue is not in any paper on file.
- **What stays testable:** (A) as a magnitude correction to X's forecast, which matters for the answer-length estimate no record has yet. If the byte saving is dead, nothing on record inside the limits reaches 10 %. A remaining lever, the noise injected per write at the 2-bit floor, has every variant on file already tried, and I don't have a new mechanism for it.

Requirements:
- 12-28 08:28 "PW는 모든 state quant 에 넣는게 아니냐고": the queue is kept in full, and only its duplicate k bytes go.
- 12-27 19:35 / 19:33 (single heads, no grouping): the decision unit stays one value head; the shared k is storage only, not a joint decision.
- 12-29 17:00 "더 나은 점수, 방법, 해결책": I offer a measured KL gain, not a claimed contribution.
- 12-29 15:1x and 15:2x (no credit for forgetting or ending): XW and added forgetting are set aside.
- 12-28 08:54 "독립 여부는 이미 그전 결과가 있다": (C) is weighed from the record and no new independence test is proposed.
- 12-19 23:3x G-97 (hardware friendly, same bits): the codec values are bit-identical and memory traffic falls.
- 12-30 05:43 (pruning is not a contribution): key rows are not proposed.
- 12-29 23:41 (no token positions): ages enter only as a diagnosis, not as units.
