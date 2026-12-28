**1. The rule (one queue, priced at a horizon).**
Every 128 tokens, run X's queue (least X-damage per freed byte first, state and KV together) until the bytes forecast at horizon T fit the cap. State heads take their horizon-T widths now; KV is cut only when memory is actually full.
- **Horizon:** before `</think>`, T is the memory-full point of the cap. After it, T = t + L, with L the 95th-percentile answer length of the uncut model.
- **Why only state is prepaid:** state bytes do not grow and a state head is rewritten within its half-life, so its cut is reversible. A KV cut is not. Both are measurable without labels.
- **Which heads, from when:** every state head X's own queue ends at 2 bit, from token 0. This drops the half-life ≥ 32 filter, the label-selected part.
- **Which rise, to what width:** at `</think>` each head rises while X's gain per byte bought exceeds the cheapest remaining cut per byte. The width falls out; 6 is no longer set by hand.
- **When:** `</think>` is the model's own token and 128 is the engine block.
- **Not derivable:** that the early cut shortens texts. No price forecasts it. The rule only says "the end state is already paid for; take it now". A reviewer can accept it because its inputs are X's price, the cap, L and one emitted token, with nothing fitted to answers.

**2. Why 2 bit and not 3.**
- **Most likely cause:** the 2-bit code's 4.7 % loss per write is a decay with a half-life of about 14 writes. That overrides the slow heads' own half-life of 32 or more; 3 bit's 0.14 % (about 500 writes) does not, hence the jump. Stale thinking content stops being re-read and loops close.
- **Is it only faster forgetting?** Mechanically, probably mostly yes. Two facts resist that reading: XF3 gains 18 maths points with 30 times less loss, and fast heads, whose own decay already exceeds 4.7 %, also helped on calibration.
- **Check (teacher-forced replays on X's thinking):** per head, split the state error into a shrink part (regression onto S) and a residual (dither and rounding), and measure read energy q'S from writes older than 32 tokens.
  - Forgetting predicts old-read energy falls by more than 70 % at 2 bit and less than 5 % at 3 bit, and per-text shortening (400 X/XW pairs) tracks the shrink part.
  - It is not only forgetting if shortening tracks the residual, or if fast heads shorten texts with negligible relative shrink.
- **What stays ours either way:** the forgetting frees bytes instead of costing a knob, and it is reversible, which the rise exploits.

**3. Rivals (8K, .60).**
- **Unselected 2 bit:** all state heads, or a random 162, at 2 bit while thinking, then the same rise. Forecast 86 (89 | 84). If it ties, X's price contributes nothing to the selection.
- **Published forgetting knob (2611.40077)** on a 6-bit state while thinking, off at `</think>`. Forecast 87 (90 | 85). If it ties, the claim shrinks to "forgetting that comes free and pays for KV". That claim is stronger at .50, where the freed bytes matter.

**4. Next experiment.**
Run the rule in 1 (call it XH) at 8K, caps .60 and .50, 400 whole texts each, about 3 GPU-hours.
- **Kill:** .60 total below 85.0, or puzzles below 85.
- **Forecast:** .60 at 87.5 (89 | 86); .50 at 85 (89 | 82).
- **Risk:** the unfiltered head set costs puzzles more than the rise recovers.

**5. Claim if it succeeds.**
"When recurrent state and KV share one growing budget, state cuts are reversible and change how many tokens the text needs, so the state should be held at its end-of-budget width while the text is open-ended and re-bought through the same queue once the remaining length is bounded. This horizon rule, with no labels and no hand-set width, raises 8K accuracy from 66.5 to about 88 % at cap .60 where fixed 3- or 4-bit widths reach 77 %, and the cause is the 2-bit code's per-write contraction acting as a free, revocable forgetting."
