You are one of four independent models; do not run tools, answer from this text. ROUND 6. New facts first, then the setting (round 1). Be hard on the lead's line of work.

# NEW FACTS (frozen rules, 400 texts a cell, right %, cap enforced at every token)
1. EVERY arm that wins over X by an early 2-bit cut of slow state heads (rounds 3 to 5) is now CLOSED: best label-free form 8K .60 88.0, .50 83.0, 16K .50 80.2; a width chosen by the kind of prompt gives 91.8 / 88.2 / 88.8; and PM-KVQ on a FIXED 8-bit state with stronger forgetting put into the state's write (nothing lowered in the state at all) gives 89.8 / 79.0 / 83.8. So those gains cannot be credited to allocation; they behave like forgetting (published: 2611.40077). Cutting only slow heads, or only when memory is first full, did not change that.
2. EQUAL TREATMENT, X's kind of allocation (one queue: single state heads 8>6>4>3>2 bit and single KV heads' K or V 4>3>2, least damage a freed byte) against PM-KVQ (KV only, state fixed at 8 bit), cap .50:
 nothing added on either side: 4K 64.2 | 28.0, 8K 58.2 | 34.8, 16K 65.5 | 52.5.
 same added forgetting and same codec on both: 4K 94.2 | 69.8, 8K 85.0 | 79.0.
 At .60: nothing added 75.2 | 50.8, 66.5 | 62.8, 68.5 | 64.8. At .70 and .80 no lead shown. The lead is mostly longer reach (memory lasts longer), not better tokens.
 Mixed rival, PM-KVQ on a fixed GGA+PW state of mean 5 bit: .50 47.8 / 44.2 / 54.0; .60 75.2 / 62.0 / 66.0 (level with X within error at .60).
3. The common hypothesis of round 5 (a write's damage peaks where the answer starts) is REFUTED on given text: KL left behind by a 128-token 2-bit stretch 14.6 nats in the thinking, 7.3 / 12.4 at the answer's start. 162 slow heads make 95 % of such a stretch's KL, 411 fast heads 5 %. In free answers late restoration of the slow heads does break the JSON (96.4 -> 89.6 right), but no given-text number shows it.
4. KV makes 71 to 95 % of the forecast damage of X's queue. KV units are a head's K or V over ALL cached tokens (128-token blocks exist in the store, their widths could differ by block; the newest 128 tokens are exact). Prices by token position have not been measured; the user planned token position as a LATER stage, after a method of our own at layer / head level.
5. Closed too: fitted prices from 4,318 replays, prices by tokens left, write correction for changing width (+2 points, not shown), queue length as a third thing to lower, dither at 3 bit, choice of rounding point.
THE USER: wants a contribution of OUR OWN in the METHOD (a problem found in state + KV lowered together, its cause in tokens, logits and errors, and the solution that follows), not a mix of published parts; no hand rules, no added forgetting, no labels in the score, one text, state at most 8 bit, KV 4 / 3 / 2, text ends when nothing can go lower. Sharing memory between texts is a later extension, not now.

QUESTIONS, at most 650 words, numbered:
1. After facts 1 to 3: what is left at layer / head level that could still be a contribution of the method? If nothing, say so plainly and why.
2. Name the ONE problem special to a recurrent state AND a KV cache under one growing budget that is still open and that you would bet on. Token position in the KV is allowed. State why it cannot arise for KV alone or state alone.
3. The method that follows: what is measured, the exact label-free formula, how it enters the one queue. What is the nearest published work, and what is not in it?
4. What fact 2 suggests about WHERE it can win (cap, length), and how many points at most.
5. The cheapest first test (at most 2 GPU-hours, paired KL replays of 40 whole texts are available with any widths by head and time; by block needs a code change), its kill number, your numeric forecast.
