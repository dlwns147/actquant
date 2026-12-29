**A. Is fact 2's reading right?**

Mostly yes. At the .50 cap every text that fills memory ends up at the floor (everything at 2 bit), so it runs out at the same token. Changing the order of cuts or the size of the unit only changes what happens before that token. The +1.5 to +3.2 point bound you measured is small, and so are its error bars.

Strongest hole: the check assumes a text needs the same number of tokens whatever the allocation. Compression damage may make texts longer: more hesitation, re-checking and restarting. If X's damage stretches the reasoning, the text fills memory before it finishes. A better allocation would then gain through length, which counting the .80 answers up to the fill token cannot see. Fact 3 supports this concern. Forgetting gains 6 to 21 points purely by shortening texts, so length is clearly the live variable.

Cheapest check (logs only, no GPU): take items that both X at .50 and X at .80 finished on the same seed. Compare their lengths in tokens, and their count of hesitation words like "wait" or "let me check". For texts cut at .50, look up how many tokens the .80 run of that item needed to finish. If those needs sit just past the fill token, small length savings would rescue them.

**B. Root cause of the remaining misses**

The misses are about length, not wrong tokens or logits. Texts that end are 97 % right (fact 1). At .50 the texts are cut by memory, and at .60 and above by the target length.

The part that belongs to the joint problem is a feedback loop. Memory per token is fixed at the floor, so the text's length sets when memory fills. Damage to the state, which fact 4 shows persists in the 162 long-memory heads, may in turn set the length. X's price counts damage to later log-probs on a fixed text and ignores that loop. If the A check finds no length stretching, nothing in the joint problem is left to fix: memory per token at the floor times text length decides the outcome, and the allocation cannot move either factor.

**C. The one contribution**

I think none is left inside the method under these limits. Prices based on length, tokens left or the closing hazard are already dead (fact 5), and fact 2 bounds order and unit at about 3 points. If the A check unexpectedly shows stretching of 5 % or more, the only surviving idea would be to price each unit by how much its rounding pushes the text toward hesitation tokens rather than toward closing. That is close to the dead closing-hazard price, so I would not bet on it.

**The one change of setting: several texts sharing one memory pool, with the same price spent across texts.** This is your "later stage", moved forward. It serves the goal directly: memory stays fixed, and the KV cache and state are still lowered as outputs grow. Lengths vary a lot between texts, and finished texts are 97 % right. So a long text can borrow the bytes a short one never used, and the per-text cap stops being the binding limit.

- **Where it comes from:** the inside-the-method content is that a unit's price becomes damage per byte across the whole pool. A finishing text releases its units for others, and a text near its end is protected because its remaining length is short.
- **Nearest published work:** vLLM's PagedAttention (shared pool and preemption, but no precision trading) and KV-compression schedulers such as PM-KVQ.
- **Room:** a pool averaging .50 should land between the per-text .50 and .60 results, since most of the borrowed memory goes to the tail of long texts. That is about +5 to +9 points at N4 and N8 (64.2 to about 70–73, 58.2 to about 63–66) and about +2 at N16. The ceiling is the .80 result (+12, +10, +2).

**D. First test (under 3 GPU-hours) and the kill number**

1. **Length check from step A (CPU only).** It kills the in-method idea if, on paired finished items, X at .50 is less than 3 % longer than X at .80.
2. **Offline pool simulation (CPU, minutes).** Take the per-token memory-use curves from the .50 and .60 runs at N8. Pack random groups of 8 texts into a pool of 8 × .50, apply greedy borrowing, and count how many cut texts would finish. Score them right 97 % of the time.
3. **One real pool run (about 2.5 GPU-hours).** N8 at .50, 8 texts per pool, 200 items, one seed, using X's price across texts.

Kill: if the real pool gains fewer than 3 points over 58.2 (about the 95 % half-width of 5 for a single seed), or the simulation predicts fewer than 3, allocation has no room in this setting either. The remaining lever would then be bytes per token below the floor, which your limits rule out.
