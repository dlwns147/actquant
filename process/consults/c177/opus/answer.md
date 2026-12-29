**1. What is left at layer / head level**

Almost nothing. The lead keeps missing one fact. The text ends when everything is at 2 bit and memory is full. The byte count at that point depends only on the length. So every order of the one queue reaches the same end length.

- **Where X's lead comes from:** it is longer reach, and that comes only from letting the state be lowered at all (PM-KVQ keeps it at 8 bit). That is the joint budget of 2611.38968 made dynamic, which is not ours.
- **What order can still change:**
  - Quality per token. That is capped by "ended wrong": 3 % in maths and 1 % in puzzles at 8K .50.
  - Thinking length. Quantised states lengthen reasoning (2611.12127). Shorter thinking means more texts end inside the same fixed reach.
- **Why no other head-level price will help:** price by head damage, tokens left and fitted prices all failed because they target the first item. Only the second is still open. If ordering cannot shorten thinking, head level has nothing left worth a paper.

**2. The one problem I would bet on: noise that lengthens thinking, under a growing budget**

The loop: noise makes the model hedge and think longer. Longer thinking adds KV bytes. More KV bytes force lower widths, which add more noise.

- **State alone:** no loop. Bytes are fixed and nothing is forced down as the text grows.
- **KV alone:** the loop exists, but KV units are the only lever, so there is no choice of what to lower.
- **Both together:** the queue trades a one-time stock (state bytes, sold once) against a growing debt (KV bytes per token). The two kinds of unit can lengthen thinking by very different amounts per byte. Fact 3 points that way: 162 slow heads make 95 % of a stretch's KL, and late restoration of them breaks the JSON.

This is the weakest claim here. The loop is not strictly impossible with KV alone; what only the joint case has is the choice between the two kinds of unit.

**3. The method**

What is measured: the end-of-thinking hazard, h_t = p(`</think>` | prefix), on the 40 paired whole-text replays.

The price of unit u is

 Λ_u = (1/|T|) Σ_{t∈T} [log h_t^base − log h_t^u]

- T is the positions in the last 25 % of each text's thinking.
- B_u is the bytes that unit u frees.

How it enters the one queue: price_u = Λ_u / B_u replaces X's damage. The unit with the least lengthening per freed byte goes down first. It uses no labels, no knob, no forgetting, no hand rule.

Optional token-position stage: give 128-token KV blocks their own Λ, measured the same way.

Nearest published work:
- 2611.12127 observes the lengthening but does not allocate by it.
- 2611.40077 shortens thinking by adding forgetting.
- PM-KVQ lowers old KV by age.

None of them uses the model's own stopping hazard as the price of a byte.

Risks:
- h_t is tiny and noisy inside the thinking.
- Fact 6 says lower KL need not mean higher accuracy, and Λ could shorten thinking by making it worse.

So Λ must be checked against right answers, not only against length.

**4. Where it can win, and by how much**

Fact 2: the lead only exists at .50 to .60, and most of all at 4K and 8K .50. At .70 and above, no allocation idea has shown anything.

Bound at 8K .50:
- 57 % of maths texts are unended.
- Cutting median thinking by 10 % at the same reach might close a fifth of them.
- That gives about 5 to 8 points at most, plus at most 3 from texts that ended wrong.
- At .60 and above, expect about 0.

**5. Cheapest first test (about 1.5 GPU-hours, head level only, no code change)**

1. On the 40 replays, compute Λ_u for every state head at 8→4 and 4→2 bit, and every KV head K or V at 4→3 and 3→2 bit.
2. **Kill A (redundancy):** Spearman between Λ/B and X's price is above 0.8, or fewer than 20 % of greedy steps change. Then Λ is just X again.
3. **Kill B (validity):** take 10 of the 40 texts in free runs. Compare the 15 % of units Λ prices highest against the 15 % it prices lowest. Kill if the gap in thinking length is under 5 %, or if Λ against realised extra length has a correlation under 0.3.

My forecast:
- About 55 % that it dies at A or B. Slow heads probably dominate both prices, as they dominate KL.
- If it survives: +2 to +5 points at 8K .50, and ±1 at .60.

If it dies, tell the user plainly that the head-level method is exhausted. The remaining contribution would then have to come from the later token-position stage, not from a better head price.
