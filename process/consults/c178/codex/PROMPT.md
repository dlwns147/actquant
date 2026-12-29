You are one of four blind authors (Codex, Gemini, Claude Opus, Claude Fable). Work only from this text; web search allowed for prior work. Answer in at most 700 words, plain English, no code.

GOAL (user's): at a FIXED memory limit lower the KV cache and the recurrent state DYNAMICALLY as the output grows (Qwen3.5-4B hybrid: 24 GatedDeltaNet layers x 32 state heads, 8 attention layers; weights AWQ 4 bit). The user wants a contribution of our own INSIDE THE METHOD (a cause that arises in this joint problem and its solution), not a mix of published parts, not a heuristic, no score using right / wrong labels.
OUR METHOD X: units = one state head (8, 6, 4, 3, 2 bit) and one KV head's K or V (4, 3, 2 bit); price = half the squared first-order effect of the unit's rounding on later log-probs over 2,048 tokens; when memory is full, lower the unit with least damage a freed byte.
RESULTS, right % (200 items x 2 seeds a class; an unfinished text is wrong; N4 / N8 / N16 = texts of about 4K / 8K / 16K; cap = share of the memory with nothing lowered; 95 % half widths about 5):
 .50: X 64.2 / 58.2 / 65.5; PM-KVQ on a fixed 8-bit state 28.0 / 34.8 / 52.5; fixed joint splits 0 to 1
 .60: X 75.2 / 66.5 / 68.5; PM-KVQ 50.8 / 62.8 / 64.8
 .80: X 76.2 / 68.0 / 67.2; PM-KVQ 73.0 / 66.8 / 63.5
FACTS
1. At .50 every X miss but 0 to 2 % is a text cut by full memory; at .60 and above by the target length. Texts that end are 97 % right.
2. A text that fills the memory ends at the same token whatever the order of cuts (everything at 2 bit). Counting the .80 arm's answers only up to that token: room left over X at .50 = +1.5, +3.2, -3.2 points; at .60 +1.0, +1.5, -1.2. So no better ORDER or finer UNIT (token blocks of KV included) can gain much here.
3. Adding forgetting to the state (published idea; the user rejects a hand-set form) shortens texts: PM-KVQ + forgetting 69.8 / 79.0 / 83.8 at .50.
4. TODAY: 128 tokens of 2-bit state then 6 bit: damage 1,536 to 2,048 tokens later is still 25 % of the first; replacing the KV by the clean one removes 1 % of it, replacing the state 80 %. The damage stays in the state, in the 162 heads of long memory. The candidate "state errors are fossilised in the KV" (yours in the last round) is DEAD.
5. Dead before: price by position in the text, prices by group replays, prices that depend on tokens left, head write-queue lengths as a unit, dither at 3 bit, early 2-bit cuts of fixed head sets, closing hazard as a price, write corrections (+2 points, not shown).
LIMITS: KV 2 bit is the floor, state 2 bit is the floor, no token dropping, state at most 8 bit with an FP8 write queue; no forgetting arms; several texts sharing one pool = later stage.

ANSWER
A. Is fact 2's reading right? Name its strongest hole and the cheapest check.
B. What is the root cause of the misses that remain (tokens, logits, lengths), and which part belongs to the joint problem?
C. The one contribution inside the method you would now pursue, exact enough to build, its nearest published work, and how many points it could gain by facts 1 to 4. If you think none exists in this setting, say so and name the ONE change of setting, still serving the goal, in which allocation has room, with an estimate of the room from the numbers above.
D. The first test (under 3 GPU-hours) and the number that kills it.
