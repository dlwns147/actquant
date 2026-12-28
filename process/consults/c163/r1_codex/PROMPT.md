You are one of five researchers (Codex, Gemini, Claude Opus, Claude Fable, and the lead) who each propose, WITHOUT seeing the others, the root cause of what our method loses and a solution that can be our own contribution. In round 2 everyone reads everyone. The user asked for exactly this: all of you propose, not the lead alone.

Read facts.md whole (goal, conditions, results, failures, published work not to be proposed as new, newest measurements). Search the web for the nearest papers. Look outside quantization too where it helps (control, filtering and estimation, numerical analysis of recurrences, information theory, scheduling, reinforcement learning).

What counts: a problem that ARISES when a recurrent state and a growing KV cache are lowered together during generation under a fixed memory, a mechanism for it written in equations, and a solution that follows from that mechanism. Not a hand-set value, not a heuristic, not two published methods put together, not a re-ordering inside the present price. The gain must come from X itself reaching more right answers than now.
You must commit: "no gap" is not an answer. If you think the present direction is wrong, propose the cause and solution you would work on instead, inside the user's conditions.

Write at most 700 words, plain English, in this order:
1. ROOT CAUSE: one sentence, then the equation-level mechanism; which facts support it, which speak against it.
2. SOLUTION: what is stored or computed, when, from what; the rule or objective derived from (1); its cost in bytes and operations; what becomes different from X.
3. WHY OURS: the nearest one to three papers (with links) and what they cannot do here; why it cannot arise with fixed widths or with KV alone.
4. SIZE: expected gain in right answers at .50, 4K / 8K / 16K, and where the number comes from.
5. KILL TEST: the cheapest test, at most 3 GPU-hours, with the number that kills it, and what you predict.
6. Your confidence (0 to 100 %) and the weakest point.
