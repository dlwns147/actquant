Read-only consult. Do not open mine.md in this folder. No GPU, no edits. Answer in at most 500 words, plain English, claims with the run or line they rest on.
User (12-28): "when the state is lowered, is there a problem that arises separately? Can a solution to it be proposed as the contribution?" Standing direction: the contribution is the CRITERION deciding which state head or KV head is lowered next, at a fixed memory cap, as the output grows. Heuristics are not wanted; rivals are published methods only.
Read: RESEARCH.md (Compare, Queue), experiments/E-0194/plan.md (Open decisions, steps 178, 186, 188), the last ~150 lines of experiments/E-0194/log.md, and grep log.md for the write law (a, b, c), step 142, 169, 176, 178, 186. State write: A = g(M - beta k(k'M)); decoded - exact = a M + b (A - M) + c T + noise (T = content leaving the PW queue).
Questions:
1. Which problems are specific to LOWERING a recurrent state's width DURING generation: (i) at the moment of the change, (ii) after it, unlike narrowing KV and unlike a fixed low width from the start? Separate what our records measured from what is only expected.
2. For each, what published work already solves it (2611.01864, 2612.29580, 2610.15709, 2611.40077, 2610.15139, and others on file under knowledge/), and what is left?
3. Is there ONE solution, derived and not hand-set, that could be the contribution and belongs in the criterion? Write its formula. Say what on our records already speaks AGAINST it.
4. The cheapest decisive test at the .50 cap with existing code, and the result that would kill it.
