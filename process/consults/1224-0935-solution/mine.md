# Mine, before Codex (2026-12-24 09:33)
Loss: the best 7 MB plan leaves about half of long maths texts unfinished in our 16K set (47.2 closed, right 21.2) though the answer is in hand; exact state 43.8; forgetting in the 77 slowest heads reaches 61-64 closed, right 33-36, in the exact model.
Insight: forgetting is today an ACCIDENT of 2 bits. Separate the two: bits pay for precision, forgetting is set on purpose and costs no bytes.
S1 Plan rule: choose widths by summed signed closing effect minus rounding-noise cost at equal bytes (= mk194r). Small step; replaces the heuristic.
S2 Explicit decay on heads of positive signed effect, at any width. Near published (2612.29580 slowest heads); ours only if the signed choice beats theirs.
S3 (main) REMEMBER, THEN FORGET: brake heads stay precise while solving, and lose bits / old content late. After-only forgetting kept 100 % (S77) and 55 % (L22) of the gain. As tokens grow and the KV cache needs memory, take the bytes from exactly those heads: narrowing them pays twice. That is the user's dynamic goal. Trigger = memory fill / token count, no answer detector.
Kill test: S77 law switched on from token T (2,048 / 4,096) against all along and against exact, maths AND ZebraLogic (FP16 early state was better on ZebraLogic by +3.5 to +4.8).
