You are the research partner on E-0194 (files here: plan.md, log.md; read the last parts first, steps 38-48). Answer blind: the other researcher has written a view and will compare.
Question of the user: WHY is the state bit plan HX1017 the best at 7 MB (root cause), and which solution follows from the cause. Not loose plan comparisons: mechanism and causal tests only.

New facts (step 46, 634 benchmark items = 88 MATH + 546 ZebraLogic, one seed, common end rule):
- DB7 82.2. DB7v (DB7 + write compensation) 85.8. D22 (DB7 + forgetting in 22 heads, uncured) 87.7. DBX (DB7's widths + both) 90.1. HC (HX1017 + compensation) 93.8. HX1017 uncured 90.1. DBX - HC -3.8 [-5.5, -2.2]: the two known causes are not sufficient.
- Against HC item by item, ZebraLogic, right in HC but finished with an answer that does not parse: DBX 14, DB7v 14, D22 13, F0 11, F1 74 (none the other way in any arm). Right in HC, cut at the cap (minus the reverse): DBX 8-3, DB7v 24-4, D22 20-2. MATH cut: DBX 5-0, DB7v 19-2, D22 7-0. So the two causes shrink the cut texts, and leave the unparsed answers where they were.
- On F1 the unparsed answers were shown to come only from the writes made while the answer is written (exact writes from the first answer token: 100 % right; layers 10-17 only 95-96 %).
- The same cured mean law gives 66-68 % closed on the exact state and 50-51 % in the real codec: rounding noise beyond the mean law costs about 16 points (C9).

Give, short and concrete:
1. What the third factor (or factors) most likely is, and what in the facts speaks against you.
2. The ONE cheapest causal test that separates your account from its strongest rival; arms, items, seeds, decision rule, forecast. Tools: replay of a finished thinking text and then free answers with the state written at any widths / exact, per layer or head, from any token on (cheap: minutes); exact state with any mean write law (a, b, c per head); real codec with any widths, compensation, added loss.
3. If your account holds: the solution that follows from it at fixed 7 MB, what is new in it against published work you know, and the first test of it.
4. What we should stop doing.
