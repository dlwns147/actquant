# E-0187 step 6a: what goes wrong in the text? (CPU, exploratory, 2026-12-22; code/textfail187.py; ideas i3 test T0 / T1)
Data: existing free generations, 546 Zebra items x exact (EE) / HX1017+quad (HX) / Q9 / all-8-bit (A8). Regex measures, not a frozen test.
1. The excess is not wrong facts. False house-attribute statements per text: EE 14.0, HX 14.1 (diff +0.1 [-2.8, +2.9]), Q9 15.9; a correct cell later stated wrongly: 3.4 / 3.8 / 4.5
   (HX - EE +0.4 [-0.2, +1.0]). The planned "misquoted clue" measure is INVALID (it mostly counts paraphrases) and is not used.
2. It is repetition of what is already right: repeats of a cell already stated correctly 83 -> 129 per text (+46 [40, 52]); per 1K tokens 14.2 -> 17.4 (+3.2 [2.5, 3.9]).
3. About two thirds of the excess comes AFTER the running grid is already right (last statement per cell, >= 80 % of cells, none false). Both solved, n = 481:
   HX - EE = +588 tokens to reach it, +1,043 [799, 1,290] after it. Q9 - EE = +345 before, +1,506 [1,226, 1,782] after. A8 - EE = +87, -313.
   Same with coverage 60 % (+559 / +1,075) and 100 % (+522 / +1,051).
4. Caps whose grid had been right earlier: EE 5 of 33, HX 25 of 68, Q9 36 of 83, A8 8 of 39. Read by eye (5 HX cases): one checks every clue against the right grid, all
   "Yes", then searches again from an empty grid; one (187175) argues about an ambiguous clue, not a lost one; one reaches the grid 118 tokens before the cap.
5. Q9 against HX: it reaches the grid sooner (+345 vs +588) but spends more after it. That is where its lower KL is lost.
6. T0: on items both close, HX / EE length has median 1.26, no right skew (-0.20): a broad shift, not rare large restarts. Codex's / Fable's restart-by-wrong-fact account is not
   supported by 1 and 6; Opus's "correct but slow, re-derives" fits 2-3.
Not shown: why it repeats. Candidates: (a) the state carries "this is settled / checked" and loses it, while the facts stay readable from the text through attention;
(b) logit noise at forks ("Wait", "try") restarts the search; HX markers per 1K tokens are only +0.2 [-0.1, 0.4], which speaks weakly against (b).
MATH not analysed (no gold steps).
