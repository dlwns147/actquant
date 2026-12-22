# E-0187 step 6b: why does the model go on after it has the right grid? (plan for review, 2026-12-22)
Known (step6a_text.md, exploratory): about 2/3 of HX's extra Zebra length comes after the running grid is already right; false statements are not more frequent; the
extra text repeats cells already right. Closing (</think>) at the model's own close point is not suppressed in HX (step 4), so this is about the thousands of tokens before it.
## Hypotheses
- H-STORED: at the solved point the state already holds an error made earlier (what is settled / checked is not in the text as such). Exact updates from there on do not help.
- H-ONGOING: errors of the writes after the solved point keep restarting the search. The state at the solved point is good enough.
- H-TEXT (rival): the text written so far (messier under HX) causes it. Then even an exact state on the same HX text goes on for as long.
- H-SAMPLE (rival): selection: texts chosen because they were long regress when resampled. Handled by resampling HX itself, on both HX and exact texts.
## Design (identical prefix; only the state differs)
Prefix = text up to the solved point (first point with >= 80 % of cells right and none wrong; code/textfail187.py). 30 Zebra items x 2 prefixes (HX's text and the exact
arm's text of the same item), chosen at random among items solved in both arms with a solved point in [500, 8,000]; termination is not a criterion.
Arms from the solved point, free generation, 4 sampling seeds shared across arms, horizon 4,096 new tokens:
- EX: exact state all along the prefix and after. HX: the deployed state all along and after. ST: the deployed state up to the solved point, exact updates after (existing action stopq).
240 rows per arm.
## Outcomes (freeze after review; bootstrap over items, 10,000)
R = tokens to </think>, truncated at 4,096 (mean), and the share closed. Per prefix source.
- HX - EX <= 0 or CI across 0 on both prefixes: H-TEXT (state error after the prefix is given does not matter) -> the target is what makes the text messy before.
- HX - EX > 0: state error matters at fixed text. Split: STORED share = (ST - EX) / (HX - EX); >= 0.67 with CI above 0.5 -> STORED; <= 0.33 with CI below 0.5 -> ONGOING; else both.
- EX on HX text minus EX on exact text = the text's own effect.
## What each result changes
STORED: the error to price is the accumulated error in what is read (E-0186 addendum C: successive write errors add up, 1.7x), at reads after a conclusion; next, find which
stored component, by the future-read decomposition at this point. ONGOING: per-write error matters; the write rule is the target. TEXT: go back to the first 2,000 tokens.
## Limits
Zebra only; solved point by regex; one plan (HX1017 + quad), one model. An allocation or codec follows only after this.
## Cost
720 rows x (prefix ~2,000 forced + up to 4,096) on L40S, ~2 GPU-h. Used ~32 of 36; raise to 40. Smoke 1 item first.
