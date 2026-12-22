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
## AMENDED DESIGN after review v6 (frozen before any output; replaces the design and outcomes above where they differ)
Audit (code/boundary187.py, existing texts): boundary now = the token that ENDS the qualifying line, checked by reparsing the cut text (490 / 490 pass). It is a "consistent grid with >= 80 % of
cells", not always a finished puzzle. HX - exact after it, to </think> (477 pairs): +319 [187, 452] within 4,096 tokens, +871 [655, 1,091] within 8,192, +1,006 without limit; within 2,048 only
+46 [-8, 100]. So the horizon is 8,192, and the damage appears late, not right at the boundary.
- 80 items (rng 0 among those solved in both arms, boundary in [500, 8,000] in both; ending is not a criterion), HX's own text up to the boundary, 3 sampling seeds shared by the arms.
- Arms, same forced tokens: EX (KV, GDN, later writes all exact), SW (HX's KV, exact GDN state put in at the boundary, exact after), ST (HX's KV and GDN state, exact after), HX (deployed).
- HX - EX = (HX - ST: later writes) + (ST - SW: accumulated GDN state) + (SW - EX: what the earlier error left in the attention cache). Exact sum.
Outcome R = tokens from the boundary to </think>, truncated at 8,192, mean over seeds, bootstrap over items 10,000 (rng 0). Also share closed.
- TOTAL = HX - EX. CI lo > 0: state error matters at fixed text. CI inside +-290 (a third of 871): NO MATERIAL EFFECT -> the text already written carries it. Else INCONCLUSIVE.
- Given TOTAL > 0, a component is NAMED if its CI lo > 0; all three are always reported. None named -> unresolved split. Shares are descriptive.
- Text effect (descriptive): EX on HX's text minus the exact arm's own continuation from its own boundary (existing rows; prefix length differs).
WRITES named -> the write rule is the target. GDN named -> price the accumulated read error. KV named -> the damage has moved into the attention cache, so a state-only cost misses it.
GPU: RTXPro6000 (L40S slots are taken by E-0189); all arms of an item are in one batch. ~14 batches, ~2.5 GPU-h. Budget 40.
