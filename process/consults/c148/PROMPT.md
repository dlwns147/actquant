Read-only consult. Do not open mine.md here. No GPU, no edits. At most 450 words, plain English, claims with the run or line they rest on.
User (12-28 07:0x): "How should this be tied to our target method? Is not being able to end the output a factor that occurs only in the present task, and is it a big problem?" Context: goal = under a FIXED memory cap lower recurrent state and KV as the output grows; contribution = the criterion choosing which state or KV head goes down next (KL to come a byte). The user earlier called a score built on "does not end" alone a heuristic.
Fresh finding (experiments/E-0194/log.md last entry on held189.py, code/held189.py): at 4K / cap .50 without added forgetting, 130 of 140 texts cut by full memory already hold the right answer, and go on re-checking; at 8K at least 64 of 159.
Read also: plan.md Open decisions; grep log.md for: original / exact / FP16 state not ended, step 142, 185, 188, k-prior entries on 2611.40077 and 2612.29580; E-0191 on closing.
1. Is it only our tasks? What do our records and published work show for the original model, other models, other tasks? Say what is unknown. Note that N4/N8/N16 items are selected as ones the original ended in one draw.
2. How big is it for the goal, at each length?
3. How should it enter (or not enter) the criterion and the evaluation without a hand-picked token rule? One recommendation with a formula if there is one.
4. The cheapest test that decides, and what kills it.
