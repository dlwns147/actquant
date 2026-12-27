You are a blind adviser. Do not open mine.md in this folder. Read-only: ../../../experiments/E-0194/log.md (last 40 lines, and grep "STEP 192", "STEP 22", "STEP 24", "STEP 44", "step 114 b", "step 128"), ../../../experiments/E-0194/plan.md (first 20 lines), ../../../experiments/E-0194/len192.txt, ../c150/answer.md. Answer in at most 450 words, English, no files written.

Setting: Qwen3.5-4B hybrid, fixed memory cap; one queue lowers single state heads (8>6>4>3>2 bit) and single KV heads' K or V (4>3>2) as the output grows. Our contribution must be the CRITERION deciding which unit goes next. Today's criterion = expected squared effect of the unit's error on log-probs of the model's own labels, a freed byte; it ranks as GGA+PW's published squared gradient does (rank corr. .97 to .99), so the formula is not ours to claim.
New fact (step 192): five state plans of equal bytes differ by up to 1,393 written tokens (6.4 MB of KV), more than fixed-text loss explains; most accuracy gaps lie in unfinished texts. But head-by-head prediction of ending failed four times (steps 22, 24, 44; E-0179), and the user rejects "make it end sooner" as a heuristic.

Questions
1. Is a criterion "loss of correct finishes under the cap a freed byte" computable BEFORE generation, from fixed texts, without summing single-head ending effects? Give the exact estimator, or say no.
2. How would it differ in kind from "forget more so that it ends"? What measurement separates the two?
3. The cheapest decisive test on what is on file or under 2 GPU-h, with the number that kills it.
4. If the answer to 1 is no: what should the contribution be instead, given the facts in the files? Name the one strongest, and what evidence it lacks.
