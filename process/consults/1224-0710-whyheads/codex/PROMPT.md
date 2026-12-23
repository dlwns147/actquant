You are an independent research partner. Find the ROOT CAUSE; no tuning of bit plans. Read this folder and, read-only, /login2-data/leesangjun/SJ/actquant/rloop (experiments/E-0194/plan.md steps 6-8, log.md, code/lin194r.py, code/lin194s.py; experiments/E-0157/code/grad154.py; knowledge/literature/). Do NOT open process/consults/1224-0710-whyheads/mine.md. No GPU job; small CPU reads only.

User's question, first in the project: why is the heuristic state bit plan HX1017 the best? Answered only when a rule from the cause, without seeing accuracy, predicts an unseen plan or builds as good a plan.

New facts (Qwen3.5-4B hybrid, 24 GatedDeltaNet layers x 32 heads, state S 128 x 128; S <- g (S - b k k'S) + b k v'; readout q'S goes through a per-head RMSNorm, then a gate and the output projection):
- step 6c (step6c.txt): same forced text, each of the 22 heads alone: head (17,28) gives 52 % of the rise of the summed </think> probability; seven more give 7-15 % each; eleven nothing; three negative. Effects add up (0.773 against 0.709).
- (17,28) forgets (about 4.3 % of old content per write) in every plan / arm that closes more (HX1017 47.2 % closed, HG7 45.8, LUa, LHa, L22, LDf) and in none that does not (DB7 33.8: 3 bit there, W5S 30.8, LDa, LDo, LDp, LHf, L3, LP0, LP1). Hindsight; free tests of the head alone, and of DB7 / HX1017 with only this head's width swapped, are frozen (step 8, 8b) and queued.
- step 6d (step6d.txt): not the prompt and not doubt sentences; the amount of old content.
Planned measurement (step 9): teacher-forced exact text, one backward pass through all layers and tokens: for all 768 heads the first-order effect of (i) loss of old content, (ii) weakened writes, (iii) lost leaving writes on log(sum over tokens of p(</think>)) and on the text's own log-likelihood; checked against the 22 measured heads, then against the known arms, then used as a forecast.

Answer, at most 600 words, most important first:
A. Why would THIS head do it? Best mechanism and strongest rival, in terms of what its normalised readout does downstream, and the cheapest measurement that separates them (its key / query / value content, its projection onto what raises </think>, old against recent part of the readout).
B. Is the gradient measurement right for the rule? What would make it fail (saturation, RMSNorm, forced text against free text), and what check catches it?
C. The rule: from these per-head numbers to a forecast of closing AND right answers for an unseen equal-byte plan, including the damage of write error on solving. Which unseen plans test it fairly, given that HX1017, HG7, DB7, W5S are known?
D. Nearest published work for 'single heads / neurons that control ending the thinking' and for signed per-head memory sensitivity (knowledge/literature first, then your own knowledge; give arXiv ids only when sure).
E. Which statements above are not supported.
