You are an independent research partner. Find the ROOT CAUSE; no tuning of bit plans. Read this folder and, read-only, /login2-data/leesangjun/SJ/actquant/rloop (experiments/E-0194/plan.md, log.md, code/rep194.py, code/lin194r.py, code/mk194j.py; experiments/E-0191/log.md on W5S and forced text; experiments/E-0185 on what later queries read; knowledge/literature/). Do NOT open process/consults/1224-0650-gate/mine.md (the researcher's view, compared after). No GPU job; small CPU reads only.

User's question, first in the project: why is the heuristic state bit plan HX1017 the best? It counts as answered only when a rule from the cause, without seeing accuracy, predicts a held-out plan or builds as good a plan.

New facts (Qwen3.5-4B hybrid; 24 GatedDeltaNet layers x 32 heads, state S 128 x 128 per head, S <- g (S - b k k'S) + b k v'):
- Exact model, only 22 heads (HX1017's own; who194.txt) lose about 5 % of old content per write: free generation closes +12.5 points in both backgrounds (score_2x2.txt).
- Same text forced, exact against those 22: summed probability of </think> after token 2,048 x 1.99 [1.74, 2.28], up in 96 % of texts; mean log p(</think>) over all tokens goes DOWN 0.23 nat; the gold answer (-0.014 nat) and the text's own tokens (-0.008 nat) do not move (rep_long_L22.txt).
- As many equally long memories cut in other heads of the same layers do nothing (long194.txt).
- At 14,336 tokens the answer is in hand in 95 % of MATH texts in every plan (step1d.txt).
Running: the same texts under each of the 22 heads alone (step 6c).

Answer, at most 600 words, most important first:
A. What do these heads hold that keeps the thinking open? Your best mechanism and its strongest rival, given that the average token goes down but closing candidates go up.
B. The decisive intervention that shows WHAT content it is (by write time, by key or value direction, by token type), at fixed text: exact arms, measure, thresholds, what each account predicts. We can give every row of a batch its own head set and can change the state at any step.
C. A rule computable without accuracy that would pick such heads among all 768, its cost, and how to test it on a held-out plan fairly (several plans' closing rates are already known to us; say which test is not circular). Include that a plan's write error also slows the solving, and that W5S closed more on forced text and yet finished least.
D. Nearest published work (knowledge/literature first: 2611.40077, 2612.29580, 2608.27513) and what loss would remain after using it.
E. Which of our statements above are not supported.
