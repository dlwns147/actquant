You are an independent research partner. Find the ROOT CAUSE; no tuning of bit plans. Read this folder and, read-only, /login2-data/leesangjun/SJ/actquant/rloop (experiments/E-0194/log.md last 80 lines, plan.md steps 6-12, code/loop194.py, surv194.py; experiments/E-0191/log.md on closing against rewriting; knowledge/literature/). Do NOT open process/consults/1224-0805-path/mine.md. No GPU job; small CPU reads only.

User's question: why is the heuristic state bit plan HX1017 the best? Answered only when a rule from the cause, without accuracy, predicts an unseen plan.

New facts:
- Free generation, exact model, 200 prompts x 2 seeds, closed: exact 43.8, only head (17,28) forgetting 44.2 (+0.5 [-3.0, 3.8]), the 22 heads 57.8, the 77 slowest 61.2 (rule of arXiv 2612.29580).
- Yet on forced text (17,28) gave 52 % of the rise of the summed </think> probability. That measure used the 32 of 160 texts with the largest exact hazard. On the other 128 the chance to close somewhere up to 8,192 tokens moves by +0.1 (22 heads) and +1.2 points (77 heads); over all 160: +5.1, +7.9; free generation gains +8.4 and +20.6 by 8,192 tokens and +16.6 / +21.9 (maths) by 16,384.
- Unfinished texts are not verbatim loops (0.3 %); they go on in new words, though the right answer is in hand in about 95 % of comparable benchmark texts at 14,336 tokens.
- (17,28) reads mostly the opening of the thinking ('Here's my thought process ... 1. **Analyze the Request:**') when it holds back closing at finished answers (4 texts; test 11b queued).
- Running: step 12, text (exact's / the 22's) x state (exact / the 22).

Answer, at most 500 words, most important first:
A. Which mechanism fits all of this best, and its strongest rival? What do the forgetting heads change in what is written?
B. The cheapest decisive measurement after step 12 for each of its outcomes (PATH, STATE, BOTH), at fixed allocation, from saved generations where possible.
C. Which quantity should a benchmark-free rule use in place of the closing hazard on forced exact text, and how to validate it on arms we have (EX, T1, L22, S77, LUa, LP0, LP1, LDa, LDf, LHf, DB7, HX1017, HG7, W5S) without circularity?
D. Which statements above are not supported?
