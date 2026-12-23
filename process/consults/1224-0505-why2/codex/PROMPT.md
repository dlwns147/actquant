You are an independent research partner. Find the ROOT CAUSE of a measured fact; do not propose tuning of bit plans. Read this folder and, read-only, /login2-data/leesangjun/SJ/actquant/rloop (experiments/E-0194/, experiments/E-0192/plan.md steps 6-7, log.md, partner/; experiments/E-0191/log.md; process/consults/1224-0405-why/agreed.md; knowledge/literature/). Do NOT open process/consults/1224-0505-why2/mine.md (the researcher's view; compared after). No GPU job; small CPU reads only.

The user's question, first in the project: why is the heuristic state bit plan HX1017 the best of the equal-byte plans (DB7, W5S, HG7)? It counts as answered only when a rule from the cause, without seeing accuracy, predicts a held-out plan or builds as good a plan.

New since the last exchange (step2_partial.txt, 200 non-benchmark prompts x 2 seeds, exact model with only a per-write loss of old content put in):
1. LDa = DB7's losses, LDp = the same with the 84 heads that lose content only in DB7 protected: closed 0.0 [-3.8, 3.8]. The expected +5.8 is outside. Our 'fast heads may forget, slow ones must remember' predicted a rescue. (LDo, those 84 alone: second seed still running.)
2. LHa (HX1017's losses) - LDa: closed +5.8 [2.0, 9.8]. HX1017 has only 22 forgetting heads of its own; 399 shared heads have nearly equal losses (correlation 0.99).
3. Forced to close at 14,336 tokens: right LUa - exact +5.6 [0.9, 10.6] against +13.1 natural; but over half of those answers were cut at the 16,384 cap.
4. Known from E-0192: in the real codec DB7's harm sits in its 491 two-bit heads (near exact: +12.5 [8.2, 16.8] closed); their mean law alone costs 1.8 [-2.8, 6.0], the rest of the write error 8.5 [4.8, 12.5]. HX1017 stores 81 of the 84 at 3-4 bit.

Answer, at most 600 words, most important first:
A. The best causal account now, and its strongest rival; what is shown, what inferred. What do 1 and 2 kill?
B. A check on records on disk that separates them in a few CPU minutes; do it, give numbers and the file.
C. The one decisive intervention at FIXED widths (exact arms, contrasts, thresholds, what each account predicts).
D. The head property, computable without accuracy, that should then predict a held-out plan, and why it would beat plain decay rate (DAMP 2608.27513).
E. Which of our statements are not supported.
