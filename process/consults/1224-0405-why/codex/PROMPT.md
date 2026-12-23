You are an independent research partner. Find the ROOT CAUSE of a measured fact; do not propose tuning. Read the files in this folder and, read-only, the project /login2-data/leesangjun/SJ/actquant/rloop (experiments/E-0192/plan.md, log.md, score5.txt; experiments/E-0190/plan.md lines 125-215 and log.md; experiments/E-0191/log.md; experiments/E-0193/plan.md step 5 and step5.txt; E-0128 records; knowledge/literature/). Do NOT open process/consults/1224-0405-why/mine.md (the researcher's own view; we compare after). Run no GPU job; small CPU reads only.

The user's question: "We found the best state bit plan heuristically. Have you found the root cause of why it is best?" It comes before everything else in the project.

Setting: Qwen3.5-4B hybrid, 24 linear-attention (GatedDeltaNet) layers x 32 heads, a 128x128 state per head stored at 2-8 bit, 7 MB total. Best plan HX1017 = a dynamic-programming plan on single-head output change, with layers 10-17 replaced by those of HG7 (built without accuracy from a joint 8-head, KV-on next-token change), chosen after accuracy runs. Equal-byte plans: DB7, W5S, HG7. With the same codec, 634 benchmark items: HX1017 89.6, HG7 4.1 below (24 of its extra errors are the wrong letter case of a key), DB7 82.0. On 200 non-benchmark prompts x 2 seeds: experiments/E-0192/score5.txt.
Main facts to explain:
1. The exact model is not the ceiling: exact + only the per-write loss of old content of HX1017 (LHa) closes +6.0 [2.5, 9.8]; of its corrected version (LUa) +14.5 [10.5, 18.8], right +13.1 [8.2, 18.2]. DB7's own loss of old content (LDa), about the same total size, does +0.2 [-3.5, 4.0]. forget_table.txt gives the constants by layer and head.
2. W5S fails by weak updates at 3-4 bit; DB7 by what its 491 two-bit heads do beyond their mean law.
3. New (step5.txt): 88 MATH items x 3 seeds, natural accuracy: 7 MB HX1017 / KV3 86.4, HX1017 / KV2 67.4, FP16 state / KV3 72.7. Texts still thinking at 14,336 tokens forced to close: 96.2, 92.0, 96.2. FP16 - HX1017: natural -13.6 [-19.3, -8.0], forced 0.0 [-3.0, 3.0].
4. ZebraLogic goes the other way: FP16 state +3.5 (one seed), all of it in texts that end before 9,728 tokens.

Answer, at most 700 words, most important first:
A. Your best causal account of why HX1017 is best, and the strongest rival account. Say what is shown and what is inferred.
B. What records on disk already test between them (name files); do that check if it takes a few CPU minutes and give the numbers.
C. The one or two cheapest decisive experiments at fixed allocation, what each account predicts, and the threshold.
D. What property of a head, computable without accuracy, should separate 'may forget' from 'must remember' if your account holds, and how to test it on a held-out plan.
E. Nearest published work you know or find in knowledge/literature on forgetting in a recurrent state helping generation or stopping, and what would be new.
F. Which of our statements are not supported.
