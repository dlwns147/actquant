You are a research partner. Answer in English, at most 800 words, from the facts below; use web search for prior work. Be concrete. Do not assume we have already decided anything.

SETTING. Qwen3.5-4B hybrid: 24 Gated DeltaNet layers x 32 heads, each head a 128 x 128 state S <- a (I - b k k^T) S + b k v^T, read by q^T S. The state is re-quantized after every token (row x column scales, 2-8 bit per head; 2 bit dithered, others rounded; rounding chosen so errors cancel in future-read directions). The last 8 writes sit apart in an FP8 queue; only the older part, the matrix M, is re-quantized. A PLAN gives each of 768 heads a width at equal total bytes (7 MB). KV (3 bit) and weights fixed. Goal: a width rule for the state (later joint with KV) with better accuracy on long reasoning (MATH, ZebraLogic, cap 16,384 tokens) than published methods; its cost must not use benchmark answers; KL / JSD to the exact model as the allocation cost is not wanted.
Accuracy, 634 items, same codec: H 89.6, G 85.5 (JSD-based, off limits), D 82.0 (published gradient cost), W 80.3 (lowest replay output error); exact state 92.4. Most lost items never finish thinking.

FACTS (200 non-benchmark prompts x 2 seeds, free generation, % finished by the cap; E = W with 43 slow heads of layers 1-6 raised to 6 / 8 bit, extra bytes)
1. Deployed: exact 43.8; H 47.2; G 45.8; D 33.8; E 31.5; W 30.8.
2. "Gain-only": exact arithmetic, whole state times (1 + g_h) after each token, g_h = measured projection of one write's error on the state, per head: H 53.5, G 49.5, D 40.8, E 46.2, W 38.2. Pairwise gaps among H, G, D, W agree with the deployed gaps (all six CIs of the mismatch cover 0; at most 3.8 points). All four gaps with E do not (7-11 points off, CIs exclude 0). The frozen forecast for E was 38.2, so the claim "gain explains plan differences" failed on a held-out plan.
3. g of E and W differ by at most 0.0009 per token in the 43 heads and about 0.0006 in some other slow heads; compounded over thousands of tokens this moved finishing by +8.0 [4.3, 11.8]; deployed E - W = +0.75 [-3.0, 4.5].
4. One write's matrix error regressed on (stored matrix M0, its decay / erase D, the write leaving the queue X): 2-bit heads a = -0.043 (old content lost at 4 % per token), c = -0.05 to -0.06. Heads whose matrix shrinks < 0.3 % per write: b = -0.26 to -0.37 (that share of the decay is NOT carried out) and c = -0.22 to -0.29 (that share of each new write is lost), a about -0.0003. This systematic part is 2 % of the error energy in 2-bit heads, 13 % in slow heads; the rest is uncorrelated.
5. Direct lifetime: content present at a reset is kept at 0.95-1.1 of the exact amount for 256 tokens in heads above 2 bits; in 2-bit heads 0.60 after 16 tokens, 0.42 after 32, 0.28 after 64, then flat at 0.2-0.27.
6. Number of 2-bit heads: H 421, D 491, G 387, W 309, E 309. By layer, W's 2-bit heads are few in layers 5-15; H's shrink is larger than W's in layers 7-10, 15, 16; D's is larger than H's in 4-6, 11-14.
7. Correct and finished on 160 maths prompts: exact 20.0, H 21.9, G 21.6, D 13.8, E 12.8, W 11.2.
8. Forced text (KL, next-token odds) ranks W best; state blow-ups do not separate finished from unfinished runs.
9. Lost updates (arXiv 2610.15709) and failed decay (arXiv 2612.29580) are published. Free generation of 200 prompts x 2 seeds costs about 0.5 GPU-hour per arm; about 1,000 GPU-hours left.
Running now: gain-only factorial, H's gains with W's gains in layers 7-10, 15, 16 / with D's gains in 4-6, 11-14 / both.

QUESTIONS
A. What do facts 2-5 together say about why H wins, and what do they rule out? Is the agreement among H, G, D, W evidence or coincidence?
B. The single most informative next experiment, with arms, sample size and the decision for each outcome. No one-head-at-a-time or one-layer-at-a-time swapping without a hypothesis.
C. If it succeeds, what is the width cost, written as a formula computable without benchmark answers, and what would be new against 2610.15709, 2612.29580, STEPQuant (2609.38169) and any closer paper you find (title, link)?
D. Which of facts 1-9 is weakest, and the cheapest check.
