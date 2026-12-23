You are a research partner. Answer in English, at most 900 words, from the facts below; use web search for prior work. Be concrete. Do not assume we have already decided anything.

SETTING. Qwen3.5-4B hybrid: 24 Gated DeltaNet layers x 32 heads, each head a 128 x 128 state S <- a (I - b k k^T) S + b k v^T, read by q^T S. The state is re-quantized after every token (row x column scales, 2-8 bit per head; 2 bit dithered, others plain rounding; the last 8 writes kept apart in a small queue, not rounded). A PLAN gives each of the 768 heads a width at equal total bytes (7 MB). Weights and KV (3 bit) fixed. Goal: a width rule for the state (later joint with KV) with better accuracy on long reasoning (MATH, ZebraLogic, cap 16,384) than published methods; the rule's cost must not use benchmark answers. KL / JSD to the exact model as the allocation cost is not wanted.
Accuracy on 634 items, same codec: plan H 89.6, HG7 85.5 (JSD-based, off limits as the final rule), D 82.0 (gradient-based published cost), W 80.3 (lowest replay output error); exact state 92.4. Most lost items never finish thinking.

FACTS (200 non-benchmark prompts x 2 seeds, free generation, % finished by the cap)
1. Exact 47.0; H 47.2; HG7 45.8; D 33.8; W 30.8.
2. Swapping only the closing probability between plans H and D: 1.2 points; swapping the rest of the next-token law: 12.2.
3. The write error e of one token, against the matrix M it should store: the codec keeps the norm, so M shrinks by eps/2 per write (eps = |e|^2/|M|^2): about 5 % per token in 2-bit heads, 0.2-0.9 % at higher widths; the queue does not shrink. Per head this gain is reproducible across texts (r 0.997). It is about 2 % of the error energy; the rest is uncorrelated with M.
4. Exact state + ONLY the per-head gain (state times 1 + g_h after each write, g_h measured relative to the whole state): gain of H 53.5, of D 40.8, of W 39.0 (W one seed). H - D = +12.75 [9.25, 16.5]; deployed gap 13.5 [9.0, 18.0]. Deployed minus gain-only is about -7 in all three plans.
5. So H's forgetting makes the model finish MORE often than the exact state (+6.5 [2.3, 11.0]); D's and W's less.
6. Removing the shrink from the deployed codec makes the state norm grow without end (generation breaks at about 5,000 tokens).
7. Where the median matrix gain per layer differs: layers 1-3 and 16-23 shrink about 5 % in all plans. Layers 4-6: D 4 %, H 1.4 / 1.1 / 0.3 %, W 1.4 / 0.5 / 0.3 %. Layer 10: H and D 4 %, W 0.3 %. Layers 11-14: D 4 %, H 0.5-1 %, W 0.3 %. Layer 15: H 2 %, D 4.5 %, W 0.7 %. W never shrinks more than H at layer level.
8. On forced text W looks best by every measure (KL, token odds) yet finishes least. State norm blow-ups do not separate finished from unfinished runs of W.
9. A gain-only arm costs 0.25 GPU-hour for 200 prompts. We have about 1,000 GPU-hours.

QUESTIONS
A. What is the most likely mechanism that makes forgetting in some heads help finishing and in others hurt it, given fact 7 (W forgets less than H everywhere in the layer medians and still finishes less)? State what would refute it.
B. The single most informative next experiment, with design, sample size and the decision for each outcome. We do not want one-head-at-a-time or one-layer-at-a-time swapping without a hypothesis.
C. How this becomes a width rule that uses no benchmark answers and is not just "tune a helpful bias". Should the target be the exact model's behaviour or finishing better than it? What is the strongest objection, and how is it tested?
D. Nearest published work (title, link) on (i) quantization as forced forgetting or memory length limited by bits in recurrent states, (ii) deliberate extra decay improving long generation, and what is left unclaimed.
E. What in facts 1-9 is weakest, and the cheapest check.
