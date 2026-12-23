You are a research partner. Answer in English, at most 700 words. Nothing is decided; I do not tell you my own proposal. We look for the ROOT CAUSE why equal-byte state quantization plans differ in finishing long reasoning.

SETTING. Qwen3.5-4B hybrid (24 Gated DeltaNet layers x 32 heads, state 128 x 128 per head, S <- a (I - b k k^T) S + b k v^T; every 4th layer full attention, 3-bit KV over the whole text). State re-quantized after every token, 2-8 bit per head. Plans at equal bytes: HX1017 (best), HG7, W5E, DB7, W5S (lowest replayed output error). Per head one write = (1+a) old + (1+b) decay-change + (1+c) leaving write + noise; a, b, c < 0 (slow update).
KNOWN. (1) This one-write law put into an exact state reproduces the order of finishing of HX1017 / DB7 (LH, LD) but is too harsh on W5S (LW). (2) Forced replay of 4,096 tokens: W5S has the lowest KL, no tilt to re-check words and MORE raw </think> odds than exact, yet it finishes least in free runs. (3) The text W5S wrote up to 6,144 tokens is not damaged: HX1017 finishes it as often as its own. (4) Stored error of the state alone is forgotten in 500-1,000 tokens on forced text.
NEW (320 free runs per plan, 160 maths prompts x 2 seeds, cap 16,384). A 'statement' = a sentence that states the result or says it is correct (regex, runs within 64 tokens count once). An 'exit' = </think> within 1,024 tokens after the last statement. Exit % per statement by its order in the run (1-2, 3-5, 6-10, 11-20, 21-40); statements per 1,000 tokens:
 exact 0.2 1.5 4.4 8.0 4.5 | 0.61
 HX1017 0.7 2.7 5.1 5.0 4.4 | 0.71
 HG7 0.7 3.1 4.8 4.6 4.7 | 0.66
 W5E 0.2 1.1 3.1 1.9 3.2 | 0.67
 DB7 0.2 1.1 3.1 3.9 3.4 | 0.64
 W5S 0.2 1.3 1.7 2.7 1.9 | 0.65
 LH 0.3 3.2 5.1 3.6 3.1 | 0.66;  LD 0.3 0.5 1.4 4.4 6.0 | 0.67;  LW 0.2 0.0 0.3 1.5 0.3 | 0.58
Counts per cell about 600, 700, 800, 650, 200. Log odds of exit per statement, Mantel-Haenszel over item x order: HX1017 - exact +0.19 [-0.15, 0.54], DB7 - exact -0.84 [-1.30, -0.44], W5S - exact -1.25 [-1.78, -0.75], W5E - exact -1.02, HG7 - exact +0.21, HX1017 - W5S +1.47 [1.04, 1.98].
From the same W5S text at 6,144 (296 texts): W5S and HX1017 state the result about equally often afterwards (0.70, 0.82 per 1,000), exit per statement 1.5 % against 3.9 %.

QUESTIONS
1. What does this table say, and what does it NOT say (survivors, item difficulty, the regex, the 1,024 window)? One check on the existing texts that could overturn it.
2. What must the recurrent state do for the exit chance to grow with repeated confirmation, and how would slow update or lost writes break it, in equations if possible? State a rival in which the state is not the carrier.
3. The single most decisive GPU test (each plan costs about 0.7 GPU-h for 100 rows x 16,384 tokens, forced or free; any head / layer / time window can be exact; log-probs of every forced token are saved), with predictions of both explanations and the outcome that kills each. Why would the 4,096-token replays not have seen the effect?
4. If the cause is confirmed: what property of a plan, computable without a benchmark, would rank widths right? Be concrete.
5. Prior work closest to 'the exit chance grows with the number of confirmations, held by an internal counter / progress signal' (hidden-state progress, stopping, recurrent models), with links.
