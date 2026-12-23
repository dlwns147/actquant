You are a research partner. Answer in English, at most 900 words, from the facts below; use web search for prior work. Be concrete, and say what you are unsure of. We have not decided anything.

SETTING. Qwen3.5-4B hybrid: 24 Gated DeltaNet layers x 32 heads, each head a 128 x 128 recurrent state S <- a (I - b k k^T) S + b k v^T, read by q^T S; every 4th layer is full attention with a 3-bit KV cache over the whole history. The recurrent state is re-quantized after every token (2-8 bit per head; last 8 writes in an FP8 queue). Plans HX1017, HG7, DB7, W5S, W5E give the 768 heads different widths at (nearly) equal bytes. Same rounding rule everywhere. Goal: a width rule computed without benchmark answers that beats published methods on long reasoning; and first, the ROOT CAUSE of why one plan is better.

The owner of the project asks: "how can the root cause be found?" and rejects changing one part after another and measuring accuracy. All tests so far go forward: name a property of the write error, impose it, look at finishing.

FACTS
# E-0191 facts (12-23 14:15). All plans 7 MB, W4, KV 3 bit, same rounding (RSR); off-benchmark prompts unless said.
Aim: the cause that makes equal-byte width plans differ, in a form that can price widths WITHOUT benchmark answers. Not wanted: an output penalty on tokens, KL / JSD variants as the allocation metric (CHARTER 3), one more list of plan swaps.

| plan | 634 items | MATH | unfinished, 200 prompts x 2 | forced KL | cue shift from exact | </think> shift | entropy shift |
|---|---|---|---|---|---|---|---|
| exact state | 92.4 | 78.4 (3 seeds) | 56.0 (1 seed) | 0 | 0 | 0 | 0 |
| HX1017 | 89.6 | 86.4 (3) | 53.0 | 0.040 | -0.25 | +0.50 | +0.004 |
| HG7 | 85.5 | 83.0 (1) | 55.2 | 0.040 | -0.15 | +0.34 | +0.004 |
| DB7 | 82.0 | 69.3 (3) | 67.5 | 0.042 | +0.24 | -0.12 | +0.016 |
| W5E | - | - | 68.8 | 0.023 | 0.00 | +0.30 | +0.003 |
| W5S | 80.3 | 62.5 (1) | 69.2 | 0.028 | 0.00 | +0.42 | +0.005 |
Shifts are log-odds on 32 identical maths texts of 4,096 tokens (results/step2.json, step2c.json); CI half-widths about 0.08 (cue), 0.2 (</think>). HX1017 was kept after accuracy runs; HG7 (joint cost under KV 3 bit), DB7 (gradient, GGA Eq. 8), W5S (replayed output error / residual) used no accuracy.

1. Mixing two plans token by token (step 1): closing probability h carries 1.2 [-1.0, 3.6] of the 13.5-point closing gap HX1017 - DB7, the other tokens r 12.2 [8.8, 15.9]. First place where either plan could close: r_H 214 / 400 paths, r_D 163.
2. Only the MASS of re-check cues (Wait, Actually, ...) swapped inside r (step 1b): 4.0 [1.4, 6.8] of 11.2 while the cue frequency moved 80 %; a matched neutral word set 0.0 [-3.2, 3.2]. Two thirds of the gap is elsewhere in r.
3. DB7's cue shift disappears with layers 11, 12, 14 exact (0.241 -> 0.009); layers 0-9: no change; 19/20/22: small. HX1017's comes from 10-17 but with 11/12/14 exact it grows (-0.37): layers push against each other. Neutral-word shift -0.11 to -0.16 in all plans.
4. Step 2b: stored error is forgotten in 500-1,000 tokens; the lasting shift comes from error renewed at every write (DB7 +0.22 [0.13, 0.33], HX1017 -0.19), not from KV / conv history (0.01). Sign constant in time, opposite between the plans. Adding HX1017's stored error with reversed sign reverses the shift (odd -0.22, even +0.02).
5. W5S and W5E look closest to exact on others' text, yet do not finish. Their free text shows nothing odd in repeats (8-gram repeats 0.29 against 0.28 for HX1017), literal loops (0), cues (6.2 per 1,000 at the end against 6.3; DB7 8.2) (code/free191.py). W5E = W5S with 43 early heads at DB7's widths.
6. Finished answers are right in 96-100 % of cases in every plan on MATH. Right answer first written at ~700-800 tokens in every plan.
7. Zebra and MATH react oppositely to KV 2 bit across plans (E-0190 log 11:36).
Failed as width costs: absolute and residual-scaled output error, gradient Eq. 8 variants, KL, single-head JSD with exact KV, cue odds (2c).
Tools: two-engine mixer with any split of the law; exact state per layer from any token; state copy / injection; per-token recorder; forced replay ~5 min per 128 rows x 4,096.
Nearest published: 2606.00206 (weight quantisation, cue tokens), 2612.29580 (bf16 state, slow heads, lost decay), 2611.12127 (stochastic rounding removes bf16 lengthening), 2611.37751 RTAQ, 2610.19934.
Questions for the authors: what single mechanism covers BOTH DB7 (cue shift) and W5S (none), and what cheap intervention separates it from its strongest rival?

# Added 12-23 19:05 (after steps 3-10b; numbers = % finished by 16,384, 200 non-benchmark prompts x 2 seeds)
Deployed: exact 43.8, HX1017 47.2, HG7 45.8, DB7 33.8, W5E 31.5, W5S 30.8. Finished AND right, 160 maths: 20.0, 21.9, 21.6, 13.8, 12.8, 11.2.
8. Text, not reader: the exact state reading W5S's own text expects closing at 0.27 [0.08, 0.73] of the rate on HX1017's text. In unfinished texts it expects almost no close (0.006-0.039 per 16k tokens).
9. No trap: unfinished runs are not runs whose state blew up.
10. One write: 2-bit heads lose old content at 4 % per token (kept 0.60 / 0.42 / 0.28 after 16 / 32 / 64 tokens, then flat ~0.25). Slow heads (> 2 bit) keep old content whole for 256 tokens, but lose ~1/4 of each new write and of the decay (published: 2610.15709, 2612.29580). 87-98 % of the error energy is unsystematic.
11. Gain-only (exact state x per-head shrink): HX1017 53.5, HG7 49.5, W5E 46.2, DB7 40.8, W5S 38.2. Gaps agree with deployed among four plans, not with W5E (forecast failed). Block test: HX1017's stronger forgetting in layers 7-10, 15, 16 carries 11.0 [7.5, 14.8] of its 15.3 over W5S; layers 4-6, 11-14 carry 0.0 of DB7's loss.
12. W5S -> W5E: 43 slow early heads go from ~60 % of updates lost to ~5 %; deployed finishing +0.75 [-3.0, 4.5].
13. Running: the linear law of a write (old content, decay, new write apart) in the exact state for all five plans.
Never examined: WHICH information in the state is lost when a run goes on without end, and at which point of the text.

# Added 12-23 20:50
14. Linear law of a write (old content, decay, new write; exact otherwise), all five plans, % finished: HX1017 44.5, HG7 42.5, DB7 35.0, W5E 18.2, W5S 16.8 (deployed 47.2, 45.8, 33.8, 31.5, 30.8). Right order; W plans about 14 points too low. HX1017 - DB7 matches in total (9.5 vs 13.5) but not in time: on maths the law opens the gap before 6,144 tokens, the deployed runs more than half of it after.
15. HANDOVER. Plan P writes the text to token t; HX1017 (deployed) then reads that text from the start (its own quantized state, same KV bits) and goes on with a fresh seed to 16,384. % finished:
| writer to t | t=512 | 2,048 | 6,144 | P to the end |
|---|---|---|---|---|
| HX1017 (sham) | 47.2 | 46.0 | 46.8 | 47.2 |
| DB7 | 45.0 | 42.8 | 39.5 | 33.8 |
| W5S | 46.5 | 48.5 | 47.5 | 30.8 |
Share of the gap lost by 6,144: DB7 0.56 [0.38, 0.75]; W5S -0.03 [-0.26, 0.15].
Texts still open at 6,144, maths: W5S goes on 10.1 % finish / HX1017 goes on 29.7 % (296 texts, +19.6 [14.6, 25.0]); DB7 goes on 16.2 / HX1017 20.9 (297 texts, +4.7 [1.3, 8.2]). At 512, maths: W5S 16.9 / 34.4; DB7 22.2 / 31.6.
16. The per-write loss of a head is the same on maths, puzzles, prose, code and talk (medians within 0.82-1.10 of maths but one number, head-by-head r 0.92-0.99).
17. Coefficients: the W plans have the fewest heads that leak old content (260 against 373 HX1017, 438 DB7) and slow the update of the others as much or more.

TOOLS. Exact state or any plan per layer / head from any token; state copy and injection at any token (state built by one plan, run continued by another); rollouts from any prefix, 200 rows at once, about 0.35 GPU-h per 200 rows to 16,384; about 15 GPU-h left in this investigation, more on request.

QUESTIONS (at most 700 words)
A. What does the handover table establish and what does it NOT? Name the strongest alternative reading of the W5S row.
B. The next experiment: smallest set of arms that finds the next link for W5S and for DB7. Exact arms, sample size, cost, and what each outcome makes us conclude.
C. What do DB7 and W5S together demand of a width cost that uses no benchmark answers? Could one term do it?
D. Nearest published work that separates damage in the written text from damage in the running state (or model switching mid-trajectory), title + link, and what is new here.
