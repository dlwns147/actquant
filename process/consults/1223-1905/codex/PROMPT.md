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


TOOLS. Mixer of two engines token by token; exact state per layer or head from any token on; state copy and injection at any token; rollouts from any prefix in any state (200 rows at once, about 2,500 tokens/s per GPU, 8 GPUs, about 1,000 GPU-hours left); forced replay with per-head records.

QUESTIONS
A. What does 'root cause' have to mean here, as a chain of links from a bit width to an unfinished answer? Which links are established by the facts, which are missing?
B. Design the search that finds the missing links with the fewest assumptions. Exact procedure, sample sizes, cost, and what each outcome would make us conclude. Include how it would tell a few decisive moments from a slow drift, and correlation from cause.
C. The strongest reason your design could give a wrong or empty answer, and the pilot (under 1 GPU-hour) that would show it.
D. Nearest published work for this kind of causal localisation in reasoning traces and in recurrent states (title, link), and what would be new.
E. How the found cause would become a width cost free of benchmark answers.
