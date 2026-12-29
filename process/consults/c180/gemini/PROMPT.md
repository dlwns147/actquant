You are one of four blind authors (Codex, Gemini, Claude Opus, Claude Fable). Work from this text; web search allowed for prior work. At most 800 words, plain English, no code.

GOAL (user's): at a FIXED memory limit lower the KV cache and the recurrent state dynamically as the output grows (Qwen3.5-4B hybrid, 24 GatedDeltaNet layers x 32 state heads of 128 x 128, 8 attention layers; weights AWQ 4 bit). The user asks: "why is there still no principled method, score or search of our own?" Wanted: the CAUSE, and from it a score (what is measured, exact formula) and a search. No right / wrong labels in the score, no hand-set thresholds, no mix of published parts.
STATE WRITE: S_new = codec(M + D + E): M = old content after the model's own decay, D = erase, E = new outer product. The codec refits row / column scales at every write and rounds; measured per width: S_new = (1+a) M + (1+b) D + (1+c) E + noise; b, c are corrected at each width (constants a head), a is not. Loss of old content a write (-a): about 4.7 % at 2 bit, .07 % at 3 bit on the 162 heads below, less at 4 bit; noise per write grows about 4 x from 4 to 2 bit. Last 8 writes stay in FP8.
OUR METHOD X: price of a cut = half the squared first-order effect of its rounding on later log-probs (2,048 tokens, given text) a freed byte; when memory is full lower the cheapest unit. All start at 8 bit. Under any such price (positive, additive) lowering before memory is full can never be chosen.
W0 = 162 heads: the slowest-forgetting ones among those X calls cheap (own half life 32 to 784 tokens, median 115; spread over all layers).
NEW RESULTS, 8K texts, cap .50, 400 answers each, right % all | maths | puzzles (an unfinished text is wrong; texts that end are 97 % right):
 X 58.2 | 39.6 | 73.9
 XN: as X, W0 never written at 2 bit: 56.5 | 35.2 | 74.3
 XG: W0 at 3 bit from the first token, ALL ELSE on XN's schedule, freed bytes unused: 71.2 | 54.9 | 84.9. XG - XN = +14.8 [9.8, 19.8]
 XF3: as XG, freed bytes used to delay other cuts: 72.5 | 56.0 | 86.2. XF3 - XG = +1.2 [-2.8, 5.2]
 XF4: W0 at 4 bit from the first token: 70.0 | 55.5 | 82.1
 XW: W0 at 2 bit from the first token: 79.5 | 90.7 | 70.2
 all 573 cheap heads at 2 bit from the first token: maths 85.2, puzzles 49.5
 XP: X with the names of the state heads shuffled (same bytes a token): 46.2 | 52.7 | 40.8
 So: writing W0 at 3 or 4 bit instead of 8 from the start is BETTER, on both tasks, with memory not the reason. 41 of XG's 115 maths closings of the thinking come before any other cut (XN 13). At 4K XF3 73.0 against X 64.2.
OLDER FACTS: cap .80 (almost nothing lowered) gives X only 68.0 (36.8 | 82.1), below XF3 at .50. An unrounded state is not better than low-bit states in earlier runs. On GIVEN text low-bit states do not raise the chance of closing the thinking (hazard); the shorter texts come from what is written. KL to the uncut model orders cuts wrongly here (XG has more KL than XN). Damage of a 2-bit stretch stays in the state of W0, not in the KV. Prices of single units measured from free text cost .4 GPU-h a plan with 2.5 to 3.5 points of error.
Published: faster decay of the state shortens thinking (2611.40077); the user rejects a hand-set added forgetting and does not want arms with added forgetting.

NEW SINCE YOUR LAST ROUND (you and three others answered these facts blind):
1. XF3 at 16K texts (cap .50, 400 answers): 64.5 against X 65.5, -1.0 [-5.2, 3.2] (maths 44.5 / 41.5, puzzles 84.5 / 89.5). The gain at 4K (+8.8) and 8K (+14.3) is GONE at 16K. XW (2 bit) still gains there (+12, maths +46, puzzles -22).
2. Three of you proposed the same score: over free texts, Cov(F, L_h), F = text ends by the deadline, L_h = summed first-order log-likelihood change of the sampled tokens by head h's codec error at width w. ITS NOISE: our price gives Var(L_h): over 9,000 tokens sd(L_h) at 3 bit is .45 (median of the 162). The measured gain is .148 for 162 heads, .0009 a head. Signal / noise a head at 400 texts: .08 (3 bit), .23 (6 bit); 235,000 texts for 2 sigma a head at 3 bit; even the whole set is at .8 or less. So this estimator cannot rank heads.
3. Same expectation with less noise: put the change of a value function in place of the final outcome. V_t = expected tokens still to write (or chance to end in the memory left) after token t; score(h, w) = sum over t of sum over y of [p_cut(y) - p_uncut(y)] V(t, y). An exact V would cut the variance by about the number of tokens. A linear probe on hidden states predicts remaining length (2607.05316, non-thinking 7-8B models). It prices what is WRITTEN, not the closing token.
4. Already dead on file as scores on GIVEN text: closing hazard; forward KL (orders sets the wrong way on maths; best on puzzles, Spearman -.93 with length on eight fresh sets); entropy at unsure tokens (.82 on ten arms, failed on eight fresh sets). Prices of units from free text: 2.5 to 3.5 points error a plan.
5. Running now at 8K, on XG's design: W0 at 6 bit from the start; W0 at 3 bit from token 2,048; 162 FAST heads (own half life 9 tokens, same time of cut in X) at 3 bit from the start. Not read.

ANSWER (at most 700 words; web search allowed)
A. Does the noise count in 2 hold? If wrong, where?
B. Is 3 sound: bias when V is a probe, V(t, y) for tokens not sampled, zero-mean rounding error whose mean effect is second order, drift away from the given text? Give the exact estimator you would use, with its variance, for 768 heads x 4 widths, and its GPU cost. If you know a better low-noise estimator, give that instead.
C. Why is the gain gone at 16K, and what must the score hold to say so in advance?
D. How the score enters the search under the cap (one currency for tokens saved, KV bytes and damage), no hand weight.
E. Nearest published work to 3 (value functions, remaining-length probes, or advantage used to set bits or cache), and what would be ours.
F. The cheapest test that kills it, using recorded replays where possible (we hold per-token log-probs of ten arms and eight fresh sets on given texts, and their free-text lengths); kill numbers; your forecast. Say plainly if you would stop this line and do something else, and what.
