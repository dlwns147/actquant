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

ANSWER
A. CAUSE: why does an 8-bit state of W0 finish LESS than a 3- or 4-bit one? State the mechanism in the write law above (loss a, noise, scale refit, first conversion, correction constants), what each rival cause predicts for: 6 bit from the start; 3 bit begun only at token 2,048; 3 bit for the first 2,048 tokens only, then 8.
B. SCORE: a label-free quantity, exact formula, that would say in advance that W0 gains from early 3 bit, that fast or dear heads do not, and by how much; what is measured, on which texts, its cost for 768 heads. Say why it does not fail as hazard, KL and single-unit free text did.
C. SEARCH: how widths of state heads and KV units over the token count follow from B under the cap, early lowering included.
D. Nearest published work, and what would be ours. If in your view it is only 'forgetting' again, say so plainly.
E. The FIRST test under 3 GPU-hours, numbers that kill it, your forecast.
