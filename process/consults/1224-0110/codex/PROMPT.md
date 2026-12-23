You are a research partner. English, at most 600 words. Nothing is decided; my view exists and is not shown. Aim: ROOT CAUSE at FIXED bit allocations of why equal-byte state-quantized plans differ in long reasoning.
SETTING. Qwen3.5-4B hybrid (24 Gated DeltaNet layers x 32 heads, S <- g (I - b k k^T) S + b k v^T, 128 x 128). State re-quantized after every token, 2-8 bit per head. One write: M' = (1+a) old + (1+b) decay change + (1+c) entering write + noise. 200 prompts x 2 seeds, cap 16,384; right on 160 maths prompts.
CLOSED % / RIGHT %: exact 43.8 / 20.0. Deployed: W5S 30.8 / 11.2, HX1017 47.2 / 21.2, DB7 33.8 / 13.4.
b, c brought to 0 at the same widths (a, noise energy unchanged): W5S 45.0 / 21.2 (+14.2 [9.8, 19.0]: cause of W5S's failure stands), HX1017 50.8 / 25.9 (against exact +7.0 [2.8, 11.3]), DB7 33.2 / 15.3 (-0.5 [-4.0, 3.0]: another cause).
EXACT model with a plan's deployed law (a, b, c), NO noise: HX1017 44.5 / 18.4, DB7 35.0 / 12.2, W5S 16.8 / 1.6 (harsher than its codec).
MECHANISMS measured: 3-4 bit: a token's change is 5-20 times smaller than the grid step; lost share per head predicted from the changes against the local step, no constants (rank r 0.92-1.00). 2 bit: a = -0.04 per write in every 2-bit head of every plan, all of it from clipping of the 6-8 % largest entries at the grid's edge. 2-bit heads: DB7 485, HX1017 421, W5S 309. Widening the 2-bit range x1.25 removes a but the state runs away in closed loop (noise is kept and refitted).
Same exact-written text, closed within 1,024: exact 50.5, HX1017 63.3, DB7 44.9, W5S 26.5, W5S with b = c = 0 53.6.
TOOLS. Exact model + any a, b, c per head (no noise), or + injected noise; real codec with corrected b, c; per head / layer / time window; free arm 200 x 2 about 1.2 GPU-h; about 8 GPU-h left before a review.
QUESTIONS
1. What caused DB7's failure, as far as the data say? The single cheapest test, predictions, kill.
2. Why does HX1017 leave EARLIER than exact even with b = c = 0? Rivals and the cheapest test that separates them.
3. If old-content loss is DB7's cause, why does the same per-head loss in 421 heads of HX1017 not harm? What benchmark-free quantity would tell which heads must not lose old content?
4. What would make these findings more than 'lost updates' (2612.29580, 2610.15709) and scale runaway (2610.15139)? If nothing, say so.
End with a fenced block: DB7 TEST / HX1017 TEST / KILL / NEW OR NOT, one line each.
