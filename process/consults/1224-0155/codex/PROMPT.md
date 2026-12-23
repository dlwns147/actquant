You are a research partner. English, at most 600 words. Nothing is decided; my view exists and is not shown. Aim: ROOT CAUSE, at FIXED bit allocations, of why equal-byte state-quantized plans differ in long reasoning.
SETTING. Qwen3.5-4B hybrid (24 Gated DeltaNet layers x 32 heads, S <- g (I - b k k^T) S + b k v^T, 128 x 128 per head), state re-quantized after every token at 2-8 bit per head. One write: M' = (1+a) old + (1+b) decay change + (1+c) entering write + noise. 200 prompts x 2 seeds, cap 16,384; right on 160 maths prompts. "Law" = exact FP32 model with the measured mean a, b, c per head, no noise. a = about -0.04 in every 2-bit head (clipping), about 0 elsewhere; b, c = -0.2 to -0.5 at 3-4 bit.
CLOSED % / RIGHT % / TOKENS
exact 43.8 / 20.0 / 12,278
HX1017 (421 two-bit heads): codec 47.2 / 21.2 / 11,653; codec with b, c cured 50.8 / 25.9 / 11,083; law a, b, c 44.5 / 18.4 / 12,044; law a only 49.8 / 25.6 / 11,082
DB7 (485 two-bit heads): codec 33.8 / 13.4 / 13,191; codec with b, c cured 33.2 / 15.3 / 13,142; law a, b, c 35.0 / 12.2 / 13,505; law a only 44.0 / 20.9 / 12,632; law b, c only: running
W5S (309 two-bit heads): codec 30.8 / 11.2 / 12,977; codec with b, c cured 45.0 / 21.2 / 11,860; law a, b, c 16.8 / 1.6
Paired: DB7 cured codec minus DB7 law a only: closed -10.8 [-14.8, -6.8] (post hoc). HX1017 cured codec minus its law a only: +1.0 [-2.5, 4.8]. HX1017 a-only minus DB7 a-only +5.8 [2.0, 9.8]. HX1017 a-only minus exact +6.0 [2.5, 9.8].
Earlier: DB7's own text to 6,144 tokens carries 0.56 of its gap to HX1017; W5S's text to there is intact. Write error energy at 2 bit about 10 % of the matrix energy, and curing b, c does not change it. W5S has the LOWEST output error of the plans on ordinary text, DB7 a higher one.
TOOLS. Law with any a, b, c per head; the same with injected noise (needs new code: white, or replayed from the codec); real codec with corrected b, c; any head / layer / time window; about 1.7 GPU-h per free arm; recorded states of 100+ texts.
QUESTIONS
1. What do these numbers establish about DB7? List every difference between 'cured codec' and 'law a only', and rank them as the source of the 10.8 points.
2. The cheapest decisive test, predictions, kill. Not an allocation swap.
3. Why can the same loss of old content help in HX1017's heads and do nothing in DB7's? What property of a head would you measure first on records (no GPU)?
4. Is there ONE account covering all twelve arms? State it in equations or say which arm breaks it.
End with a fenced block: DB7 SOURCE / TEST / KILL / ONE ACCOUNT, one line each.
