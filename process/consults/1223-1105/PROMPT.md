You are a research partner. English, under 800 words. My own view is written elsewhere and not shown. Think from first principles about HOW TO FIND THE ROOT CAUSE; do not propose another list of plan swaps or side probes.

USER'S QUESTION. "Do letter-case slips or 2-bit KV matter? How do we find the fundamental cause?" The user has said repeatedly: stop changing one thing and measuring; explain why.

SYSTEM. Qwen3.5-4B hybrid: 24 gated-delta layers x 32 heads, state S_t = A_t S_{t-1} + b k v^T, A_t = a (I - b k k^T), read o = S^T q; 8 attention layers. State re-quantized after every write to 2/3/4/6/8 bits per head, 7 MB, read-shaped rounding (RSR). KV 3 bit. Tasks: long reasoning (MATH, ZebraLogic), cap 16,384.

THE PUZZLE. At equal bytes and with the same rounding, width plans differ by up to 8 points (and 57 with a bad one), and no error measure ranks them.
  plan (all RSR)   accuracy  MATH (3 seeds)  mean forced KL
  HX1017           89.6      86.4            0.041     layers 10-17 widths came from a cost measured with 8 heads rounded together under a quantized cache; kept after accuracy runs
  HG7              85.5      83.0 (1 seed)   -         same widths as HX1017 in layers 10-17; no accuracy used
  DB7              82.0      69.3            0.044     gradient-type cost (GGA Eq. 8)
  W5S              80.3      62.5 (1 seed)   0.037     replayed output error / residual norm
  exact state      92.4      78.4            0
TOKEN-LEVEL FACTS (free generations, MATH, one seed)
- Finished answers are right 97-99 % in every arm. Differences are almost only in stopping before the cap.
- The right answer first appears at a median of ~700-800 tokens in EVERY arm (loose text match). Median tokens written AFTER it: HX1017 2,894, HG7 2,202, DB7 4,655, exact 5,259.
- p(</think>) at the real close, median: HX1017 0.75, HG7 0.62, DB7 0.64, exact 0.44. Positions with p(</think>) > 0.1 not taken, per answer: 1.05, 0.65, 1.01, 1.59.
- Re-check words per 1,000 tokens: 3.35, 3.79, 5.45, 3.51. Entropy of DB7 is higher at every position; HX1017 is at or below exact.
- So HX1017 BEATS exact on MATH (+8.0 [3.4, 12.9]) by stopping sooner; exact is better on Zebra (94.0 vs 90.1). Compression is not only "damage"; it pushes a decision.
OTHER CAUSAL FACTS
- Making only layers 11, 12, 14 exact gives 75-85 % of the stopping rescue of all layers (older codec; also off benchmark); layers 19, 20, 22 none.
- Error that keeps arriving lengthens; stopping it rescues even 4,096 tokens later. An error with the same size but broken signs behaves differently from RSR (1,025 tokens longer).
- Late forced KL sits in the accumulated state error (restoring the state removes 65-79 % at once), but its size does not rank plans.
- HG7's extra loss is mostly copying keys in the wrong letter case, believed with p ~ 0.85.
TOOLS. Forced replay, exact and quantized rows in one batch, swap of state between rows, injection of another row's SIGNED state error (+ or -) into an exact row, exact mode per layer, free continuation, logits. ~1-4 GPU-h per study. KL / JSD may be used to diagnose but not as the allocation cost; no benchmark-derived choice.

QUESTIONS
1. Are letter-case slips and 2-bit KV worth pursuing for the root cause, or side issues?
2. State the root question precisely. What is the right dependent variable, if not accuracy or KL?
3. Give the strongest two or three competing explanations of why equal-byte plans differ, each with a prediction that the others contradict.
4. Design ONE study that decides between them at the level of mechanism. What is held fixed, what is intervened on, what is read, what pattern means what, what would make it uninformative?
5. How would the answer turn into a width rule that is not another proxy that fails? How would we know early that it fails?
6. Nearest published work to this mechanism that you know (state / cache quantization changing reasoning length or stopping). Say when unsure.
