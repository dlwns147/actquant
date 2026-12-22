You are a research partner. English, under 700 words. Judge from the facts. My own view is written elsewhere and not shown.

SETTING. Qwen3.5-4B hybrid; 24 gated-delta layers x 32 heads, a 128x128 recurrent state per head stored in 2/3/4/6/8 bits after every write (7 MB total), read-shaped rounding (RSR) fixed. Wanted: per-head widths from a benchmark-free cost. Accuracy (634 long-output items, MATH + ZebraLogic, cap 16,384) is the verdict only. Charter excludes KL / JSD to the teacher as an allocation cost (diagnostic only); plain first-order gradient costs were tried and lost. No layer lists chosen by hand.

THREE PLANS, same bytes, all with RSR:
  plan     accuracy  mean forced KL  KL 0-1,024  KL after 3,072
  HX1017   89.6      0.041           0.026       0.047      (measured single-head output JSD + DP; layers 10-17 rebuilt after accuracy runs)
  DB7      82.0      0.044           0.035       0.046      (DP on the published GGA Eq. 8 cost)
  W5S      80.3      0.037           0.016       0.047      (DP on the replayed recurrent error of each head's delivered layer output under RSR, 1,024 writes, divided by residual-stream norm)
Exact decode state: 92.4. A cost without the residual norm: 32.5.
Mean bits by layer 0..23:
  HX  4.8 3.4 3.3 3.4 3.6 3.6 3.3 3.2 3.3 2.7 2.8 3.2 3.4 3.1 3.0 2.8 2.2 2.3 2.3 2.2 2.2 2.4 2.2 2.3
  DB7 4.7 3.3 3.2 3.2 3.6 3.2 3.5 3.5 3.4 3.2 2.7 3.0 3.0 2.6 2.6 2.8 2.4 2.1 2.3 2.2 2.2 2.5 2.3 2.5
  W5S 5.2 2.6 2.6 2.6 3.0 3.3 3.2 3.8 3.5 3.2 3.6 3.6 3.6 3.5 3.3 3.0 2.4 2.2 2.3 2.3 2.2 2.5 2.2 2.4
Heads at 6 or 8 bits by layer 0..15:
  HX  18 7 8 7 8 9 6 4 5 0 3 3 5 1 1 1
  DB7 18 8 6 7 10 7 9 8 5 3 2 4 5 1 1 1
  W5S 20 0 0 1 2 2 3 7 2 3 4 4 5 3 1 1
2-bit heads by layer 8..15:
  HX  14 13 17 13 8 12 10 16
  DB7 15 13 23 19 19 20 22 19
  W5S 5 7 6 6 4 5 4 6

CAUSAL FACTS (earlier codecs, before RSR; free generation to the cap, paired)
- Making only layers 11, 12, 14 exact gives 75-79 % of the rescue of making all layers exact; layers 19, 20, 22 give 0. Holds on non-benchmark prompts (85 %).
- One width step up in layers 10-14 with extra bytes: +33 points of rescue. The same step paid for by the 6/8-bit heads of layers 0-6: 0.
- Error arriving, not error present, drives the lengthening; stopping it 4,096 tokens later still rescues.
- Restore probe at token 3,072 (forced): state holds 65-79 % of the KL at once, attention cache 0-16 %; error regrows over thousands of tokens, slowest in W5S.
- Mean forced KL has now failed to order free generation twice.
- 127 of 768 heads have width curves that invert late (more bits, more accumulated error).

QUESTIONS
1. What do the 6/8-bit heads of layers 1-6 probably hold that a mean replayed output error over 1,024 writes does not see, and why does mean KL not see it either? Give two or three rival explanations with different predictions.
2. The cheapest single experiment (existing tools: equal-byte plan swaps, exact-state rows per layer or head, forced replay, free generation) that separates them. State the reading rule. Not a sweep.
3. If your leading explanation holds, what benchmark-free cost follows from it? Say what in it is new against published state / KV mixed-precision work, or say nothing is.
4. Should this line get more budget now, or should HX1017 / DB7 widths be frozen as they are and effort go to the joint KV x state plan (KV 2 bit costs 3.6-5.4 points; RSR gives +5.8 / +12.2)?
