# Facts for round 9 (2026-12-29 02:1x). Raw, limits said.
Model: Qwen3.5-4B hybrid, 24 recurrent layers x 32 heads (state 128 x 128 a head, decay / erase / add at every token, rounded at every write) and 8 attention layers. State widths 8, 6, 4, 3, 2 bit (a head with its write queue 19,008 / 14,912 / 10,816 / 8,768 / 7,488 bytes); KV head's K or V 4, 3, 2 bit. Goal: a fixed memory cap; as the text grows, lower state heads and KV units one by one so that right answers are lost least.
OUR METHOD X NOW: price of (head, width) = half x max squared first-order effect of the head's error on later log-probs, averaged over all tokens (replays of 2,048 tokens); greedy by damage a freed byte; cuts only when memory is full. It beats published rivals at a cap of .50 (N8: 58.2 right against 34.8 PM-KVQ, best mixed rival 45.5), ties the best one at .60.
## STEP 235. 160 fresh puzzles, answers asked in XML, YAML, CSV, bar list. A set of heads is lowered from 8 bit at token 2,048 and kept there; free answers up to 12,288 tokens. Nothing lowered: 81.2 % right. FK = KL(uncut||cut) summed over the uncut model's own whole text (141 texts, same batch, mean a text); RK the reverse; X = sum of our price over the set. Forecasts frozen before grading.
| set | heads x bit | right - uncut | FK | RK | X | share of X in its 5 dearest heads |
| A fastest quarter (half life < 5 tokens) | 192 x 2 | +.6 | 10 | 10 | .0001 | .40 |
| Y layers 18-23 | 192 x 3 | +.6 | 15 | 15 | .0016 | .26 |
| G slowest quarter (> 80 tokens) | 192 x 3 | -11 | 127 | 136 | .0083 | .18 |
| W slow, cheap by X | 162 x 2 | -12 | 414 | 478 | .0121 | .08 |
| K random | 96 x 2 | -21 | 181 | 244 | .0747 | .71 |
| S random | 48 x 2 | -23 | 89 | 137 | .0207 | .61 |
| Q dear heads of quarter C | 98 x 4 | -31 | 214 | 520 | .0042 | .25 |
| J random | 192 x 3 | -32 | 166 | 320 | .0082 | .39 |
| Z random | 192 x 2 | -37 | 321 | 380 | .1293 | .68 |
| T random | 384 x 4 | -47 | 337 | 828 | .0079 | .38 |
| P = Q's heads | 98 x 3 | -48 | 250 | 546 | .0085 | .21 |
| L all | 768 x 4 | -62 | 800 | 2051 | .0141 | .29 |
| F quarter C (15 to 79 tokens) | 192 x 3 | -62 | 488 | 1269 | .0159 | .35 |
| V slow, dear by X | 175 x 3 | -64 | 344 | 672 | .0146 | .13 |
| U layers 0-5 | 192 x 3 | -67 | 447 | 1217 | .0115 | .48 |
| C quarter C | 192 x 2 | -69 | 844 | 1507 | .1883 | .44 |
| D slowest quarter | 192 x 2 | -78 | 1040 | 1602 | .2619 | .74 |
Spearman with the loss on the eight sets nobody had seen (J K L S T U Y Z): RK .952, FK .905, entropy rise .762, bytes .61, X .05. All 17: .90, .86, .90, .26, .58. Frozen rule: no new form beats plain FK by .1, so the form of the divergence is not a contribution. X was compared after the grading (post hoc). x^.25 a head, summed: .67 unseen.
X lowers 142 of the 192 heads of layers 0-5 to 2 bit in the end, 171 of 192 in layers 18-23; half lives there are alike (quarters 78/36/45/33 and 57/41/36/58).
Costs: one card replays 95 rows (any head set on any text, the uncut row in the same batch) of about 7,000 tokens in about 13 min; 8 cards. A row whose cut is tiny still shows a floor of a few nats a text (bf16 rounding noise grows along a text), size not measured alone; A's 10 may be all floor. The same text in another batch: FK sums differ by 2 to 30 %.
PUBLISHED: KL on the model's own long texts, one cell at a time, summed, knapsack a byte, KV only, fixed plan (LoopKV 2611.04137); greedy KL a byte (KV); cut when memory is full (PM-KVQ 2505.18610, KV); width a state head by squared gradient, fixed (GGA+PW 2610.39931); one uniform width for KV and one for state (2611.38968); decay-ranked state precision (2608.27513, 2609.38169).
USER'S RULES: the contribution must be HOW state and KV are chosen, from a root cause seen in tokens and logits, not a mixture of published methods; no labels in the score; no hand-set heuristics; single heads as units; no added forgetting; answers are the verdict only.
