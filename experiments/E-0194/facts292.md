# Facts for round i7 (12-30 05:5x): a better score / search than the gradient price, at the level of one state head and one KV head's K or V
Out of scope by the user: token positions or KV blocks, right / wrong labels, ending of the text as a score, pruning of key rows as the contribution, widths above 8 bit, hand-set heuristics.
## The present method X
Price of a unit at width w = max(mean I, mean S^2) / 2 over 32 calibration texts, 2,048 tokens after a cut: gradient of the log-probs x the codec's REAL write error, added up over writes; units added up; queue: least price a freed byte whenever memory is full. State 8 6 4 3 2 bit, KV 4 3 2. It ranks well where damage is small and beats GGA+PW's DP by 30 % KL at 6 MB in our codec; state heads shuffled cost 20 to 37 points on content.
## Tried in place of it (held-out texts unless said)
1. One-head JSD / KL measured directly (E-0118, E-0128): plans were worse in answers than the gradient's at equal bytes, though better in JSD.
2. Prices fitted to KL of random JOINT cuts of many heads (steps 236b, 240b, 243): better only at one full 8 MB jump (-29 %, refit -4.5 %); at 2 to 6 MB +18 to +339 % KL; on real gradual queues +6.1 % [4.8, 7.6] and with tokens left +4.1 %: dead. The queue picks what the fit prices too low.
3. Damage growing after a cut priced as a curve (step 196): no gain in 12 of 12 splits. Tokens weighted by need of old content (271b): queue moves less than noise. KV prices on a KV already at 3 / 2 bit (275): at most 1.5 % gain; THE STATE STAYED EXACT in that test.
4. Whole-text KL of free text, chance of ending, fork entropy, closing hazard: orders whole plans, cannot price a unit.
5. One common state / KV rate x .25, 4, 8 (273): none better.
## Where X still loses (new)
Interleaved counters, cap .50, 100 texts, share of written lines that are right, by 128-token block: nothing cut 57 falls to 52 between tokens 5,000 and 6,285; X 51 falls to 33. In these ten blocks X sends hundreds of state heads down, 241 to 2 bit in the last block; at its end 623 heads are at 2 bit, 140 at 3, 5 above, all KV at 2 bit; its first-order price is then 46 m nats a token.
At the same bytes another plan (heads at 3 to 8 bit with 48 to 112 of 128 key rows, first-order price 3.9 m nats) writes 39 % right: priced 12 times cheaper, measured nearly the same. Going on from X's end with more cuts priced .1 to 7 m nats: 33 falls to 19, 12, 7, 5 %. So a price taken with every other head exact does not hold when most heads are at 2 bit (or X's own last cuts go on doing damage: run r3759 decides between them, not read yet).
Damage of a low-bit state grows after a cut (25.8, 37.9, 43.1, 66.0 m nats per 512 tokens). At 4 bit noise raises the refitted scale 3.2 to 3.5 x in some heads (known: 2610.15139). Three tokens hold 37 to 92 % of a text's recall KL: a measured KL of one unit is very noisy.
## Never tested
State prices measured, by gradient or by JSD, from the ACTUAL low-bit allocation the queue has reached (the price path-dependent, taken again as the queue goes down).
