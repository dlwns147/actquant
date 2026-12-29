# Facts for the question (12-29, step 275)
LIMITS SET BY THE USER: units are ONE STATE HEAD (8/6/4/3/2 bit) and ONE KV HEAD'S K or V (4/3/2 bit). Token positions / KV blocks are NOT considered now, not even as a ceiling test. No grouping, no forgetting recipe, no right / wrong labels in the score (also not on calibration), no score made of "the text ends". Caps .50, .60 of the memory with nothing lowered at the target length. Aim: a better score, method, solution, measured to be better than X; not a claim.
X = our method: price of a unit = max(mean I, mean S^2) / 2 a token (first-order effect of its rounding error on later log-probs, 32 calibration texts, 2,048 tokens after a cut); at full memory the cut with least damage a byte freed; state and KV in one queue.
RIGHT % (maths / puzzles; X, strongest rival = PM-KVQ on a fixed GGA+PW state, best of mean 4 / 5 / 6 bit, or PM-KVQ on an 8-bit state): .50 4K 64.2 / 47.8; 8K 58.2 / 45.5; 16K 65.5 / 54.0. .60 4K 75.2 / 75.2; 8K 66.5 / 62.8; 16K 68.5 / 66.0. There right = the text ended; X's lead is mostly reach.
COUNTERS (own task, output about 7,000 tokens, each line needs an older own value; lines right %): nothing cut 70.6; .50 X 63.3, best rival 52.2; .60 X 70.6, best rival 62.9.
TONIGHT, all on the counters:
- price weighted by need of old content: same cuts to 93 %, set aside (step 271).
- KV price times .25 / 4 / 8 at .50: 62.2 / 60.4 / 58.3 against X 63.3. Keeping KV longer needs a state of 3 to 4 bit early, then lines are left out. One common factor for 4>3 and 3>2 only (step 273).
- KV units shuffled within K and within V: 61.7 at .50, 68.0 at .60 (X 63.3, 70.6). State heads shuffled (other caps): 26 to 37 points lost.
- X's excess recall errors a 100 against nothing cut: 1.0 with 8 or more KV units above 2 bit, 3.6 with 1 to 7, 4.3 with none.
- given texts, X's late state, recall KL left (all KV 2 bit = 1): X's last seven units at 3 bit .69; the 32 V .75; the 32 K .25; all 64 .12. Units chosen on some texts do not carry over; single effects do not add up (their sum is 6 x the whole) (step 274).
- the whole state 8 > 2 bit frees 1,920 tokens of 2-bit KV at any length: 38 / 16 / 8 % of the target at 4K / 8K / 16K.
EARLIER: damage of a state cut builds up over about 1,000 tokens and stays in the state (clean state removes 80 % of the late damage, clean KV 1 %); prices refitted from joint random cuts, time-left prices, early cuts and widths that rise again did not beat X (steps 236, 240, 243, 246 to 254); X and any other order end at the same token at .50.
