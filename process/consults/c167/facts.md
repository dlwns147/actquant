# Facts, round 5 (12-28 21:0x). Raw; limits said. Earlier facts: ../c165/facts.md (same model, method X, rules of the user); the round-4 answers: ../c165/*/answer.md
Fork = same given prefix, then free text, no memory limit, KV 4 bit, all other heads 8 bit, heads cut ALL AT ONCE at the fork, paired seeds, 2 continuations; right %, difference to 'nothing lowered' [95 %].
Half life = tokens after which half of a head's old content is replaced by its own decay and erase (8-bit law replay, 16 calibration texts). Quarters of 192 heads: A 0.7-4.9, B 5-15, C 15-79, D 80-784 tokens.
A write loses of OLD content: 2 bit 4.45 % median, 3 bit .07 % with the deployed correction (.46 without).
## CALIBRATION items (100 competition maths train, 100 generated puzzles; fork at 2,048, up to 8,192 more). Nothing lowered: maths 22.0, puzzles 47.0
| cut | maths | puzzles |
| A to 2 bit | -0.5 [-5, 4] | +6.5 [-0.5, 13.5] |
| B to 2 | +1.0 [-3, 5] | 0.0 [-6, 6] |
| A + B to 2 | -1.5 | +3.5 |
| C to 2 | -4.0 [-8.5, 0.5] | -45.5 [-54, -37] |
| C to 3 | -3.0 [-7.5, 1.5] | -39.0 [-47, -31] |
| D to 2 | +47.0 [38.5, 55.5] | -32.0 [-39.5, -25] |
| D to 3 | +5.5 [0.5, 10.5] | +5.5 [-2.0, 13.0] |
| W: 162 slow heads (32 tokens and more) that X's price calls cheap, to 2 | +52.0 [44.5, 60.0] | +3.5 [-3.5, 10.5] |
| V: the 175 slow-half heads X's price stops at 3 bit (98 of C, 77 of D), to 3 | 0.0 [-4.0, 3.5] | -41.5 [-49.5, -33.5] |
W was named from calibration half lives and X's price before any output. Puzzles that end after W: 78 % right (more end, more of them wrong), V 39 %, nothing 100 %.
## BENCHMARK items (diagnosis only; fork at 6,144). Nothing: 27.0 | 52.0. X's last widths, all heads: 64.0 | 3.0. Same with every slow-half 2-bit head (203) at 3: 27.5 | 6.5. Same with W at 3: 26.5 | 9.0. ONLY W to 2: 71.5 | 43.5.
## Price X (half squared first-order effect on later log-probs, a token), summed: A 2 bit .0001, 3 bit .00003; B .010, .0014; C .188, .0159; D .262, .0083; W .012, .0031; V .366, .0146. It ranks what hurts puzzles rightly; it has no sign, so W's +52 counts as a small harm.
## What X does with them at .50: memory full is the only trigger. A cut to 2 bit at median .32-.48 of the length limit; B .87-.93; C, D .92-1.0. V ends at 3 bit, W at 2 bit. Holding V at 8 bit instead costs 1.79 MB (390 tokens of 2-bit KV); W at 2 bit from the start frees 1.87 MB; the length wall at .50 is 4,592 / 11,360 / 22,970 tokens.
## Accuracy, main table (X | PM-KVQ on 8-bit state | PM-KVQ on a fixed GGA+PW state of mean 4 / 5 / 6 bit): .50 4K 64.2 | 28.0 | 47.5 / 47.8 / 45.8; .50 8K 58.2 | 34.8 | 40.0 / 44.2 / 45.5; .60 4K 75.2 | 50.8 | 67.5 / 75.2 / 69.8 (X only TIES mean 5); .60 8K 66.5 | 62.8 | 56.5 / 62.0 / 60.2 (open).
X maths / puzzles at .50: 4K 62.0 / 64.6; 8K 39.6 / 73.9; 16K 41.5 / 89.5. Ended texts 97 to 100 % right everywhere; misses are unfinished.
## Round 4's agreed form (value = retention lost by age x a signed curve - noise) is contradicted for C (harm without lost retention) and by the split of D into W and V (same half life, opposite effect).
## Since round 5
- Round 5's signed first-order effect on given texts' log-probs, checked on 32 texts: no sign in any quarter (W at 2 bit -.0002 [-.0007, .0003] nats a token). On text drawn from the model itself its expectation is 0.
- The replacement, covariance of right / wrong with the first-order effect (policy gradient), is REJECTED BY THE USER: "that uses the right rate directly". Accuracy may only be the verdict. No labels, no grading, no right-against-wrong pairs, no reward in the score, also not on calibration items.
- The gain is beyond the original: an EXACT 16-bit state gets 29 points fewer maths right than a good 7 MB plan (puzzles equal). So closeness to the original (KL, NLL, state error) cannot by itself call the cut a gain.
- Correction: a 3-bit write loses .14 % of old content (median) in quarter C, .49 % at the 90th percentile, 1.3 % at most.
- Running: X with W at 2 bit from the first new token, .50 and .60.
