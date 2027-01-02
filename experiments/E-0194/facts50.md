# Newest measurements (2027-01-02 12:00), no reading of ours
Step 430 (experiments/E-0194/read430.txt; hy430.py, read430.py, read430b.py): 72 exact-state texts of Qwen3.5-4B (48 puzzles judged, 24 maths beside, up to 8,192 tokens), all write rules given the same layer inputs; 8-bit state, nothing lowered, nearest rounding.
Rules: W1 = matrix and 8 waiting left vectors re-coded at every token, today's transition on both; A = W1, waiting vectors not coded again; AK = A with the new left vector from BF16 key and beta; R1 = matrix takes transition and write of 8 tokens ago, rounded each token, waiting writes as written; W9 = nine writes folded, one rounding.
State error E regressed on G (the state's answer to a forgetting weaker by one part) and N (to a stronger writing). Slow tenth of the 768 heads (half life from the gate alone >= 2,472 tokens):
| rule | rho (forgetting undone) | omega (writing, minus = lost) | length against exact (step 429) | right |
| W1 | +.140 [.134, .145] | -.164 | x 1.014 [.994, 1.035] | 66.0 |
| A | +.055 | -.082 | not run | |
| AK | +.054 | -.080 | not run | |
| R1 | +.316 [.307, .325] | -.332 | x 1.097 [1.074, 1.121] | 50.0 |
| W9 | +.117 [.112, .121] | -.118 | x 1.033 [1.012, 1.055] | 62.9 |
| exact | 0 | 0 | 1 | 67.4 |
All heads: rho .020, .007, .006, .050, .015. Maths: same signs (.116, .044, .045, .261, .083).
A step, rounding error of the matrix fitted jointly on what the step removes (d) and what it writes (B), slow tenth: W1 r +.0285 s -.0255 (r + s +.003), cosine(d, B) .15; A, AK the same; R1 r +.078 s -.082 (r + s -.0044), cosine .93; W9 r +.020 s -.021, cosine .96. Marginal r of R1: -.006.
Squared state error, median head: W1 .0033, A .0011, AK .0005, R1 .0005, W9 .0003. Stored-state read error, sum: .0067, .0041, .0039, .0057, .0007.
Scores of round i50, all heads, puzzles: PHI 3.4e7, 1.4e7, 1.4e7, 4.2e7, 1.7e6; PSI 328, 171, 160, 348, 30 (same order of rules).
On file against or beside: stochastic rounding of stalled entries only raised KL on Qwen x 1.21 at 8 bit and more at lower widths (step 394); full stochastic rounding on Falcon-H1R +1.6 [0.2, 2.9] counter lines with nothing lowered (step 403), not run on Qwen in answers under the present engine; at lower widths and under falling widths rho and omega are NOT measured. Once in 9 under falling widths at .50 loses 7.0 points to W1 over four draws. Waiting vectors kept as written in W1's rule (A) under real cuts: KL .950 [.886, 1.018] of W1. GPU hours left: about 90.
