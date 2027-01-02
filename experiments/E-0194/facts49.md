# Newest measurements (01-02 11:2x), no reading
Step 429, Qwen 8K, maths + puzzles, 200 items x 4 draws, nothing lowered, KV 4 bit, state 8 bit but in E; length ratio against E (98.33 %), ended, right by 12,288:
- E exact FP32 state: mean 9,597 tokens, ended 69.4, right 67.4
- W1 matrix rounded and waiting writes' left vectors re-encoded at every write: x 1.014 [0.994, 1.035], 68.1, 66.0
- R1 waiting writes kept as written (always 8), oldest folded and matrix rounded at every write: x 1.097 [1.074, 1.121], 51.6, 50.0
- W9 waiting writes as written (0 to 8), all folded and matrix rounded once in 9: x 1.033 [1.012, 1.055], 64.4, 62.9
- right among texts both end: R1, W1, W9 against E -0.3, -0.7, 0.0, none shown. Puzzles lengthen more (R1 1.142, W9 1.066, W1 1.031) than maths (1.052, 1.000, 0.997)
Squared read error on recorded inputs, nothing lowered: W9 1, R1 1.9 to 2.5, W1 about 10 (W1 with exact left vectors: as R1). KL on given texts: W9 .38 to .42 of W1. Counters right lines: exact 50.2, W9 49.5, R1 48.5, W1 46.0.
On tokens shared with E's text of the same seed (first about 180 tokens): signed shift of log q(</think>) W1 -0.014 [-0.018, -0.010], W9 +0.006 [0.003, 0.008], R1 +0.023 [0.019, 0.027] nats; entropy W1 -0.0002, R1 +0.0004 [0.0001, 0.0007].
Falling widths, .50, once in 9 - every write: new seeds -6.75 [-12.0, -1.5] right, four draws -7.0 [-10.5, -3.5], ended -8.0; added by the falling widths beyond the same gap with nothing lowered -3.5 [-8.5, 1.5].
Published: nearest rounding of the whole state makes five of six hybrids reason longer (2611.12127); stochastic rounding (2611.01864, 2612.29580); on Falcon-H1R counters stochastic - nearest +1.6 [0.2, 2.9].
Budget: about 92 GPU-h left, 8 free cards.
