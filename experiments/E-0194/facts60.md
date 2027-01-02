# Facts for round i61 (measured 2027-01-02 19:30; no reading of ours). Earlier facts: facts55 to facts59.md
STEP 443, Qwen3.5-4B, counters, cap .60, 100 texts, one draw, same widths, order of cuts, bytes, seeds; only the state's WRITE RULE differs by head. W1 = the matrix re-coded at every token (the oldest of 8 waiting writes folded); W9 = 8 waiting writes fill, all fold once in 9 tokens. % right of 720 lines:
| arm | heads under W9 | right | - W1 everywhere (47.0) | share of lines written | texts that stop before the last line |
|---|---|---|---|---|---|
| Of | all 768 | 50.7 | +3.71 [1.85, 5.58] | 97.7 | 5 |
| Gs | all but the slowest 77 | 49.4 | +2.38 [-0.07, 4.70] | 90.9 | 37 |
| Gp | all but 77 random (same count a layer, none of the slowest) | 51.1 | +4.07 [1.85, 6.24] | 99.2 | 4 |
| Gr | the slowest 77 only | 48.3 | +1.27 [-0.75, 3.34] | 89.8 | 41 |
| Ch | the 98 structure heads of step 225 only | 46.1 | -0.92 [-3.11, 1.19] | 90.8 | 35 |
| Cc | 98 controls: same layers, half lives matched | 49.9 | +2.95 [0.67, 5.20] | 91.4 | 33 |
W1 everywhere: 87.5 written, 57 stop early.
- Gs - Gp -1.69 [-3.61, 0.13]. Ch - Cc -3.87 [-6.29, -1.47]; lines both wrote -3.68 [-5.53, -1.85]; both halves of the texts -3.6, -4.2; by quarter of the text -2.2, -4.9, -6.0, -2.4.
- Forecasts before the run: lead Ch +1, Cc +0.5, Gs +2.5; Codex's split expected Ch above Cc. Six arms against one base, one draw; the sign of Ch - Cc was not predicted by anyone.
- The 98: third quarter of half life (ranks 384 to 575 of 768), those our old price ended at 3 bit at N8 .60. At 3 / 4 bit from the start they cost puzzles -36.5 [-44.5, -29.0] / -24.5 [-31.5, -17.5] points (step 225, other texts). On the counters at .60 the present method cuts them late: first cut at new token 12,033 (median), end widths 8/6/4/3/2 bit = 26/36/32/3/1 heads; controls 7,425 and 15/25/28/20/10. So most of their W9 loss arises at 8 bit. At 8K .50: first cut 8,282, 63 of 98 end at 2 bit; controls 6,362, 79 of 98.
- W9 everywhere on 8K maths + puzzles .50 inside the method: -7.0 [-10.5, -3.5] over four draws. With nothing lowered W9 - W1 -3.1 [-7.5, 1.1]; puzzles 82.8 against 86.5, maths 39.0 against 41.5; exact state 89.4, 40.9.
- Waiting writes are held as FP8 v + BF16 k in both rules. Under W1 the last 8 writes always wait; under W9 0 to 8 wait.
- The engine takes any head set for W9 at equal bytes. About 67 GPU-h left. One 8K draw of 200 items is about 1 GPU-h, one counter arm .4.
