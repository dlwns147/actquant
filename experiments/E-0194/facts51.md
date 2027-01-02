# Newest measurements (2027-01-02 13:0x), no reading of ours
1. Step 431 (read431.txt): 24 exact-state texts of Qwen3.5-4B, first 6,144 new tokens, same layer inputs, ONE width held from the prompt's end; slow tenth of 768 heads (half life >= 2,979 tokens). W1 = the method's rule (matrix and 8 waiting writes coded at every token), s = stochastic rounding, z = stochastic only at stalled entries (2612.29580 App. E), c = remainder carried in FP32 (ideal, bytes not charged), W9 = once in 9 writes.
| bits | net change of a step lost, W1 | read error of the stored state W1 | W1s / W1 | W1z / W1 | W1c / W1 | W9 / W1 | W9s / W1 |
|---|---|---|---|---|---|---|---|
| 8 | .022 | .0054 | 2.46 | 1.68 | .41 | .21 | .087 |
| 6 | .150 | .043 | 1.78 | 1.67 | .051 | .68 | .10 |
| 4 | .472 | .137 | 2.95 | 2.82 | .018 | 1.10 | .84 |
| 3 | .620 | .218 | 2.27 | 2.38 | .019 | 1.04 | 1.43 |
| 2 | .660 | .229 | 2.81 | 2.86 | .025 | .93 | 2.16 |
Limits: R2 of the signed fit .01 to .38; read error of the stored state, not the read the engine emits; fixed widths.
2. Under nearest rounding at fixed 4, 3, 2 bit a few heads diverge (error over 10 times the state's norm): layer 22 heads 16, 17, layer 19 heads 14, 15, at 2 bit layer 5 head 30 too. W1c: none.
3. The method's own plan, 8K .50 (Og, one row's table): of the 77 slow heads 72 at 8 bit and 5 at 6 bit at token 6,656; 37 / 36 / 4 at 8 / 6 / 4 bit at 10,624; none at 3 bit before 10,880; last cut 11,264 with 0 / 17 / 15 / 17 / 28 at 8 / 6 / 4 / 3 / 2 bit. Mean over all heads 5.96 bit at 5,632, 4.07 at 10,624, 2.36 at the end. At 16K and 4K the same order.
4. Ceiling from saved texts (ceil432.txt; post hoc; step 429's exact-state texts with uncut 4-bit KV, 200 items x 4 draws, same seeds as the method, 60 slots against 100), right inside the method's .50 wall at 8K: exact state 60.6, W1 with nothing cut 59.2, the method 60.5. Exact - method +0.12 [-3.00, 3.25]; maths -4.12 [-9.07, 0.82], puzzles +3.67 [-0.23, 7.57]. Exact - W1 uncut +1.38 [-1.62, 4.38]. W1 uncut - method -1.25 [-5.00, 2.62].
5. On file, counters (own diagnostic, 100 texts, Qwen): nothing coded 50.2 lines, once in 9 with nothing lowered 49.5, every write 46.0, the method 45.0 at .50, 47.0 at .60; once in 9 - every write under falling widths +1.8 [0.2, 3.3] at .50, +3.7 [1.9, 5.6] at .60. Maths + puzzles 8K .50: once in 9 - every write -7.0 [-10.5, -3.5] over four draws; with nothing lowered, by 12,288 tokens, -3.1.
6. On file, Falcon-H1R-7B counters: both parts exact 43.1, coded 39.2; exact state +3.1 [1.0, 5.7]; stochastic rounding +1.6 [0.2, 2.9].
7. On file, Qwen, KL on 8 given texts (steps 373, 394): stochastic / nearest at every width is 1.14 to 51 under either write rule: higher everywhere.
8. Steps 426 to 428: no score outside closeness shows room at .50; a perfect choice among four saved orders of cuts wins +0.75 [0.12, 1.50] by content.
9. GPU hours left: about 90.
