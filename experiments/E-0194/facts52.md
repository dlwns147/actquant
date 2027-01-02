# Newest measurements (2027-01-02 14:10), no reading of ours
1. Step 432 (read432b.txt, kor432.txt; Qwen3.5-4B, .50): the method with its state left at 8 bit (one head of 768 excepted), same KV cuts, same last token, same seeds and slots, above the cap; texts are the same up to the first state cut (16 of 16 texts that end before it are alike).
| cell | state at 8 bit | the method | difference, 95 % | ended |
|---|---|---|---|---|
| 8K maths + puzzles, 200 items x 4 draws | 58.0 | 60.5 | -2.50 [-5.50, 0.50]; maths -1.10 [-5.49, 3.30], puzzles -3.67 [-7.80, 0.46] | -3.12 [-6.12, -0.12] |
| KOR logic, 208 items x 2 | 52.2 | 52.6 | -0.48 [-3.37, 2.16] | +1.4 |
| counters, 100 texts (step 399), lines | 45.3 of 100 | 45.6 | -0.25 [-1.31, 0.79] | |
Right among texts both arms ended: +0.98 [0.00, 2.31] on maths + puzzles, 0.0 on KOR. Of 784 draws open at the first cut 67 turn right and 87 turn wrong.
2. Ceiling from files: exact state and uncut 4-bit KV, stopped at the method's wall, - the method: +0.12 [-3.00, 3.25] (8K maths + puzzles; other slots).
3. Step 431: net change lost a step .022 / .150 / .472 / .620 / .660 at 8 / 6 / 4 / 3 / 2 bit, slow tenth of heads. Under nearest rounding at fixed 2 and 3 bit heads 720 and 721 (layer 22, heads 16, 17) grow without bound (error 1e16 to 1e18 times the state at 2 bit); stochastic rounding keeps them at .06 to .17. In the real schedule head 721 spends more than 1,024 tokens at 3 bit or below in 359 of 800 draws; under real cuts on 7,500-token texts its error was 11 to 8,700 times its state's square norm.
4. Bytes of a state head with its 8 waiting writes: 19,008 / 14,912 / 10,816 / 8,768 / 7,488 at 8 / 6 / 4 / 3 / 2 bit; a waiting write 264 B (FP8 key and value side); codes alone at 2 bit 4,096 B. A KV block of 128 tokens at 2 bit 589,824 B, of it 65,536 B scales and zeros (.25 bit a value).
5. At the wall at .50 all 64 KV units and 617 to 674 of 768 state heads stand at 2 bit. Unfinished texts at the wall: 37 % on 8K maths + puzzles, 14 % on KOR logic.
6. Step 424: 1,419,264 B freed at the wall (308 tokens) hold right answers of reference texts worth 1.84 to 2.22 points over the three tasks (maths + puzzles 2.4 to 3.0, KOR 0.7), nearly all at 4K.
7. On file: the method - PM-KVQ on a 5-bit GGA+PW state at equal measured peak +5.53 [1.72, 9.52], by reach; choice among four saved orders +0.75 [0.12, 1.50] by content; W4 alone - method inside the wall +1.78 [-1.17, 4.72].
8. Steps 317, 318: (bits, slots) as one menu: KL .902 at 4K and .979 at 8K of the 8-slot form; answers 4K +3.8 [2.0, 5.8] by reach; the joint search over giving slots up last +4.0 [-1.5, 9.5], open; counters none.
9. GPU hours left: about 84 (1,615 of 1,700 used).
