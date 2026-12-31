# Measurements since round i28 (Qwen3.5-4B unless said; right % of 200 items x 2 seeds; same cap by ledger; Op = our price + one queue on the plain state code of the rivals; X = the same with our own state code; N, A, H, I = PM-KVQ on a fixed plain 8-bit / GGA+PW 4 / 5 / 6 bit state; T, F, E, W = the same with PM-KVQ's integer program)
| cell | Op | X | N or T | A or F | H or E | I or W |
|---|---|---|---|---|---|---|
| 4K .50 | 63.2 | 60.8 | 25.0 | 47.8 | 50.0 | 42.8 |
| 8K .50 | 55.8 | 60.5 | 35.2 | 42.5 | 48.2 | 43.2 |
| 16K .50 | running | 61.0 | 50.8 | 44.2 | 52.5 | 52.0 |
| 4K .60 | 72.5 | 72.5 | 52.0 | 64.5 | 74.5 | 64.8 |
| 8K .60 | 66.5 | 66.0 | 61.0 | 52.8 | 65.8 | 62.5 |
| 16K .60 | running | 63.2 | 60.8 | 54.5 | 62.0 | 65.2 |
2611.38968 (own code + PW, no error feedback): 0.0 to 0.2 at .50 and .60.
Split of the .50 lead by the rival's own length limit (98.75 %): Op - H at 4K +13.2 = -0.2 [-7.5, 7.0] inside + 13.5 [9.5, 18.0] beyond; at 8K +7.5 = +0.8 [-6.0, 7.2] + 6.8 [3.8, 10.0]. Op - A inside: +7.2 [0.5, 14.0], +9.0 [1.8, 16.2]. X - H inside at 8K +4.8 [-1.5, 10.8]; at 16K X - H inside +6.8 [0.5, 13.0].
Right answers counted only up to H's .50 length limit, arms with MORE memory (.60), minus H at .50 (95 %): 4K Op -3.2 [-9.5, 3.2], X -1.8, N -2.8, H +3.0 [-2.5, 8.5], I +0.2; 8K Op +5.2 [-0.2, 10.5], X +4.8 [-0.2, 9.8], N -2.8, H +0.5, E +4.0, I +3.5, W +1.2; 16K X +4.5 [-0.2, 9.2], T +4.0, E +2.5, W +6.8 [1.5, 11.8]; beside, 16K X at .50 itself +6.8 [1.8, 11.8]. No uncompressed row exists on these items (asked of the user, unanswered).
Among ended texts 95 to 100 % are right in every arm but the collapsed one. At .60 no text of any arm at 8K, 16K ends by full memory.
Interleaved counters (own diagnostic, 100 texts): Op .50 45.4 against 40.4, 37.7, 42.0, 42.1 (all shown); .60 46.9 against 46.4, 39.4, 45.3, 45.8 (4-bit form only); X - Op +2.5 [0.9, 4.2] at .60. Uncompressed on the same texts 53.9 (another engine).
KOR-Bench logic (208 items, older run, one sample): X 51.9 against 47.1 to 50.0 at .50, 59.1 against 48.6 to 55.8 at .60.
Head order in KL: our price / GGA+PW's cost, equal bytes: Qwen .756 at 4K .50, .902 at 8K .50, 1.00 on counters; Nemotron .78 to .89; Falcon-H1R-7B .65 to .84. In answers on Qwen counters our order - GGA's +0.41 [-0.50, 1.32]. GGA order in the main table with the plain code: never measured.
Rounding rule (step 380): stored-path price stochastic / nearest against measured KL: right side in 9 of 11 unseen cells, median |log2| .54, frozen rule PASS; wrong at Qwen every write 3 and 2 bit (nearest runs away in single heads in the price). Always-nearest is right in all 11; with Falcon-H1R's five seen cells 14 against 11 of 16. Read-shaped rounding / nearest, Qwen, KL: once in 9 writes .93 .58 .51 .52, every write .76 .74 2.22 .87 at 8 6 4 3 bit; not yet priced as a candidate; not measured on Falcon-H1R, Nemotron. Our whole state code in answers over the plain one: +0.44 [-2.31, 3.12] over four cells.
Falcon-H1R-7B: answers by coupled forks, pilot running; stochastic / nearest inside our queue .534 KL.
Not on file: measured peak of the present engine for all arms; an order-free queue (same floor, no score) in the main table with the plain code.
