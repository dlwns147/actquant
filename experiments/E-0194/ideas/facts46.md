# Newest measurements (01-02 04:5x), without a reading
Step 426 (8K .50, Qwen3.5-4B; each plan's two saved texts replayed under its own schedule up to ONE common deadline an item, the last multiple of 512 before the earliest close or full memory of eight draws; median 2,128 tokens after the first cut; then the answer, up to 1,024 tokens; 158 of 200 items; replayed log-probs equal the original ones exactly).
| plan | agreement of the two answers | right at the deadline |
|---|---|---|
| method, every write | 50.0 | 64.9 |
| our head order | 46.2; method - this +3.8 [-4.4, 12.0] | 64.9; 0.0 [-5.4, 5.4] |
| once in 9 writes | 50.6; -0.6 [-10.1, 8.9] | 64.9; 0.0 [-6.6, 6.6] |
| nothing lowered, above the cap | 51.9; this - method +1.9 [-7.6, 11.4] | 68.4; +3.5 [-2.5, 9.5] |
Maths / puzzles, agreement, mean of the two pairs: -5.2 [-15.7, 5.2] / +6.6 [-4.4, 17.6]. About 30 % of the answers are not finished at 1,024 tokens in every arm (they count as no agreement). Natural answers of the same pairs (step 425, 200 items): right +3.8 (8K + 16K) and +7.2; both draws end +3.8 and +11.5.
Frozen verdict: OPEN; its branch, 16K once (method, our head order), runs now (r5400 to r5403).
Consult c187: after reading each other both models keep agreement only as a judge of whole queues. Price of one unit by agreement: 243 GPU-h a full decision at 64 items, or about 15,000 items a unit to see 1 point. Separation of histories by a unit: dropped by both. J withdrawn. Forecasts 0 and about 0.3 points.
Not examined by either: the gradient of agreement itself, R = E sum_a p1(a) p2(a), one backward pass a history for all 832 units.
The user, 01-02 04:24: "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐".
