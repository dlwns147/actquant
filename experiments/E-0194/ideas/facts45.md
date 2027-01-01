# Newest measurements (01-02 04:1x), without a reading
Step 425 (saved answers, 0 GPU-h, Qwen3.5-4B .50, maths + puzzles, two draws an item, no labels used in the score). R = share of items whose two draws both end with the same final answer. Rule frozen before the first run. The first run parsed puzzle grids out of the thinking text as well; repaired after its output had been read (answer taken after </think> only), rule unchanged; the table is the repaired run.
| pair | R difference (level of the second) | right | both draws end | items where all four draws end: R difference | only first agrees / only second / items |
|---|---|---|---|---|---|
| every write - once in 9, 8K | +11.0 [5.0, 17.0] (35.5) | +7.2 | +11.5 | +1.6 [0.0, 4.8] (96.8) | 1 / 0 / 63 |
| GGA+PW head order - our head order, 8K + 16K | +3.0 [-1.0, 7.0] (44.5) | +3.8 | +3.8 | +1.9 [0.0, 4.3] (96.1) | 3 / 0 / 157 |
| method - KV price x 4, 8K + 16K | +7.2 [3.2, 11.2] (40.2) | +6.0 | +6.8 | +3.7 [0.3, 7.4] (93.8) | 6 / 1 / 151 |
| method - KV heads permuted, 8K + 16K | +7.0 [3.0, 11.2] (40.5) | +4.8 | +7.8 | +0.6 [-1.9, 3.8] (96.1) | 3 / 2 / 147 |
Pooled: R +7.1 [4.8, 9.4]; items where all four draws end +1.9 [0.6, 3.5]. The frozen bar (all four directions right, both pooled intervals above 0) is met. All four pairs share the method's arm.
Step 423 h (D on own text, counters, pairs whose answers are level): KV one at a time in our order - rival's order -0.01 [-0.74, 0.74] of 6.1 (answers -0.16); GGA+PW head order - ours -0.73 [-1.73, 0.26] of 8.9 (answers +0.20).
Consult c186: one answer picks R as the score (827 to 1,687 pairs to see 3 points, about 34 GPU-h a powered comparison); the other picks J, the margin by which a plan's own text, with the answer forced every 512 tokens, favours its own final answer over other texts' answers (1 to 3 GPU-h on step 423's saved pairs plus a replay program), and calls a search by R too noisy.
Consult c185 (a state code for falling widths, from records): both answers NONE.
The user (01-02 03:54 and after): is a gradient score the end; KL is approximated by a gradient, so is there no wholly different direction. Right / wrong labels may not enter the score (12-28). Endings are not credited to allocation unless general over long outputs (12-29).
