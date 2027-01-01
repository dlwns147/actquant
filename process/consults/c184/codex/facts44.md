# Newest measurements (01-02 03:50), without a reading
Step 423, D = mean(log q - log p) on each plan's own saved text, from the pair's first scheduled cut to the end, m nats a token, 95 %; nothing coded at all: .03.
| pair, Qwen3.5-4B .50 | D difference (level of the second) | answers, points |
|---|---|---|
| once in 9 - every write, 8K | -2.05 [-2.43, -1.68] (5.7) | -7.25 [-11.8, -2.5]; among texts both ended +0.68 [-0.3, 1.8] |
| method - KV price x 4, 8K + 16K | -1.93 [-2.23, -1.63] (7.6) | +4.5 [1.4, 7.6] |
| method - KV heads permuted, 8K + 16K | -1.80 [-2.09, -1.53] (7.4) | +3.81 [1.0, 6.6] |
| method - PM-KVQ on @5 / @4, 8K | -3.95 / -11.9 (8.3 / 16.5) | +7.2 inside its limit / +19.5 |
| counters: one KV unit at a time - two lots | -1.22 [-1.89, -.52] (6.1) | +2.68 [1.06, 4.25] lines |
| counters: method - PM-KVQ on @5 | -1.37 [-2.31, -.40] (6.9) | +3.55 [1.64, 5.45] |
| counters: KV kept at 4 bit - method | -2.87 [-3.88, -1.85] (8.5) | +2.01 [0.57, 3.41] |
| counters: nothing lowered - method | -4.36 [-5.23, -3.47] (8.5) | +1.02 [-0.23, 2.25] |
| GGA+PW head order - our head order, 8K + 16K | +.59 [.35, .83] (5.0); on given texts the ratio is 1.70 | +3.75 [0.9, 6.6], with new draws at 8K +2.2 [-1.0, 5.4] |
| the same, 4K | +1.95 [1.37, 2.55] (5.5) | -4.2 [-9.2, 0.8] |
| KOR logic: method - @5 / @4 | -3.51 / -17.8 (8.4 / 22.8) | +2.9 [-1.9, 7.9] / +5.8 [0.7, 11.1] |
Frozen verdicts: main FAIL (first row), content PASS (three counter rows). The ending part (binary KL of </think>) is about 0 in every pair.
Pairs both ended inside the same limit at 8K, net right of the method against once in 9, x 4, permuted, @4, @5: -3, +1, 0, -2, +2 (172, 189, 194, 124, 139 pairs).
Codex's J (how well a plan still tells its own text's final answer from others) has not been run; Codex asked for it at once, Claude only if D passes content and fails the first row, which is what came out. Estimated 1 to 3 GPU-h and a replay program.
Coding the 8-bit state at every write instead of not at all costs 3.5 [1.8, 5.3] counter lines, 2.0 [0.2, 3.8] on lines both wrote; once in 9 writes (published) gives 49.5 against 46.0 there.
Step 420: at equal measured peak the method leads PM-KVQ on @5 by +5.53 [1.72, 9.52] on the three tasks at .50, by texts that end.
The user (01-02): only steps in contribution 1 (score, search) or 2 (state quantization under dynamic precision) are progress; no widening of the setting; endings are not credited to allocation unless general over long outputs.
