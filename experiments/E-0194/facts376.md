# Newest measurements (to 2027-01-01 02:00). Qwen3.5-4B, W4, 200 items (maths + ZebraLogic) x 2 seeds, natural answers, equal cap by ledger, simultaneous intervals. Numbers only
Arms: X = our price + one queue, our state code (write correction, dither at 2 bit, read-shaped rounding RSR), state stored at every write. Op = X's cuts with the rivals' state code (nearest, PW, every write). N = PM-KVQ on plain 8-bit state; A/F, H/E, I/W = PM-KVQ on a GGA+PW state of mean 4, 5, 6 bit (F, E, W with PM-KVQ's integer program; at .50 it has no solution). B = 2611.38968, own state code + PW, error feedback left out.
| cell | X | Op | N | 4 bit | 5 bit | 6 bit | B |
|---|---|---|---|---|---|---|---|
| 4K .50 | 60.8 | 63.2 | 25.0 | 47.8 | 50.0 | 42.8 | 0.0 |
| 8K .50 | 60.5 | 55.8 | 35.2 | 42.5 | 48.2 | 43.2 | 0.0 |
| 16K .50 | 61.0 | not run | 50.8 | 44.2 | 52.5 | 52.0 | 0.0 |
| 4K .60 | 72.5 | 72.5 | 52.0 | 64.5 | 74.5 | 64.8 | 0.0 |
| 8K .60 | 66.0 | running | 61.0 | 52.8 | 65.8 | 62.5 | 0.2 |
16K .60 running. Op - rivals: 4K .50 +38.2 [31.2,45.3], +15.5 [8.8,22.2], +13.2 [5.8,20.7], +20.5 [13.2,27.8]; 8K .50 +20.5 [13.4,27.6], +13.2 [6.1,20.4], +7.5 [0.9,14.1], +12.5 [5.5,19.5]; 4K .60 +20.5 [13.5,27.5], +8.0 [1.3,14.7], -2.0 [-8.6,4.6], +7.8 [0.5,15.0].
X - Op: 4K .50 -2.5 [-8.5,3.5]; 8K .50 +4.8 [-0.8,10.2] (puzzles +9.2 [1.4,17.1], maths -0.5); 4K .60 0.0 [-4.8,4.8].
Not ended, X: 4K .50 all by full memory; 8K .50 37.8 % full memory; 4K .60 27.5 % at the target length, none by full memory; the 5-bit form at 4K .60 25.0 % by full memory. Right among ended 95 to 100 % in every arm. 8K .60 maths, stopped of 182: X 75, 4 / 5 / 6-bit forms 70 / 95 / 76, N 74; puzzles X - 5-bit form +9.6 [3.5,15.8].
Older rows (before the prompt repair): X at .70 73.2 / 66.5 / 70.0, at .80 76.2 / 68.0 / 67.2 (4K / 8K / 16K); PM-KVQ on 8 bit 71.8 / 63.5 / 63.8 and 73.0 / 66.8 / 63.5. No row exists with nothing compressed on these items (asked of the user, unanswered).
Interleaved counters (own diagnostic task, 100 texts), right lines: .50 X 46.8, Op 45.4, N / 4 / 5 / 6 bit 40.4 / 37.7 / 42.0 / 42.1; .60 X 49.4, Op 46.9, 46.4 / 39.4 / 45.3 / 45.8; X with the state stored once in 9 writes: 47.6 at .50, 50.9 at .60; nothing compressed 53.9. Op - rivals at .60: +0.5, +7.4, +1.6, +1.1, only the 4-bit form shown. X - Op at .60 +2.5 [0.9,4.2].
KOR-Bench logic at .50 (208 items, one sample, before the prompt repair): X 51.9, X stored once in 9 writes 54.8, uncompressed 57.7, best rival 50.0.
State code under X's real gradual cuts (KV exact, KL on given texts, 8 texts, .50): at 3,072 tokens / at 7,500 tokens. Rivals' code / ours without correction 1.38 [1.19,1.59] / 1.28 [1.10,1.49]. RSR everywhere, no dither / with dither .95 [.90,1.01] / .88 [.81,.95]. Write correction / none .98 [.90,1.06] / .99 [.89,1.09]. Once in 9 writes / every write, same code .59 [.49,.71] / .39 [.34,.44]. Once in 9: nearest / ours 1.35 [1.24,1.46] at 7,500; KL m nats a token at 7,500: X 2.26, rivals' code 2.94, RSR alone 2.02, once in 9: nearest 1.19, RSR alone .84.
Held widths, Qwen: nearest best at 8 6 4 3 2 bit (stochastic 1.1 to 26 x, dither at 2 bit 1.5 x). Falcon-H1R-7B: stochastic best (nearest about 2 x). Nemotron-3-Nano-4B: nearest at 4 and 3 bit. Cause not tested.
Other hybrids, KL of real queues only: ours / PM-KVQ on GGA+PW with the same rounding .22 to .30 (H1R 8K .50); our head order / GGA's .835 [.772,.963] on H1R (resting on 3 of 8 texts), .78 to .89 on Nemotron, 1.10 [1.00,1.30] on Tiny-R. Answers on H1R: room uncompressed - 4-bit form +7.6 [-0.7,16.1]; two samples of one arm differ as much as two arms; a coupled-draws pilot is running (flip rate about 32 % so far). Nemotron: no room.
Engine: 4K run 1,110 s, of it state cuts 342 s.
