# Facts of 2026-12-30 17:00 (measurements; no reading of them)
Terms. X = the method: price a unit (state head, KV head's K or V), one queue, least damage a freed byte when memory is full. "each" = PW queue folded and the state matrix re-encoded at every write (X, every rival). "fill" = the same 8 queue slots fill, the 9th write folds them, one encoding in 9 writes, 3,840 B a row more charged; parts published (PACE 2610.29545, LeapQuant 2609.38166). F = X's prices under fill; G (called P in answers) = prices taken again under fill. Caps .50 / .60 of the memory with nothing lowered at the target length.
## KL to an EXACT-state row (KV 4 bit, state FP32 never coded), real gradual queues, 40 calibration texts, cap .50, from X's first cut to the reference's first cut
- F / X: 4K .783 [.764, .802], 8K .654 [.621, .678]; last half .812, .725
- G / F: 4K .923 [.901, .946], 8K .969 [.953, .988]. G / X: .723 [.703, .743], .634 [.602, .658]
- before any cut, 8-bit state, m nats a token: each 1.33 (4K texts) and 2.17 (8K texts), fill .83 and .98
- bars frozen before output: F / X <= .90 and G / F <= .97 at one length, not above 1 at the other
## Interleaved counters, right lines (our own task, 100 texts, one sample, given form, no thinking)
420 lines (about 7,000 tokens), earlier: fill - each .50 -1.0 [-3.1, 1.0], .60 -1.1 [-3.0, 0.7]; right 62.3 / 63.3 and 69.5 / 70.6; uncut 8-bit "each" 70.6; uncompressed 72.1.
720 lines (about 12,050 tokens), cap .50, 100 new texts, rules frozen before output:
- gate (uncut ends >= 90 %, right >= 55 %): ends 93 %, right 51.1 %: NOT MET; the frozen text says "the task is too long for the model and this setting is dropped"
- right of all required lines: uncut 8-bit "each" + KV 4 (over the cap) 51.1, X 47.4, X with fill (F) 50.5
- room (uncut - X over the lines both write) +2.3 [0.9, 3.6] (bars: 8 shows, below 4 ceiling)
- F - X all lines +3.1 [1.3, 4.9]; by quarter -0.6, +0.8, +5.5 [2.0, 9.1], +6.8 [4.8, 8.8]; over the lines both write +1.7 [0.1, 3.2]; fresh errors a 100 lines -3.3 [-4.7, -2.0], last third -9.3 [-13.3, -5.5]
- F - uncut "each" -0.6 [-2.4, 1.3]
- X and F have the same reach (10,868 and 10,881 tokens; 4 % and 0 % end); X writes 580 required lines, F 630
- post hoc: texts that leave the asked form (3 or more lines not of the form "n. X: a + b = c"): uncut "each" 81 of 100, X 80, F 8; first odd line about line 510 to 520 (about 8,700 tokens). Odd lines are small ("76 + 8 =  84", "o: 23 + 9", "O 23 + 6", "D:23") or self-corrections that go over the text again. On 420 lines: uncut "each" 10, X 22 / 11, fill 11 / 8 of 100
- post hoc, surface slips forgiven: uncut 52.4, X 47.8, F 50.5: F - X +2.7 [0.9, 4.5], F - uncut -1.8 [-3.6, -0.1]
- not measured at 720 lines: uncompressed model; uncut state under fill; the prices taken under fill; any rival
## Main tasks (maths, puzzles; right = whole answer), all under "each"; fill NOT measured there
X against the best progressive rival (PM-KVQ on a GGA+PW state of mean 4 / 5 / 6 bit or a plain 8-bit state): .50 4K 64.2 / 47.8, 8K 58.2 / 45.5, 16K 65.5 / 54.0; .60 4K 75.2 / 75.2, 8K 66.5 / 62.8, 16K 68.5 / 66.0. On these items a text that ends is right in 96 to 100 %.
Specs of F at 4K and 8K, .50 and .60, are on file, not run: about 1 GPU-h each. Rivals under fill are built (counters only), not smoked.
## Limits
GPU hours used about 1,170 of 1,300. The engine still allocates the old queue beside the new one under fill, so equal measured peak is not shown for it.
