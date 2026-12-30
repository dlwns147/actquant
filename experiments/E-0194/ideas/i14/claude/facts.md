# E-0194 facts for blind idea authors (12-28 10:3x)
ASKED (user, 12-28): the METHOD must hold a contribution of its own, apart from the problem setting and the scores: name a PROBLEM THAT ARISES when a recurrent state of MIXED precision and a KV cache are lowered together DURING generation under a fixed memory limit, and HOW it is solved. Today it reads as 'state quantization + dynamic KV quantization put together'. No hand-set values, no heuristics.
CONDITIONS (user): KV widths 4, 3, 2 bit, start at 4; state 8, 6, 4, 3, 2 bit with the published fp8 write queue (PW), start at 8, never fp16. Units: one state head, one KV head's K or V; no grouping, no token position, no eviction. When everything is lowest and memory is full the text ends (unfinished = wrong). ADDED FORGETTING IS EXCLUDED, as is any score made from 'the text does not end'. Costs from calibration text, never the benchmark. Hardware-friendly. No new tests of whether units are independent (they are, nearly). A published method may be a base, never the claim.
MODEL: Qwen3.5-4B, weights W4. 24 recurrent layers x 32 heads, each 128 x 128, read and re-encoded at every token: S = M + D + E, D = decay and erase computed from the STORED M, E = new content; stored = codec(S). 8 attention layers. Bytes: one state head 19.0 / 14.9 / 10.8 / 8.8 / 7.5 KB at 8 / 6 / 4 / 3 / 2 bit; whole state 14.6 MB at 8 bit, 5.75 at 2; KV of 128 tokens 1.11 / .85 / .59 MB at 4 / 3 / 2 bit. The state's bytes never grow; a KV cut frees more the longer the text. All cuts are irreversible.
PRESENT METHOD (X): price of a unit = half the squared first-order effect of its error on later log-probs, per token; whenever memory is full, lower the unit with least damage per freed byte; state and KV in one queue. Write constants b, c per head and width (least squares on calibration texts) undo the mean write loss.
RESULTS (right %, 200 items x 2 seeds, memory = share of what nothing lowered would take at the target length; X / PM-KVQ on a fixed 8-bit state / published static split): .50: 4K 64.2 / 28.0 / 1.2; 8K 58.2 / 34.8 / 0; 16K 65.5 / 52.5 / 0. .60: 4K 75.2 / 50.8 / 47.0; 8K 66.5 / 62.8 / 37.2 (open); 16K 68.5 / 64.8 / 37.0 (open). Texts that end are 95 to 100 % right in EVERY arm: all loss is texts still running when memory is full (.50) or at the target length (.60, 25 to 32 % of X).
WHERE X's LEAD COMES FROM: letting the state go down at all. Lowering all heads at once to fixed widths, same codec: X +4.5 [1.8, 7.2] over it at .50 (post hoc, widths differ too). At the rival's own length limit X leads by -1.0, +6.2, +8.2 (4K, 8K, 16K).
FAILED AS CONTRIBUTIONS (raw):
- Price: a published gradient cost gives the same order (rank correlation .97 to .99). One fixed joint order loses 1 to 3 % in forecast damage. A text's own prices save 1 to 8 %. Cross terms state x KV about 0.
- Damage after a state cut BUILDS UP: rate .18, .36, .81, 1 of the late rate at 64, 256, 1,024, 2,048 tokens at 4 bit (KV: flat from the first token). Pricing that curve, even with each head's real age, lowers held-out damage by .2 to 1.2 % only.
- Mean write loss grows as the width falls (median of the needed correction .000 at 8 bit, .04 at 4, .20 at 3, .10 at 2; top tenth .89 at 3 bit). Correction on / off inside X at .50: +3.0 [-2.8, 8.8] at 4K, +2.0 [-3.5, 7.5] at 8K; static plans had gained +3.3 [2.1, 4.6] and +8.4 [3.8, 13.5].
- A derived write (error orthogonal to D and E, solved at every write, no table) removes most of the mean loss at 3, 4 bit, not at 2, and does NOT lower the error of the next read (3 bit: nearest .076, table .083, derived .089; stochastic rounding .32, Weyl dither .23, both balanced on M, D, E .53 to .59). Reason: D is computed from the stored state, so lost erase is asked for again; equal loss of D and E keeps the resting point and only slows the head.
- KL on fixed texts does not order state plans by answers: with the write law corrected and no noise KL is worse (35.4 against 21.2) and answers better (84.4 against 77.0).
- Equal-byte state plans differ by up to 1,393 tokens in answer length (6.4 MB of 2-bit KV against 7.6 MB that the whole state drop frees); no estimator of it before generation is known.
MECHANISM ON RECORD: a head's width changes noise AND how fast old content is lost; which heads lose old content decides between static plans; errors of successive writes add up in what is read (accumulated / independent 1.7), carried by few heads.
PUBLISHED, not to be proposed as new: PM-KVQ 2505.18610, Downshift 2612.18060, Geodesia-KV 2608.23599 (progressive KV); joint uniform grid + 16-bit error feedback 2611.38968; decay-weighted state bits 2608.27513, 2609.38169, 2609.30950; gradient price + DP 2610.39931; lost writes and repair BDR 2610.15709; stochastic rounding 2612.29580, 2611.01864, 2611.12127; Weyl dither 2609.39185; faster forgetting kappa 2611.40077; scale runaway 2610.15139.
SINCE THEN (12-28 11:00 to 15:55; raw):
- USER 15:5x: "the size of our gain comes from existing methods using the memory badly", i.e. the lead over them is no contribution; a method of our own must change what X itself reaches. A pool of memory shared by several texts is put off by the user.
- Which unit / when is used up within the price: per-text prices .992 to 1.003, a cut head raised again 1.3 to 1.7 %, decay kept outside the codes < 1 %.
- V (the write queue's length, 8 > 4 > 2 > 0 writes, lowered by the same price together with bits; free from the first token): price forecast a gain at every length; measured against X +3.2 [-2.5, 9.0] at 4K, -5.0 [-10.5, .5] at 8K, -8.2 [-13.0, -3.5] at 16K; ended texts equally right (98 / 97 %), more texts do not end. Puzzles are behind already before the first cut, maths only 10,000 tokens after it.
- T (a subtractive dither at 3 bit too, mean write loss 13.6 > 2.2 %): -7.0 [-12.5, -1.5] at 4K; heads over 1.5 x the exact norm 37 > 183.
- So the price (squared effect on the next tokens' log-probs, fixed texts, up to 2,048 tokens after a cut) forecast V, T and the write correction (+6 to +10 forecast, +2.3 measured) all too high. What it misses is not known: time held, feedback through the model's own words, or the direction of the effect.
- ROOM: at .50 the length wall (everything lowest) stops 32 to 40 % of X's texts; X at .60 is 11.0 / 8.3 / 3.0 points better at 4K / 8K / 16K, of which 9.2 / 8.1 / 5.1 are texts that end beyond the .50 wall. Within the wall a better choice of cuts can win about 0 to 2 points. What moves the wall itself: bytes of the lowest setting (state at 2 bit 7,488 B a head, of it 2,112 B queue and scales; KV 2 bit .59 MB per 128 tokens; exact window 4.2 MB), or shorter correct texts.
WANTED: problem with its measured or cheaply measurable size, mechanism in equations, method, why it cannot arise with static widths or with KV alone, the nearest paper, and a crude test under 3 GPU-h with a number that kills it.


# Facts given with the question (2026-12-30 16:49)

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

