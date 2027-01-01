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


# Facts given with the question (2027-01-02 02:13)

# New since the answers of round i43 were written
THE USER, 01-02, newest words, they bind every proposal:
- "ㄴㄴ v 내리는 거 하지마셈 ... 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지." (V stays at 2, 3, 4 bit; the gain must come from a better METHOD, not from a wider menu, other caps, other tasks or a shared pool)
- "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임" (only contribution 1, score and search, or 2, state quantization while widths fall, counts)
- "그리고 왜 너혼자 진행하고 있는 거지?", "너혼자 하니까 계속 이상한데 빠지는 거잖아" (the models settle the next step together)
MEASURED (files, post hoc):
- Choosing nearest or stochastic a HEAD by the stored-path price, Falcon-H1R, real .50 queues, KL: chosen a head / stochastic everywhere 1.054 [.911, 1.165]; on Qwen nearest is best at every width and both write rules. Crossing the rounding rule with the error inherited at a cut was never run.
- The KOR split asked for by one answer was on file (split409): nothing lowered - method, right inside the method's own wall +1.68 [-1.44, 4.81], ended +4.09 [0.96, 7.21].
- The most a method can win by being CLOSER TO THE UNCOMPRESSED MODEL at .50: right answers inside the method's own memory wall:
    r math W4 alone - method, right inside the wall +13.0 [-6.0, 31.0]
    r zebra W4 alone - method, right inside the wall +6.3 [0.3, 12.1]
    u math W4 alone - method, right inside the wall -4.4 [-11.3, 2.5]
    u zebra W4 alone - method, right inside the wall -1.4 [-7.3, 4.6]
    v math W4 alone - method, right inside the wall +1.8 [-5.0, 8.5]
    v zebra W4 alone - method, right inside the wall +0.0 [-5.8, 5.8]
    W4 alone - method: maths +3.5 puzzles +1.6 KOR +0.2 | mean +1.78 [-1.17, 4.72] (95 %)
    nothing lowered - method: maths +1.3 puzzles +0.2 KOR +1.7 | mean +1.06 [-1.44, 3.59] (95 %)
  At .60, target length, W4 alone - method: -1.3 [-4.3, 1.6].
- Share of 8K maths texts ended by 8,000 written tokens: W4 alone 16.5; coded at every write 22.0, 19.8, 22.5, 23.6; once in 9 writes 11.5, 18.1. 4K maths (25 items) the other way (52 against 40 to 46); puzzles no clear difference (fid422.txt). Once in 9 has KL .3 to .4 of every write.
WANTED OF THE JUDGE: which ONE methodical change, inside the setting as it is, is worth building for contribution 1 or 2; what it observes, what it computes, what it decides (equations); why the failures on file do not already kill it; how much it can win and from which evidence; the cheapest test that would kill it. If you hold that none exists, say what evidence would change your mind.

