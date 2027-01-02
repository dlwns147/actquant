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


# Facts given with the question (2027-01-02 16:04)

# Facts for round i56 (measured or read in the papers; no reading of ours)
USER, newest (2027-01-02 15:57): "그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아"
Three literature surveys written today, whole: experiments/E-0194/survey/s1_control.md, s2_statecode.md, s3_failure.md. Their claims rest on the pages they say were opened; snippets prove nothing.
## Findings of other works that bear on our record
- 2612.11997 (long reasoning, compressed weights): acc_Q(B) = alpha acc_D(B / kappa); alpha = collapse, kappa = budget dilation. Teacher-forced KL / TV ranks alpha (Spearman .93 to .94), not kappa in mild regimes (|rho| <= .58). No recurrent state, no memory limit that the output itself fills.
- 2611.12127: a BF16 nearest-rounded state lengthens reasoning in five of six hybrids; teacher-forced KL mis-ranks state-head groups: the slowest octile holds 49 % of KL and repairing it changes nothing, heads of middle decay carry the effect (one model; did not transfer to two others).
- 2608.04771: KV eviction at 25 % lengthens answers by 39 % and 79 % (two models). 2611.40077: faster decay shortens thinking by 12 to 23 %.
- 2610.24955 MemPrice: one-way precision levels of agent memory under a price on occupancy; assumes demand does not depend on the choice.
- 2611.06084 SEED, 2612.27979 ReBasis, 2612.02307 Plane, 2611.14246 SinkState: low-rank or sink + residual state; none lets width or rank fall by a memory limit during one text.
- 2607.09800: counting lost updates did not choose the better training precision.
## Our record, state write rules, Qwen3.5-4B (W1 every write; W9 once in 9; R1 rolling)
Replay of 24 texts at one FIXED width (step 431), slow tenth of heads. loss = share of the written content missing in the stored state; read error relative to W1:
| bit | loss W1 / W9 / R1 | read error W9 / R1 over W1 |
|---|---|---|
| 8 | .139 / .090 / .274 | .21 / 1.28 |
| 6 | .426 / .466 / .757 | .68 / 2.04 |
| 4 | .947 / 1.074 / 1.219 | 1.10 / 1.66 |
| 3 | 1.086 / 1.303 / 1.374 | 1.04 / 1.20 |
| 2 | 1.205 / 1.413 / 1.466 | .93 / 1.02 |
The joint fit behind `loss` explains little (R2 .01 to .44). All heads at 3 and 2 bit: W1 and R1 hold texts that run away (read error 1e11 and more).
Answers: nothing lowered (8 bit) W9 - W1 -3.1 [-7.5, 1.1], R1 -17.4 against exact, W1 level with exact; falling widths at .50 W9 - W1 -7.0 [-10.5, -3.5], of which 5.75 stand before the first 3-bit cut. Of 77 slow heads 72 stand at 8 bit up to token 6,656, none at 4 bit before 9,984.
The method with its state left at 8 bit against falling: -2.5 [-5.5, 0.5], -0.5 [-3.4, 2.2], counters -0.25 lines: W1's large losses at low width cost nothing measured.
Step 436 (signed read error summed over L tokens), texts read so far: W9 / W1 at L = 4,096 .07 to .09, R1 / W1 .76 to 1.10: does not order the rules as answers do. Last quarter of the texts still runs.
## Our record, length and memory
At .50 28 to 43 % of texts do not end inside the limit; at that token all KV and 617 to 674 of 768 state heads are at 2 bit in every plan that reaches it. Among texts both end, plans differ by about 1 point.
KV never cut - method: 8K -1.25 [-5.0, 2.5]; KOR +2.16 [-0.96, 5.5], ended +2.6 [-0.5, 5.8]. Counters (length set by the task): KV never cut +2.0 [0.6, 3.4] lines.
Free generations on file with the same prompts and seeds up to the first cut: nothing lowered, KV only, state only (step 434, running), both; W1, W9, R1, exact.
Lowering one unit only when the next token does not fit: +2.7, +4.3 counter lines. Which unit first: no shown effect.
## What the surveys propose, and what is on file for it
| proposal | on file |
|---|---|
| share of the written increment that survives, as a score | table above |
| price summed over later tokens | our stored-path price sums over 2,048 later tokens; as head order it earned no answers (383, 398); 2612.27765: same KV allocation at every horizon |
| tail of log p_ref on own text | mean of it on own text chose W9 (423); the tail was not read |
| value-mean direction taken out of the dense code | one value channel holds half the energy; the codec has a scale per column; further scale fits .80 [.61, 1.04] of KL (410, 412) |
| waiting writes at 8 bit | already 264 B a write (128 + 128 values), i.e. 8 bit |
| KV stepped down at low-entropy moments | never run |
| tokens that an action ADDS, in the price | never run; user 12-29: ending sooner is not credited unless general over long outputs; question 11 (may a length term enter the score) is unanswered |
LIMITS: KV 2 3 4, state 2 3 4 6 8 + PW, caps .50 .60, tasks as set; units single heads; no right / wrong labels; no widening; no room measurements; no token positions. About 75 GPU-h left.

