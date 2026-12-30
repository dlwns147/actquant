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


# Facts given with the question (2026-12-31 02:35)

# Facts for round i19 (12-31 02:40). Numbers only
User 12-31 02:27: "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" (fetch and test small models of other hybrid architectures too; the aim is a method that holds for hybrid models in general).
Everything measured so far is ONE architecture: Qwen3.5-4B (24 GatedDeltaNet + 8 attention layers).
## Small hybrids at hand or being fetched (elements from their config files)
| model | recurrent | attention | state elements | KV elements a token | state = KV of how many tokens at equal bits |
|---|---|---|---|---|---|
| Qwen3.5-4B (ours) | 24 GDN x 32 heads x 128 x 128 | 8 x 4 KV heads x 256 | 12.6 M | 16,384 | 768 |
| NVIDIA-Nemotron-3-Nano-4B (on disk, reasoning) | 21 Mamba-2 x 96 heads x 80 x 128 | 4 x 8 x 128 | 20.6 M | 8,192 | 2,520 |
| Falcon-H1-1.5B-Deep-Instruct | 66 layers, EACH Mamba-2 (24 x 64 x 256) and attention in parallel | 66 x 2 x 128 | 26.0 M | 33,792 | 768 |
| Falcon-H1-3B-Instruct | 32 parallel, 32 x 128 x 256 | 32 x 2 x 128 | 33.6 M | 16,384 | 2,048 |
| Falcon-H1-Tiny-R-0.6B (reasoning) | 44 parallel, 24 x 64 x 128 | 44 x 2 x 64 | 8.7 M | 11,264 | 768 |
| Jamba-Reasoning-3B (reasoning) | 26 Mamba-1, 5,120 channels x 16 | 2 x 1 x 128 | 2.1 M | 512 | 4,160 |
| granite-4.0-h-micro (instruct) | 36 Mamba-2 x 64 x 64 x 128 | 4 x 8 x 64 | 18.9 M | 4,096 | 4,608 |
Olmo Hybrid 7B is GatedDeltaNet again and not small; LFM2.5 has no accumulating state (short convolution).
## State update
GDN: S_t = a_t S_{t-1} (I - b_t k k^T) + b_t v k^T (erases what the key reads, then writes). Mamba-2: S_t = a_t S_{t-1} + dt x B^T, a_t one number a head; no key-wise erase. Mamba-1: S_t = A_t o S_{t-1} + B x elementwise, a_t for every channel and state index (no matrix head; no rank-one write shared by a head).
## What of our method is written for GDN
Generic: price = half the squared effect of a unit's rounding error on later log-probs (gradient, fixed texts); one queue over state heads and KV heads by damage a byte; 8-slot full-precision write queue whose slots fill and are folded together (state encoded once in 9 writes). A Mamba-2 slot = x (head dim) + B (128 or 256) + dt.
GDN-specific: fitted write correction (b, c), gain in answers not shown (six cells +2.25 [0.0, 4.5]); 2-bit dither; packed kernels.
## Present results on Qwen3.5-4B that would have to carry over
- Own diagnostic (counters, content), cap .50 / .60: X 63.3 / 70.6 right lines against the best PM-KVQ form 52.2 / 62.9. Maths and puzzles .50: X ahead by reach (N4 +16.5, N8 +12.8, N16 +11.5 over the best form); at .60 to .80 mostly level.
- KL of the real queue: state cuts and KV cuts add within 3 % (4K, 8K). Whole-model price of a state cut measured / forecast .77 to 1.49 by width.
- (bits, slots) format: .902 (4K), .979 (8K) of the fixed-8-slot arm's KL on given texts; answers being read now.
- Damage of a state cut builds up over about 1,000 tokens, of a KV cut at once.
- Prior small harness (E-0186, transformers, slow, batch small) already fake-quantises GDN and Mamba-2 state every token on Nemotron-9B-v2, granite, Nemotron-3-Nano-4B. RTN 8 bit KL to exact on Nemotron-9B-v2: .087 a token against .017 on Qwen3.5-9B; 6 bit 5.6, 7 bit .22, 9 bit .008, 10 bit .004 (one text): naive Mamba-2 state rounding at every write fails between 6 and 7 bit.
- Nemotron-3-Nano-4B ended all 24 maths prompts in 137 to 860 tokens (temperature .6), so maths may be too short there.
- vLLM 0.35 (gs14) has nemotron_h, falcon_h1, granitemoehybrid, olmo_hybrid; no jamba file by that name.

