**Short answer.** The damage that is left is not a pricing or ordering problem. Most of the lost accuracy is a byte wall. The damage inside the reach comes from how a head is written, plus an open problem in the slow heads at 2 bit. So the next lever is the write rule, not the score or the search.

## 1. Competing explanations

- **H1: wrong order or price.** Refuted. None of 81 other orders came out 3 % below X in KL (steps 294, 298b). The room inside the wall is about 0 to 2 points (step 257).
- **H2: the byte wall.** At .50, 32 to 40 % of X's texts stop because everything is at its lowest width and memory is full. Texts that end are 95 to 100 % right in every arm. No score, search or same-byte codec can move this wall. Only the bytes of the lowest setting can. This explains most of the accuracy loss, but not all of the damage. On the counters task at .50, X gets 63.3 lines right against 70.6 with nothing cut, and right lines fall from 51 to 33 % over X's last 1,000 tokens. At .60, X equals nothing cut (70.6). So damage to content inside the reach exists only at the tight cap.
- **H3: rounding the state again at every token.** This predicts that rounding less often, at the same bytes, cuts the damage for most heads. Supported:
  - step 242: rounding only at every 8th write gives read error of .65–.69 at 3 bit, .39 at 4 bit and .22–.24 for fast 2-bit heads;
  - E-0187 arm Q9: forced KL fell from .0213 to .0089;
  - errors of successive writes add up (accumulated / independent 1.7), and damage after a state cut builds up while KV damage stays flat.

  No price change ever reached 3 %.
- **H4: the slow heads at 2 bit.** These heads carry nearly all of the 2-bit loss: 8.9 measured against 2.64 priced, 1.32 × the sum of their parts together, stored scale .27 of the unrounded state's. Rounding less often does not help them (.93–1.13), and taking the scale from the unrounded state makes them worse (1.19–1.24). So their loss is not noise that accumulates. Two causes remain open:
  - **(a) a shock at the cut.** Changing the width of a near-unit-decay head mid-text moves its resting point, and the move relaxes only slowly. Step 252 supports this: raising the slow heads late cost −6.7, raising the fast heads late cost nothing. Damage is also still 23–28 % at 1,536 to 2,048 tokens after a cut (step 255).
  - **(b) 2 bit cannot hold that content at all.**

**Best supported:** H2 for accuracy and H3 for the damage inside the reach; H4 is open. The question asks "score, search or write"; at .50 only the write is still a live lever.

## 2. What follows: the cheapest decisive tests

**Test 0 (held plan, minutes).** Use X's last plan at 4K, cap .50, 8 texts, held still (step 296). The state part of the KL there is 26.9 m nats a token.
- **Arms:**
  - the deployed write;
  - the fold write of arm Q9: the 8 queue slots fill with fp8 writes and are folded into M with one rounding in 9 writes, same bytes, reusing the E-0187 code;
  - the fold with the write constants b, c refit by the same least squares on calibration texts.
- **Kills it:** a state part above 22.9 (a cut of less than 15 %).
- **Forecast: 17 to 21.**
  - The slow 2-bit share, 8.9, should stay as it is (step 242: .93–1.13).
  - The other ~18 should shrink by the step 242 ratios, .22–.69.

**Test 1 (gradual runs, about 0.5 GPU-h an arm, 1.5 to 2 GPU-h in all).** Only if test 0 passes.
- **Arms:**
  - X;
  - XF: X with the fold, the gradient prices retaken under the fold, and the constants refit.
- **Cells:** counters at .50 (100 texts), and 4K and 8K at .50 (400 texts each). Report how often texts end by themselves next to accuracy.
- **Kills it:** XF − X on counters with a lower bound ≤ 0 or a mean below +2.0, together with an upper bound below 0 at both 4K and 8K.
- **Forecast:**
  - counters +2 to +5, with 70.6 as the ceiling;
  - maths and puzzles 0 to +3, which is likely not resolvable at 400 texts because the wall is unchanged;
  - state kernel time down about 49 %, as in Q9.

**Settling H4a against H4b.** Fixed texts, the 76 slow heads only. Arm 1 has them at 2 bit from token 0. Arm 2 holds them at 8 bit and cuts them to 2 bit at token 1,024. Compare KL over tokens 1,024 to 3,072.
- (a) predicts arm 2 is worse, with the gap fading on the head's own memory time 1/(1−a).
- (b) predicts the two are equal; within 10 % kills (a).
- **Forecast:** I lean to (a) because of step 252, but I give no number.

**Not to be done:**
- more price or order variants (the step 294 loop has ended);
- token positions;
- key-row cuts as a contribution;
- added forgetting;
- the 9B;
- a memory pool shared by several texts;
- shorter write queues (V: −5.0 at 8K, −8.2 at 16K);
- dither at 3 bit (T: −7.0 at 4K).

**The past decision I hold to be wrong: Q9 was set aside.** It halved forced KL and kernel time at the same bytes. It was judged only on free answers (−1.7 [−4.1, .6], every lost item a text that had not ended), at static widths, without the write correction. It was never run with X, on the counters, or with prices taken under it. A second, smaller error: steps 294 and 298b closed the under-pricing of the slow heads by KL on fixed texts. The record itself says that measure does not order state plans by answers (KL 35.4 against 21.2, answers 84.4 against 77.0).

## 3. Against the record

- **The fold is not ours.** PACE (2610.29545) rounds the state "only once every few generated tokens" from a small buffer, with a fixed 4/8-bit head split. LeapQuant (2609.38166) rounds once per window at 8 bit. I opened both abstracts. Neither changes widths during generation, prices units under the fold, or puts KV in the same queue.
- **What could be ours** (12-26 20:31: a published method is a base, our part must remove a measured loss of it): the price and the cuts made under the fold, and how the cut of a slow head is written if H4a holds. If the fold gives nothing inside X, it is not recommended. The H4 test still stands on its own.
- **Codec changes are allowed** under 12-19 23:3x ("저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"). The fold makes the state kernel faster, not slower.
- **How results are judged.** Under 12-29 15:1x, gains from ending sooner are not credited, so the end rate is reported and the counters cell decides. Under 12-29 17:00 the aim is a better method that is measured, not a claim.
- **The cap.** The facts' note "a shorter correct text" moves the wall; under 12-29 15:1x that cannot be our target.

**Requirements:**
- G-97 (12-19 23:3x): codec change at equal bytes, hardware-friendly; fold has fewer roundings and −49 % kernel time.
- 12-26 20:31: PACE/LeapQuant named as the base; our part = price and cut under the fold, shown against X.
- 12-28 08:19 / 12-28 08:54: no added forgetting; no new tests of whether units are independent.
- 12-29 15:1x: ending sooner not credited; counters cell decides and the end rate is reported.
- 12-29 17:00: judged by measured gain over X, kill numbers given.
- 12-29 23:41: units stay one state head and one KV K or V; no token positions.
- 12-30 05:43: key-row cuts not proposed.
- 12-30 13:44: no 9B; root cause first.
- 12-30 13:47: this is one blind input; nothing starts before the joint decision.
- 12-28 01:15 / 01:22 / 06:2x: caps .50 / .60 as ratios; tests at .50.
- 12-28 07:49: text ends when everything is lowest and memory is full (kept in every arm).
