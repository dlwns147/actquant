# E-0194: what to do next

## 1. What the user wants, and what the results show

**What the user wants.** A better score, search or fix for lowering KV and state together, step by step, at a fixed memory as the output grows (12-24, 12-26, 12-27). "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표" (12-29). The user's latest question (12-30 13:58) is: why is this judged at 4K only, why does loss arise only at storage, can bits make up for it, and what is the root fix for storage loss?

**What the user ruled out or doubted:**
- Scores built from "does not end", and gains from added forgetting (12-28, 12-29).
- Grouping heads, token positions, re-running baselines that are already settled, and the move to 9B (12-30).
- Accuracy as an input to the score.
- Key-row pruning, which the user saw as just pruning (12-30 05:43).

**What the results establish:**
- The order of cuts is no longer the obstacle:
  - Prices agree with the published gradient price (rank correlation .97–.99).
  - Within the length wall, a better order can gain only 0–2 points.
  - Every learned or whole-plan predictor failed: steps 294 and 301 (none 3 % below X), 243, 240b, 275. This answers the user's 13:53 question about the whole-plan score.
- The state, not the KV, carries the damage that stays: making the state clean removes 80 % of it, making the KV clean removes 1 % (step 256).
- Step 299 measured the codec's write cadence (how often the state is rounded). At equal bytes on X's own plans, rounding once in 9 writes ("fill") instead of at every write cuts KL as follows:

| X's last plan at cap .50 | Total KL, fill / every write |
|---|---|
| 4K | .60 |
| 8K | .53 |
| 16K | .38 |

- The cut is largest where heads are wider: fill / every-write ratio .062 at 4 bit, .263 at 3 bit, .671 at 2 bit.
- The control shows the write correction does none of this (step 299 control, .976–1.031).
- The first-order price predicts whole-state KL at .90–.97 under fill, but is about 5× off under every-write rounding at 4 bit (step 300a).

**What the facts leave out:**
- Fill has never been run on the main tasks (maths, puzzles). It was tried only on counters. There the 420-line setting has almost no room, and at 720 lines the uncompressed model itself got only 51 % (gate failed). F − X there was +3.1, all of it in the late quarters (+5.5, +6.8).
- The main tasks do have room: X at .60 beats X at .50 by 11.0 / 8.3 / 3.0 points (4K / 8K / 16K), and the length wall stops 32–40 % of X's texts at .50.
- Arm M gained +7.2 and +4.5 points, but is set aside because the user doubts it as pruning.

## 2. The cause

- **Rival A: re-rounding at every write.** The state is S = M + D + E (stored state, decay and erase, new content). D is computed from the stored M, so each token rounds the whole state again, and erase that was lost is asked for again. A KV entry is rounded once; a state value is rounded about t times. A predicts:
  - fill gains grow with length and toward the end of the text (seen: .38 at 16K, last half better);
  - fill gains are larger at wider widths (seen);
  - a first-order price becomes accurate once the cadence is right (seen).
- **Rival B: width alone.** B predicts that one more bit cures the damage and that cadence does not matter at a fixed width. This is refuted at 3–4 bit and true only at 2 bit.
- **Rival C: the order of cuts.** Refuted, as above.
- **Rival D: the byte wall.** This decides answers at .50. Fill can act on it only if lower state error makes correct texts shorter. Quantization error is on record as adding output length (E-0187, +1,422 tokens).

**Best supported:** A is the cause of the damage, and D decides whether that becomes answers.

**On the user's 13:58 question:**
- Loss arises only at storage because compute runs at full precision; the codec is the only entry point for error.
- Bits buy less than cadence. Raising all 2-bit heads to 3 bit cuts KL by 22 % for .55 MB (step 296). Fill cuts it by 40–62 % for 3,840 B a row (step 299).
- The root fix is fewer roundings for each stored value, not more bits.

## 3. What follows, and the first test

**Method.** Keep X's queue: state heads plus each KV head's K or V, least damage per freed byte when memory is full. Change two things:
1. The state codec becomes fill: the 8 existing PW queue slots fill up, and the 9th write folds them into one encoding. Charge 3,840 B a row more in the cap, as already done.
2. Take the prices again with the state written by fill (arm G). The constant 8 is the published PW queue length, so no new constant is introduced.

**The one test.** Main tasks, 200 items × 2 seeds, the same seeds as X's rows, cap .50 at N4 and N8, plus .60 at N8. These specs are on file (about 1 GPU-h each). Add N16 .50, where the KL gain is largest. Arms:
- X (rows exist);
- F (fill, X's prices);
- G (fill, prices taken under fill).

Report right %, the share of texts ending within reach, and answer lengths by the original model's length class.

**Kill.** F − X < +3.0 points at N8 .50, the decided.md bar of 15:56. If that happens, fill moves KL but not answers. The codec line then ends, and the question for the user is whether the method has reached its ceiling at the settled caps.

**Forecast.** The size is unknown; measure it. The direction is positive at N8 and N16 and about 0 at N4, from:
- the KL ratios (.53, .38 against .60);
- the counters' gain appearing only after about 8K tokens.

The gain is bounded by the share of texts stopped by the wall.

**If it passes, in order:**
1. Measure real peak memory. The engine still allocates the old queue beside the new one, so equal measured peak is not shown yet.
2. Run PM-KVQ on a GGA+PW state with fill, which is already built. Fill is published (PACE), so if it lifts the rival equally, the gain is not ours.
3. Then the part of our own: each head's rounding period (8 / 4 / 2 / 1 writes) and its width as one menu in the same queue, priced under its own cadence. This is the step V lacked.

## 4. Not now, and which decisions were wrong

**Not now:**
- 9B (stopped by the user).
- More counter lengths (the gate failed).
- Price, predictor or whole-plan surrogate variants (all dead).
- Key rows (doubted by the user).
- Early or late head-cut rules of the XW / XG kind (they credit gains from ending sooner).
- Dither phases (step 299d failed).
- Caps other than .50 and .60.

**Wrong decisions:**
1. 15:56: sending the fill check to longer counters while the main-task specs were on file. That setting failed its own gate.
2. Forecasting V, T and the write correction with the every-write price. Step 300a shows that price cannot see cadence, so V's −5.0 / −8.2 does not rule out period as a choice; it is re-read in step 3 above.

## 5. What was asked, and the nearest work

The question asked is the right one.

**Nearest work:**
- **PACE (2610.29545, opened):** rounds every few tokens with a buffer, and keeps 4/8-bit heads fixed. It has no change of width during generation, no KV, no 2–3 bit, and no price tied to cadence.
- **LeapQuant (2609.38166):** re-quantizes every 16 tokens, with no mixed widths and no budget.

**Questions for the user:**
- If fill lifts the rivals as much as X, does a cadence-aware joint price still count as the method they want?
- Is going below the 128-token exact window allowed later?

Requirements:
- 12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": met by a kill bar on answers, not by a claim.
- 12-30 13:58 "왜 4k로만 판단…저장 손실에 대한 근본적인 해결책이 뭔데?": met by the N8 / N16 cells, cadence named as the cause, and the bits-versus-cadence numbers.
- 12-28 08:28 "PW는 모든 state quant 에 넣는게": PW is in every arm; fill uses PW's own 8 slots.
- 12-26 20:31 "기존의 방법을 받아들일거면…확장": PACE is the base; the per-head period in the joint queue is the extension, checked by the rival-under-fill control.
- 12-29 15:1x and 12-28 05:15 (no ending- or forgetting-based score): fill and its price come from calibration KL, not from ending.
- 12-30 13:44 "9b로 갑자기 넘어가는 거지": 9B stays stopped.
- 12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까": units stay one head, or one KV head's K or V.
- 12-28 06:2x and 12-29 17:0x (caps .50 / .60 only): only the settled caps are used.
