# What to do next in E-0194: the (bits, slots) state format

## 1. What the user wants, and what the results leave open

**What the user wants.** The latest framing is 12-30 20:29. It names three targets:
1. A score and a search for KV and state widths that both fall during generation.
2. A quantization method for the state under that falling, mixed precision.
3. Other points that set this goal apart from other work.

**What the user has ruled out.**
- Heuristics and grouping.
- Token positions (12-29).
- Forgetting, or a method built around texts ending (12-26, 12-29).
- Using the right-answer rate inside a score (12-28).
- Gains that come only from rivals using memory badly (12-28).
- Judging on maths alone (12-30).

**What the results establish.**
- Prices are no longer where X can gain. Within the length wall (the point where every unit is at its lowest width and memory is full), a better choice of cuts can win about 0 to 2 points. KV prices, retaken or learned, and 80 searched orders gave nothing (facts 11, 23).
- Rounding the state once every few writes ("fill") is real. On held plans the state's KL falls by roughly half. On the counters task G beats X by +3.8 [2.0, 5.8], but most of that is the asked form kept.
- On the main tasks, G gives no answers over X (−3.5 [−9.8, 2.8] at 8K).
- The (bits, slots) format Q passes on held end plans (.68 / .61) but gives only .902 / .979 on real gradual queues. Its gain sits in the last 128 to 500 tokens.

**What the facts leave out.**
- Q also reaches further: +384 tokens at both lengths (fact 5). The gate measured KL only up to G's end, so it never counted that.
- Every miss is a text that does not end; texts that end are 96 to 100 % right.
- An earlier arm that only added reach (+557 tokens) gave +7.2 / +4.5 points in answers.

## 2. Why the gain shrinks on real queues

**(A) The format's gain needs time to build.** Damage after a state cut builds up with age: .18, .36 and .81 of the late rate after 64, 256 and 1,024 tokens. The format reduces accumulated error, roughly by (9 / period)^.5. In a held plan, the end widths act for the whole text. In a real queue, heads reach 2 bit only near the end, so the error the format removes has not yet formed.
- This predicts a weaker ratio in the last tokens of a real queue than in held plans. Measured: .78 against .68.

**(B) KV damage dominates the total.** By the price model, the state is about 26 % of the damage at 4K and 16 % at 8K. The format touches only the state.
- This predicts that 8K is worse than 4K. Measured: .979 against .902.

**(C) Cuts take a different path.** Irreversible cuts in a gradual queue may lead to end plans unlike the held ones. This is checkable from the queue logs without a GPU, but no number supports it yet.

**Best supported: A and B together.** They mean the format fixes a regime (deep state widths held a long time) that a queue filling up during generation visits only briefly. So its fidelity gain is small by construction. What it changes for answers is the wall: the lowest state setting becomes cheaper (2 bit + 1 slot instead of 8 slots), so the text reaches further.

**What that makes of the format.** It is a state codec whose value at equal memory is **reach**, not more faithful text. That still counts for target 2 (more tokens in the same bytes). It is not evidence for target 1.

## 3. The one test to run first

**Natural whole answers at cap .50, Q against G, at N4 and N8.**
- **Panel:** the 200 items × 2 seeds of step 305, maths and puzzles told apart. X's rows are already on file. G at N4 has to be run; G at N8 is on file.
- **Arms:** Q (bits and slots both falling, slots 8 / 3 / 1, the head prices of step 317 b) and G (8 slots fixed). Both use the same ledger cap and the same KV codec (KIVI g128 + Hadamard).
- **Readout beside it:** a forced answer at G's own limit for both arms (step 320 recipe: plain close tag, 1,024 answer tokens). This separates content kept from reach without adding an arm.
- **Kill:** Q − G below +3 at its point estimate, or an interval that includes 0, at N4. This is the step-305 bar. If the forced answer shows Q below G, the format loses content and reach does not pay for it.
- **Forecast:**
  - N4: +2 to +4.4. Source: fact 6 (12.3 % of texts still open 400 tokens before the limit end within them) and fact 7 (+7.2 for +557 tokens).
  - N8: +1 to +3, likely open. Source: fact 6, and Q's own KL a token past G's end is 2.2 to 4.4 times G's.
- **If it passes:**
  1. Physical reuse of freed slots and measured peak (owed 13). These are required before any equal-memory claim, because reach is purely a bytes claim. Start this engine work now, in parallel.
  2. The PACE-style static rival (owed 8). PACE (arXiv 2610.29545) rounds periodically with a fixed period and mixes 4- and 8-bit heads statically. Our part is that bits and period fall together during generation, priced in one queue with the KV. Without owed 8, the format cannot be credited as ours.
  3. Then KOR logic and the counters, with rivals (owed 1).
- **If it fails:** the format is closed for answers. The state side of target 2 then rests on fill alone, and the user should be told that the settled caps leave no room for a better state codec.

## 4. What is not to be done now

- More held-end-plan KL gates. They overstated the gain twice (.68 → .902, and Codex's forecast of .82 / .84).
- New price variants or exchange rates. Step 308 was flat over a factor of 16, and fact 11 shows nothing left there.
- 0-slot arms (P1+ came out at 1.000), row rescaling (dead), and the head-720 exception (does not repeat at 8K).
- 16K before 4K and 8K are read.
- 9B.

**Owed items that have lost their reason:**
- Owed 4: step 308 showed no arm above G.
- Owed 5: no new price is being claimed.
- Owed 9: done (Q / S .921 / .963).

**Owed 15 stays, as a cheap CPU check after the test.** C / Q is 1.024 / 1.003, so one common ratio per width, taken from the whole-state law, nearly matches per-head slot prices. That would make the search cheaper, and target 1 asks for an efficient search.

**Decision that was wrong:** freezing the ≤ .92 gate on KL up to G's end before running any answers (12-30 20:34 chain). That window cuts off exactly the reach the format buys, and KL had already over-forecast answers three times (V, T, the write correction).

## 5. The particular question, and one for the user

The particular question is answered above. The cause is age dilution together with KV dominance. The format is a reach codec. The next test is answers with a forced-answer split.

**Nearest published work:**
- PACE (2610.29545): fixed period, static.
- PW / GGA: fixed queue length.
- BDR (2610.15709): repairs lost writes.

None of them lowers bits and buffer length together during generation under one cap shared with the KV.

**Question for the user:** if Q's gain in answers comes from holding more tokens in the same memory rather than from more faithful text, does it count for your target 2?

Requirements:
- 2026-12-30 20:29 "1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state ... 효과적인 양자화 방법": Q is tested as target 2, and owed 15 is kept for the efficiency of target 1.
- 2026-12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": Q is compared with G, our own method, not with the rivals.
- 2026-12-26 18:33 "원본 모델이 어느정도까지 길이를 내놓고 답을 내놓은지에 대해서 나누고": results are reported by the original model's length class.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": the forced answer is placed at G's own limit, a stated criterion, and is only a split beside the natural answers.
- 2026-12-29 15:1x "지금 태스크가 출력을 잘끊어야 정확도가 오르는거지": reach is not credited to the allocation; it goes to the user as a question.
- 2026-12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까": the units stay state heads and KV heads.
- 2026-12-26 20:31 "다른부분에서 우리의 기여점을 확실하게": PACE is named as the base, and owed 8 comes before any credit.
- 2026-12-30 13:47 "중요한 판단을 너혼자 하나": this answer is one blind input, and the choice stays with the researcher.
