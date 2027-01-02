## 1. What the user wants, and what the results show

The user wants two contributions of the project's own:
1. a score and search that decide how KV and state are lowered together as the text grows;
2. a state quantizer that works while widths fall.

The only progress they will count is the chain of related work, gap, hypothesis, solution and method (01-02 15:57). They have ruled out:
- scores built on whether a text ends, and added forgetting;
- widening the menu (01-02 02:10);
- token positions (12-29);
- a memory pool shared by several texts.

They also said the lead over the published rivals comes from those rivals using memory badly, so it is not a contribution (12-28 15:50).

What the results establish:
- **Lowering the state costs no answers.** Step 432 shows no cost on any task measured. On Falcon-H1R, an exact state gains nothing over published stochastic rounding (step 435: −0.32 lines).
- **Within the wall, no choice of cuts gains much.** On file it is 0 to 2 points.
- **The exchange rate between the two memories barely moves answers on Qwen.** On the counters it is flat over a factor of 16 (step 308: +0.62, −0.72, +0.60). The rule "state first, then KV" is level with our interleaving (steps 404/406).
- **The engine's second code of one width does not explain the gain of waiting.** Step 440 made step 439's PATH verdict void: the nested code is worth +0.10 [−0.47, 0.67] across the PM-KVQ forms.

What the facts leave out: the flatness in step 308. It decides the question.

## 2. The cause

The unchanging order of cuts is built into the price, not something found. Each unit is priced as damage per token divided by bytes freed:
- For a KV unit, bytes freed are tokens held × a per-token size. Every KV unit scales by the same token count, so their order cannot depend on the cap or the length.
- A state unit frees a constant number of bytes, so its order is constant too.

So the whole joint decision is one scalar that changes with time: the exchange rate between state bytes and KV bytes.

There are two rival accounts of why that scalar does nothing for answers:
- **(a) Flat everywhere.** Answers do not depend on any allocation inside the wall.
- **(b) Share-limited.** On Qwen the state is a small part of memory: about 27 / 16 / 9 % of nothing-lowered memory at 4K / 8K / 16K, taking 14.6 MB of state against 1.11 MB per 128 KV tokens. So the rate can only move a few bytes. Account (b) predicts that on a hybrid with a larger state share, the rate's answer gradient shows.

Account (b) is better supported. It explains why ×4 cost 4.5 points on the main tasks but nothing on the counters, and 2611.38968 itself names the crossover length below which the state is the larger memory. But it has not been tested.

## 3. What follows, and the one test

**Method (what makes it more than a simplification):**
- **The proposition.** Assume per-token damage that is separable, cuts that cannot be undone, KV bytes that grow with tokens and a state of constant size. Then the lazy merge of two fixed ladders is optimal for every cap and length. At each overflow it cuts the cheaper of two candidates: the state unit with the least damage per byte (d/s), or the KV unit with the least damage per byte at the current token count t (d/(k·t)).
  - The proof is an exchange argument: cutting earlier only adds held damage, and frees fewer KV bytes.
  - It removes the need for PM-KVQ's integer program per budget and for 2611.38968's grid per cap. One calibration serves every cap.
  - Its one measured breach (state damage builds up: .18 of the late rate at 64 tokens, 1 at 2,048) is bounded on file: pricing it with real age gains .2 to 1.2 %.
- **The prediction.** The answer value of the rate grows with the state's share of bytes at the wall. Without that prediction, this is an efficiency result only.

**The one test:** the exchange rate on a second family.
- **Model and cell:** Falcon-H1R-7B, counters at .50 of 14,336 tokens, 100 texts × 2 draws, 60 slots.
- **Arms:** the method at ×1 (step 435's method row, if engine, seeds and slots match), with the KV price ×4, and ×.25.
- **Before launch:** compute the state share at the wall from the byte model. If it is not at least about twice Qwen's at 8K, run it on Nemotron-3-Nano-4B instead.
- **Readouts:** right lines and lines both arms wrote (the content), with "ended" reported apart.

**M and U:**
- M = 1.9 lines.
- U = unknown. Qwen's flat result (upper ends 2.39 / 0.68 / 2.35) is not a ceiling for another family, so this is the method's smallest deciding test.

**Outcomes:**
- **Killed:** both shifts stay within 1.9 lines of ×1, with the upper ends of both differences under 1.9. Then the rate is flat even where the state is large, and contribution 1 is efficiency plus the proof. That goes to the user.
- **A shift loses ≥ 1.9 lines with its lower end above 0:** the price's one free number earns answers. Derive the rate and predict it on Qwen from bytes alone.
- **A shift gains ≥ 1.9 lines:** our price sets the rate wrong there. The missing term to derive is feedback through the model's own words.

## 4. Not now

- **Owed 107** (the one-code test on Falcon) has lost its reason: step 440 voids the code effect.
- **Owed 106** (the same cuts 1,024 tokens earlier) is only needed before claiming that damage is time spent at few bits. That claim is about memory use, which the user does not credit.
- **Owed 25** lost its reason earlier (decided 01-02 01:49). Nothing else owed has to come before this test.
- No more of these on Qwen: order, price or state-code tests, age-aware prices, state codes with fewer overhead bytes (0.7 points by the earlier arithmetic), or caps of .70 / .80.

**Wrong decisions:**
- Step 439's PATH verdict ("more than half of waiting's gain is the second code"), and the plan built on it. It must not be quoted again.
- Taking the unchanging order as a finding. It follows from how the price is written.

## 5. What is asked, and related work

The question is half right. The unchanging order cannot ground a contribution by itself. What can is the proposition plus the share prediction above.

- **Nearest published work:** 2611.38968 picks one uniform width pair for each whole memory by a grid, per cap. It has no runtime lowering, no per-head units and no exchange rate.
- **Other close work:** PM-KVQ and Downshift lower KV only. ARKV and Gossamer act on KV tokens only.
- **Search check:** one live search found no paper that lowers KV and state together during decoding.
- **Strongest rival on file:** PM-KVQ on a GGA+PW state. It is in the comparison and loses by +3.6 to +8.8 lines (step 440). That lead is memory use, not the method.

**For the user:** if the rate is flat on the second family too, is "one solve valid for every cap and length, with its optimality proof" enough as contribution 1?

Requirements:
- 2027-01-02 15:57 "관련 연구 찾아서 근본적인 gap, hypothesis, solution, method": the answer follows that chain, and the test checks one prediction of it.
- 2026-12-28 15:50 "기존 방법들이 utilization 을 잘못하는 거임": the lead over PM-KVQ is not claimed as ours.
- 2026-12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여": the merge rule and its exchange rate are that decision, tested directly.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": the test runs on a second hybrid family.
- 2027-01-02 02:10 "v 내리는 거 하지마셈 … 방법적인 개선": the menu, caps and tasks are unchanged.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score … 휴리스틱": "ended" is reported apart, and the verdict rests on content lines.
- 2026-12-29 23:41 "토큰 단위는 지금 고려할게 아니라니까": the units stay one state head and one KV head's K or V.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": this is one blind proposal, for the researcher to weigh against the others before anything starts.

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv 2611.38968)](https://arxiv.org/pdf/2611.38968)
- [ARKV (arXiv 2603.08727)](https://arxiv.org/html/2603.08727v1)
