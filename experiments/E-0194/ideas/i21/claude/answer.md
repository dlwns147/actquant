## 1. What the user wants, and what the results leave open

The user wants one score and one search that lower the state and the KV cache together, head by head, while the output grows under a fixed memory. It must hold for hybrid models in general (12-31 02:27) and be judged by natural answers, not by KL alone (12-18 "모델링을 했으면 예측이 잘되는지를 확인", 12-28 21:48).

The user ruled out:
- forced cuts as a measure (12-26 22:37);
- scores built on whether the text ends (12-26 02:44);
- forgetting gains, unless shown to be general (12-29);
- right/wrong labels inside the score;
- token positions;
- caps other than .50 / .60;
- deciding alone.

What the results establish on Nemotron (KL on given texts only):
- The stored-path price (SP) beats our present price J (.877) and GGA's head cost (S2/G2 .779, lower on all 8 texts) at 4K, cap .50.
- At 8K, J's KL is about half of P4's (P4 = PM-KVQ on a GGA+PW state of mean 4 bit; ratio .51).

**What the chosen facts leave out:**
- **No room on this task.** In `readan322.txt`, the uncompressed model scores 39.2 and J 37.3. The best possible gain over the best rival is U − P4 = 1.5 points.
- **P4 is right on more of the texts it finishes.** Its right-among-ended is 47.8, against 43.5 for the uncompressed model, even though full memory cuts 21.1 % of its rows.
- **GGA's head order finishes more texts but is right on fewer.** G2 ends 95.1 % of texts but is right on only 36.6 % of those.
- **A change of codec does more than the change of score.** Rotating all heads cuts KL to .711 of SP (`readB322_50.txt`), a bigger drop than head choice gives. But the same rotation makes Qwen 2.2 x worse, so it is not general.
- **SP has never produced an answer.** The answers on file were made with J.
- **The sample is small.** With 204 rows the interval is about ±9 points, so no difference under about 9 points could have shown.

## 2. Why a rival with twice the KL answers as well

There are three competing explanations:

- **(a) Selection by length.** P4's memory wall cuts the long natural texts, and on long ZebraLogic texts the uncompressed model is mostly wrong anyway. Suppose P4 loses nothing on the rows it finishes. Then the uncompressed model gets (39.2 − .789 × 47.8) / .211 ≈ **7 %** right on the rows P4 cuts. On this account, those cuts cost about 1.5 points.
- **(b) Saturation.** At about .015 to .03 nats a token, both J and P4 sit below the level at which answers react; J is already level with the uncompressed model (−2.0). This predicts that the uncompressed model is right about 39 % of the time on P4's cut rows, and that P4 loses to J on rows both finish.
- **(c) KL weighs the wrong tokens.** This predicts disagreement between J's and P4's answers on rows both finish, even with equal accuracy.

**(a) is best supported.** P4's right-among-ended being above the uncompressed model's is the signature of selection, and (b) does not produce it. On top of that, 204 rows cannot resolve the effect of a .51 KL ratio.

The consequence: **room for a better score in answers exists only where the uncompressed model is right on long natural answers.** Falcon-H1R-7B is that case: right among ended 90.6 %, median 9,823 tokens. Nemotron's puzzles are not (43.5 %).

## 3. What follows, and the one test

**Step 0 (CPU, minutes, from the texts on file).**
- From r4216: the uncompressed model's right rate on the 43 rows P4 cuts, and agreement of J and P4 on rows both finish.
- From r4143: Falcon-H1R's right rate by output-length bin.
- Account (a) is confirmed if the right rate on P4's cut rows is ≤ 15 %. Account (b) holds if it is ≥ 30 %.

**The ONE test: Falcon-H1R-7B, ZebraLogic, natural answers, cap .50 at 16,384 tokens.**
- **Items:** only those the uncompressed model ends within 16,384 tokens (78 % of items; this is the user's split by the original's own length, 12-26 18:33). Take 200 puzzles × 2 seeds.
- **Arms**, all with one codec, the same KV price and the same queue:
  - SP;
  - G2 (GGA's cost in our queue);
  - J;
  - P4, plus PM-KVQ on GGA+PW at mean 5 and 6 bit (the settled rivals);
  - the uncompressed model, whose rows are already on file.
- **Prerequisites:**
  - SP prices for Falcon-H1R (r4234, already sent) pass the rank and level checks already frozen for the Nemotron prices.
  - The engine is ported to layers that hold both Mamba-2 and attention (44 + 44).
- **Constants:**
  - M = 3 points, the bar used since step 305.
  - Room U = uncompressed − best rival, measured in this run. Nothing on file gives it for non-Qwen models, so per `gap.md` the run measures it first.
- **Kill rules and what follows:**
  - **Room < 4:** close this setting for a score test, under these conditions. Ask the user for a tighter setting (question below).
  - **Room ≥ 8 and SP − G2 upper end < +3:** the head score is refuted in answers. That ends the head-score lever, not the problem, and the next lever is reach: the state / KV split through one queue, which is where J's 11–13 point lead on Qwen comes from.
  - **SP − G2 ≥ +3 with the interval above 0:** run the same comparison on Qwen. Owed item 24 (GGA's cost vs SP on Qwen3.5-4B) has to come first.

**Owed items:**
- **Must come before any claim:** 22 (read QBitDelta and FisherQuant before calling SP ours), and 12 / 13 (measured peak memory and physical reuse of freed slots before any equal-memory claim).
- **Can run beside the test:** 25.
- **Concern the fill / slots format, not this test; keep them for crediting the format:** 1, 2, 5, 8.
- **Lost their reason:**
  - 19: KV timing is not on the table.
  - 26: Nemotron's KOR logic answers have a median of 568 tokens, too short to judge long output.

## 4. What not to do now

- **More Nemotron ZebraLogic answers at .50.** The best possible gain (1.5) is under M; more seeds cannot reach M.
- **More KL-only wins.** The link from KL to answers is the part that is not shown.
- **A basis per head.** SB/SR is .963, not shown better than one basis for the model, and rotation fails on Qwen.
- **Calling SP new** before owed item 22 is read.

**The decision that was wrong:** the i20 plan (05:48) and the Nemotron answer gate (right ≥ 40, ended ≥ 85) had no room bar. 12-30 15:56 had set "room first", but Nemotron was sent to answers without it, so the J − P4 rule could only come out undecided.

## 5. The question asked, and published work

The question is right, but its premise is off: on this task no score could show a gain, so the KL-versus-answers gap reflects the task, not a failure of the score.

Nearest published work:
- 2611.38968 (joint KV + state quantization) uses uniform widths with error feedback.
- 2610.39931 (GGA+PW) uses a squared writeback gradient on fixed text; GGA is in our comparison as G2.
- PACE (2610.29545) and the Gramian allocation (2609.30950) price errors open-loop on GDN or by decay and NLL. None replays the codec's own recursion, and none reports per-head answers on Mamba-2 hybrids.
- The strongest method on file, PM-KVQ on GGA+PW, is in the comparison as P4.

**One question for the user:** if Falcon-H1R shows no room at .50, may a cap of .40 be tested, given that .50 and .60 were fixed?

Requirements:
- 2026-12-31 02:27 "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해…": the test is on Falcon-H1R-7B, a second Mamba-2 family.
- 2026-12-18 "모델링을 했으면 예측이 잘되는지를 확인을 해야지": SP is judged in natural answers, not KL.
- 2026-12-26 18:33 "원본 모델이 어느정도까지 길이를 내놓고 답을 내놓은지에 대해서 나누고…": items are restricted to those the original ends within 16,384 tokens.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": no forced cut; natural answers only.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score…휴리스틱": no ending term in the score; ending is used only to explain the rival's tie.
- 2026-12-28 06:2x "50%나 60%중 하나만 먼저": cap .50; a tighter cap goes to the user as a question.
- 2026-12-28 08:18 "이제 결정한 세팅만 돌리라고 베이스라인들은": only the settled rivals P4/P5/P6 run.
- 2026-12-30 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수…": the kill rule can end the head score.
- 2026-12-30 13:47 "중요한 판단을 너혼자 하나": the recommendation goes to the researcher with the other models before any start.

Sources:
- [Quamba2](https://arxiv.org/html/2503.22879v4)
- [Low-Bit Recurrent States in Hybrid Language Models](https://arxiv.org/pdf/2609.30950)
- [PACE](https://arxiv.org/pdf/2610.29545)
- [GGA+PW](https://arxiv.org/pdf/2610.39931)
- [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968)
- [Low-Discrepancy Dither](https://arxiv.org/pdf/2609.39185)
- [LinQuant](https://arxiv.org/pdf/2610.39418)
