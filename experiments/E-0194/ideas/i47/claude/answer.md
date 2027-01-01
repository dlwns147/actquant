**1. What the user wants, and what the results show**

The user wants a score and search method of our own that decides which state head or KV unit is lowered next while the text grows. The current request (01-02 04:0x and 04:24) is for a score outside the closeness family: KL, JSD and gradient prices are one family, and they ask whether anything else is possible. They have ruled out:
- scores built on whether a text ends (12-26, 12-29);
- widening the setting (01-02 02:10);
- accuracy as part of the score (12-18);
- forced endings as a measure (12-26 22:3x).

What the results establish:
- Our method leads PM-KVQ on a 5-bit state by +5.53 [2.52, 8.62] at equal measured peak (step 420). That lead comes from texts that end (reach).
- At one common deadline, about 2,128 tokens after the first cut, all three plans are right 64.9 % of the time. The two answers agree within noise: +3.8 [-4.4, 12.0] and -0.6 [-10.1, 8.9] (step 426).
- Step 425's agreement bar was met almost entirely by whether both draws end (+3.8 to +11.5). Among items where all four draws end, the gap is +1.9.
- Inside the method's own memory wall, nothing lowered minus the method is +1.06 [-1.44, 3.59], and W4 alone minus the method is +1.78 [-1.17, 4.72] (step 422).

What the facts leave out: the deadline falls just where state damage reaches its full rate (0.81 of it at 1,024 tokens, 1 at 2,048). A content loss that builds up later is therefore not excluded. Also, the nothing-lowered arm is not in the running 16K branch (r5400–r5403 carry only the method and our head order).

**2. What explains the 4 to 7 points**

- **A. Reach.** The plans know the same things; they differ in whether the text ends before the wall. This predicts right answers level at any common deadline, and a nothing-lowered minus method gap of about 2 or less.
- **B. Late content loss.** Damage builds after about 2K tokens. This predicts that a later deadline (16K) separates the plans, with nothing lowered pulling ahead by 3 or more.
- **C. Failure to commit.** The answer is found and then abandoned. This is ending again, which the user excludes.

A is best supported by steps 420, 422, 425 and 426. B is untested beyond about 2K tokens.

**3. What follows, and the one test**

Do not build the agreement gradient. R = E Σₐ p₁(a)p₂(a) has a first order at the exact model of 2 Σ p(a)∇p(a). That is a derivative of the answer distribution, so it is the closeness family restricted to the answer tokens. It also rewards sharpening towards a wrong answer, which is the flaw Codex found in J. Above all, its target does not differ between plans at 8K.

**The one test:** the 16K common-deadline replay that is already running, with the nothing-lowered arm (Oz) added.
- Arms: Og (the method), our head order, Oz.
- Setting: 16K at .50, the same deadline rule as step 426 (the last multiple of 512 before the earliest close or full memory of any draw), its frozen reader, replay checked bit-equal, answers up to 1,024 tokens.
- Read right answers, agreement, ended share and answer log-probs.
- Cost: replay only. Oz texts at 16K should already exist from step 407; check that before launching.

The bar:
- **M** = 3 points (the project's bar).
- **U** = unknown by the rule, so this measurement comes before any method is built. U is the Oz minus method gap in right answers at the deadline: 8K gives +3.5 [-2.5, 9.5] (step 426), and inside the wall +1.06 / +1.78 (step 422). The point estimates sit below M; the upper ends sit above it.

What to do after each outcome (8K and 16K pooled):
- **Upper end of Oz − method below 3:** the content score direction is closed at .50 on these tasks. Nothing a score outside closeness could see is left, so agreement, its gradient and capacity or rank scores all end. Contribution 1 is then told as the queue and its timing on a published price, with owed 93 run first.
- **Oz − method ≥ 3 with the interval above 0:** late content loss is real. Next comes the same replay with state cuts and KV cuts swapped at the deadline, to find which memory loses it. Then owed 99 (the item oracle over saved plans), and only after that any unit price by agreement.
- **In between:** parked as open, never written as "no effect".

**4. Not now**

- The agreement gradient and J (243 GPU-h per full decision).
- Owed 97: lost its reason, since reverse KL is the family the user is leaving.
- Owed 96: lost its reason, since D failed its screening and J was not run.
- Owed 25: already dropped.
- Owed 99 stays, but only before an agreement-priced queue is built, not before this test. Owed 93 stays before any new score goes into answers.

Earlier decisions that were wrong:
- Step 425's "BAR MET" was taken as support for agreement, though it came from endings.
- The 16K branch compares two of our own plans, which cannot close the direction.
- The 04:10 decision put the ceiling run behind as "bounds reordering only". Nothing lowered is indeed no ceiling for reach. But for what a plan knows at a fixed token count, it is the line that decides whether a content score has anything to find.

**5. The particular question**

The question assumes plans differ in content before they finish. On the evidence they differ in finishing. The right question is whether any content loss is left to price (U against M).

The nearest published work is "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not" (arXiv 2606.00206). It finds that quantized reasoning models often reach the right answer mid-way and then abandon it: 52 % of errors at 3-bit AWQ, against 26 % in BF16. That matches step 426's equal knowledge at the deadline. It offers a logit penalty, not an allocation score, and its mechanism is commitment, which is ending. A 2025 survey (arXiv 2510.16805) only suggests tracking self-consistency.

The strongest method on file, PM-KVQ on a GGA+PW state, is already in our comparison (step 420).

**Question for the user:** if the plans turn out to know the same and differ only in finishing, may a score forecast how far a cut pushes the end of the answer past the original model's own length, or is every length-based quantity ruled out?

Requirements:
- 2027-01-02 04:24 "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐": the non-closeness candidates (agreement and its gradient) are judged, and one test decides whether any such score has room.
- 2027-01-02 04:0x "KL 기반이면 결국 gradient 로 근사하는 방향아닌가? 아예 다른 방향은 잘 안되나?": the gradient of agreement is shown to be a first-order derivative of the answer distribution, so it is not recommended.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음": reach is not proposed as the score; whether a length quantity may be used is put to the user.
- 2026-12-29 15:1x "지금 태스크가 출력을 잘끊어야 정확도가 오르는거지 이게 일반적으로 적용되는게 아닌거 같은데?": gains from ending are not credited to any score.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": the deadline has a stated criterion (the earliest close) and is used only as a diagnostic of what plans know, never as a score or verdict.
- 2026-12-18 20:5x "그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아": right answers only judge; no score uses them.
- 2026-12-23 "acc 만 보는게 아니라 generated tokens, logits 등 그외 중요한 모든 걸 참고해서 분석하는 거지": the test reads agreement, ended share and log-probs beside right answers.
- 2027-01-02 02:10 "v 내리는 거 하지마셈 ... 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지": no setting is widened; same caps, widths and tasks.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임": the test decides contribution 1 (the score) directly.

Sources:
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://huggingface.co/papers/2606.00206.md)
- [Mixed-Precision Quantization for Language Models: Techniques and Prospects (arXiv 2510.16805)](https://arxiv.org/pdf/2510.16805)
- [PM-KVQ (arXiv 2505.18610)](https://arxiv.org/pdf/2505.18610)
