# What to do next in E-0194: which state code to use, and what to run first

## 1. What the user wants, and what the results show

The user wants two contributions inside the setting exactly as it stands (same widths, caps and tasks): a better method for the score and search, and a better state quantization method for widths that fall during generation (12-30; 01-02 02:10). They have ruled out several things:
- scores built on whether a text ends;
- forgetting, when it would help the original model too;
- forced endings used as a measure;
- widening the setting (V below 2 bit);
- decisions taken by the lead alone (01-02 02:12–02:13).

The results establish a pattern:
- **Content favours fewer roundings.** Rounding the matrix once in 9 writes gives 0.38–0.42 of the KL of rounding at every write. With nothing lowered on the counters it keeps +3.5 lines, and under falling widths the program is lost later by +51 and +99 lines (`lost429.txt`).
- **Answers on maths go the other way.** Once-in-9 scored −7.25 at 8K .50, and all of that loss is texts that end later.
- **Two facts the fact sheet leaves out:**
  - Og's draw in that pair (62.0) sits above its four-draw mean (60.5), so the gap is nearer −5.7 (r5207, r5263).
  - At .60, once-in-9 already lost −4.2 before any state cut (step 419).

What is unexplained: whether the later endings of the code that keeps more updates move toward or away from the exact state. No exact-state row exists under the same program on maths.

## 2. The cause, and the competing explanations

- **H1 – rounding acts as forgetting.** Rounding at every write discards small updates, and that shortens maths texts.
  - Predicts: exact state and once-in-9 have about the same length; every-write is shorter than both.
  - If true, every-write's lead is an artefact of the kind the user does not credit (12-29).
- **H2 – the fold has its own artefact.** Stale erase across the 8 held writes, or error in the fp8 queue, lengthens texts beyond the exact state.
  - Predicts: once-in-9 is longer than exact. The rolling rule R1 (matrix rounded at every write, waiting writes kept as written) is nearer exact.
- **H3 – noise.** Two draws only.
  - Predicts: the gap falls inside ±3 with four draws.

Best supported: H1 leans ahead but is not settled. The content readouts (counters, KL, step 399 b: once-in-9 49.5 against exact 50.2) put once-in-9 next to exact. Against that, step 419's loss before any cut fits H2. Nothing on file separates them.

## 3. The one test to run first

Run **step 429 as owed 102 specifies**:
- Qwen, 8K maths and puzzles, nothing lowered, KV 4 bit, one program, equal slots, 4 draws.
- Four arms: exact state, 8 bit coded at every write, R1, once-in-9.
- Its specs and launcher are written; 8 cards are free and 105 GPU-h remain.

**Main readout:** the paired log ratio of length against the exact arm, per item.

**Where the constant comes from:** step 424 shows that about 308 tokens beyond the wall hold about 2 points (1.8–2.2). That is the project bar M = 1.9. So a length shift of about 300 tokens ÷ the median 8K-class length (read from the saved texts, expected to be about 5 %) is the smallest shift that matters.

**What each outcome means and what to do next:**
- **H1 holds** if |log(once-in-9 ÷ exact)| < 0.05 with its interval inside ±0.05, and every-write ÷ exact < −0.05 with its interval below 0.
  - The state code becomes once-in-9 (a published base: PACE, LeapQuant).
  - The maths loss at .50 is then reach, which no state code removes. Tell the user that contribution 2 as a new code is closed under these conditions.
- **H2 holds** if once-in-9 ÷ exact > +0.05 with its interval above 0, and R1 sits within 0.05 of exact.
  - R1 becomes the candidate code of ours. Codex and Claude found it in none of PACE, LeapQuant, ReplaySSM or GGA+PW (c188).
  - Next test: R1 against Og and Of under falling widths, 8K .50, 4 draws.
- **Anything else:** park it, and add no more code arms on maths.

**Ceiling for a new code beyond once-in-9 on content:** U = 0.7 lines (nothing coded 50.2 − once-in-9 49.5, step 399 b), which is under M = 1.9. On maths and KOR the starting codes show nothing (step 408: +0.75 open; step 409: −1.44). So that lever is closed. The open question is length, and only step 429 measures it.

**Before step 429:** nothing in owed.md has to come first.
- Owed 83 is needed only for more than four counter arms.
- Owed 93 is needed only before a new score goes into answers.
- Owed 25 and 97 have lost their reason: step 427 closed the menu for content, and D failed in step 423.
- Owed 49 and 58 are .70/.80 cells, which the user stopped on 01-01.
- Owed 35 and 44 are KL diagnostics of the code, which the U above makes moot.

## 4. What is not to be done now

- **No new rounding rules, periods or derived update-preserving codes.** U is 0.7, under M. Steps 410 and 418 b showed that no repair at the every-write rate works; only fewer roundings do. The 01-02 03:52 decision to derive an update-preserving packed rule has lost its reason.
- **No re-pricing of cuts under the new code before step 429.** Step 427 bounds any reorder at +0.75 content.
- **No answers run under falling widths yet.** The nothing-lowered arms must first say which code is faithful.
- **The 01-01 12:59 rejection of Of may be wrong.** It rested on two draws, with no exact reference, and on endings alone. Step 429 reopens it.
- **Step 429 may not be started by the lead alone.** Codex and Claude fix its reading before any output, as the user ordered.

## 5. The question asked

**Which code keeps small updates with no extra bytes?** On the records, only fewer roundings of the matrix: once-in-9, or R1, inside the existing PW queue.
- Step 299 (r3857) gives the KL of once-in-9 relative to every-write, by width: 0.062 at 4 bit, 0.263 at 3 bit, 0.671 at 2 bit.

**What its error costs a width cut:** under once-in-9, a cut to 4 or 3 bit costs about 4–16 times less than under every-write, while a cut to 2 bit costs about two-thirds as much.
- That would move the queue toward earlier state cuts. But at .50, 617–674 of the 768 heads and all KV end at 2 bit, and the choice-of-cuts menu is bounded at 0–2 points. So the price half of the question has little consequence.
- The right question is whether the code's longer texts are fidelity or artefact (section 3).

**Nearest published work:**
- **BDR + LRB (2610.15709)** preserves updates with no bytes added. It was judged by WikiText perplexity only: no long-generation accuracy, no falling widths.
- **PACE (2610.29545) and LeapQuant (2609.38166)** use periodic rounding at one global period with fixed widths.
- **STEPQuant (2609.38169)** studies which delta-rule state errors matter, with no falling widths either.
- None of them compares against an exact-state length.

**Strongest method for the goal:** GGA+PW (2610.39931) re-encodes at every step. It is already in the comparison and is the base of the method.

BDR has not been measured here as a code. It should be compared on KL if H2 makes R1 the candidate, because BDR is the simplest rival that also adds no bytes.

Requirements:
- 2026-12-30 20:29 "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": the code question is answered on the records, and step 429 decides between once-in-9 and R1.
- 2027-01-02 02:10 "v 내리는 거 하지마셈 … 방법적인 개선으로 해야지": no widening of the setting; every arm uses the settled widths and caps.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임": the test bears only on contribution 2, and the re-pricing side is shown to have little consequence.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": the exact-state arm separates a forgetting artefact from fidelity.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐": natural lengths compared in pairs against the exact arm; no forced deadline.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": the reading of step 429 is fixed with Codex and Claude before any output.
- 2027-01-01 11:29 "제미나이 사용 중지": Gemini has no role.

Sources:
- [STEPQuant, arXiv 2609.38169](https://arxiv.org/pdf/2609.38169)
- [Gated DeltaNet-2, arXiv 2605.22791](https://arxiv.org/pdf/2605.22791)
- [Gated Delta Networks, arXiv 2412.06464](https://arxiv.org/pdf/2412.06464)
- [NVIDIA ModelOpt linear-attention quantization kernels](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-3902/reference/generated/modelopt.torch.kernels.quantization.linear_attention.html)
- [The State Is Not the Bottleneck, arXiv 2611.18422](https://arxiv.org/pdf/2611.18422)
- [arXiv 2605.22791 (html)](https://arxiv.org/html/2605.22791)
- [HydraHead, arXiv 2606.20097](https://arxiv.org/pdf/2606.20097)
