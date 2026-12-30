# What to do next in E-0194: evaluate content on one published long-output task, then rerun G against X there

## 1. What the user wants, and what the results show

The user's latest words set the aim. They want a better score and search that decide which state head or KV head is lowered next, at a fixed memory as the output grows (12-27, 12-29 17:00). It must be judged on "long outputs in general", not maths alone (12-30 16:51). Gains from forgetting or ending sooner do not count for the allocation unless they hold generally, and their cost must be weighed (12-29 15:1x, 15:2x). The user asked to "test several tasks and propose which to use" (12-30 17:08). Token positions, grouping, 32K runs and extra baseline variants are ruled out.

What the results establish:
- **Main tasks measure only whether texts end.** Texts that end are 97–100 % right in every arm. All of G's loss to X (−3.5 at .50, −4.5 at .60) is texts that do not end, mostly puzzles.
- **The counters measure content.** G beats X by +3.8 [2.0, 5.8]. X leaves the asked format in 77 of 100 texts, against 8 for G and 6 for the uncompressed model.
- **A result the facts leave out (step 300a).** With the state rounded once in 9 writes (G's write rule), the first-order price predicts measured whole-state KL at 0.90–0.97 of its value at 6, 4 and 3 bit. With rounding at every write (X's rule), the same price was badly off: 14 against 75 at 4 bit. So the price is only valid under G's write rule.
- **Still unexplained:** why G's puzzles end later, why the price is 1.49× off at 2 bit, and why a third less KL gives no more right answers on the main tasks.

## 2. The cause

Two explanations compete:
- **(a) The price misses feedback through the model's own words.** This predicts that lower KL fails to help content too, so G ≈ X on the counters. That was refuted: +3.8.
- **(b) Rounding at every write acts as extra forgetting.** X ends maths and puzzles sooner but loses instructions and format over a long output. G keeps content and ends later. This predicts that G loses only on tasks decided by ending and wins where old content matters. All of 305a and 305b fit it.

I find (b) best supported. So X's lead on the main tasks is exactly the "ending sooner" gain the user does not credit. The obstacle is the evaluation, not the score.

## 3. What follows

**(1) The evaluation.** Candidates I checked:
- **LongGenBench** ([2409.02076](https://arxiv.org/html/2409.02076v7), ICLR 2025). Four scenarios (diary over 52 weeks, menu, skyscraper, urban plan), 16K or 32K output, strictly sequential. The model must place one-off, range and periodic instructions at the right week or floor, so it must count from its own earlier output. Scoring splits the output by rule, then Llama-3.1-8B gives a yes/no per segment. Published uncompressed scores at 16K, completion / instructions met: Llama-3.1-8B 93.5 / 22.0, Qwen2-7B 60.0 / 16.1.
- **LongProc** ([2501.05414](https://arxiv.org/abs/2501.05414)). Rule-graded at 0.5K, 2K and 8K output. Path traversal mostly needs only the model's last step. Theory-of-mind tracking (33.4 % right) and countdown already failed our gates.
- **Tower of Hanoi move lists.** Qwen3-4B makes an illegal move around move 23 at 7 disks ([2509.24210](https://arxiv.org/pdf/2509.24210)), which is under 2K tokens, too short.
- **KOR-Bench logic.** Its subset passed only after we looked, and its errors are format or knowledge, not old content.

**Recommendation: LongGenBench 16K, thinking off.** It is the published version of our counters: content and format kept across a long output.

**The one test, run first** (gate and room together):
- Items: 100 (25 per scenario), 1 seed, thinking off.
- Arms: uncompressed; nothing lowered (8-bit state with PW, KV 4 bit); X; G.
- Memory cap: .50 of the nothing-lowered memory at 16,384 tokens. The .50 is the user's setting; 100 texts as in 305b.
- **Kill numbers:**
  - Uncompressed completion below 85 (the step 306 gate), or uncompressed instructions met (the paper's STIC-2) below 10 (floor).
  - Uncompressed minus X below 4 points: no room, by the rule decided at 15:56.
- **Forecast:** unknown. Qwen3.5-4B has not been measured on it. The published 7–8B scores above make a low but non-zero score plausible.

**(2) The method experiment, using those same rows.** It asks whether G minus X is at least +3 with its interval above 0, both in instructions met and in correctness among completed segments.
- **If G wins:** the score becomes the first-order price taken under G's write rule. That is the argument the user asked for (12-26 02:41): the gradient-type price is natural; it fails under rounding at every write (14 vs 75); G's write rule makes it valid again (0.90–0.97).
- **Outcome that would change the score:** if G is not ahead even with a third less KL, KL on fixed texts is not a content score either. The price must then be measured on the arm's own generated continuations.
- **State against KV:** keep one unit (KL per freed byte). Step 273 already showed X's balance is near its best (KV price ×8 gave +2.2 recall errors). Revisit it only if X loses content through KV, which would show as wrong recalls of far-back instructions.

## 4. Not to be done now, and which decision was wrong

**Not now:**
- More maths or puzzle verdicts for the write rule or the score. They read ending only.
- Price reweighting; the predictor/direct-search loop ended at step 294.
- Key-row pruning (the user doubted it), 9B, token positions, 32K, and the published thinking-on tasks at 16K, which mostly do not end.

**Wrong:**
- **Step 305's frozen verdict** "the codec line gives NO ANSWERS; X stays the method". It was reached on tasks that cannot see content, and X's lead there is the uncredited ending gain.
- **Step 306's thinking-on gate.** Requiring "ends ≥ 85" with thinking on selects for ending again.
- **Partly right:** the 16:55 rule's branch "counters ≥ 3 above 0 → do the rivals gain as much under G's write rule" was triggered. It stays right, but it collides with the user's settled baselines.

## 5. Nearest published work, and the questions for the user

- **What is published:** fill is close to the merge every m steps in [2610.15709](https://arxiv.org/abs/2610.15709) and to the PW queue. [2611.01864](https://arxiv.org/abs/2611.01864) shows that rounding errors of successive steps reinforce each other.
- **What none of them has:** price validity as the reason for the write rule, and choosing state and KV units inside one queue.
- **One sign that disagrees:** [2612.29580](https://arxiv.org/abs/2612.29580) finds that nearest rounding makes texts longer, the opposite direction from ours.

Questions only the user can answer:
- May LongGenBench (its built-in LLM judge included) be the content evaluation beside MATH and ZebraLogic?
- May PM-KVQ rows be run under the same write rule as a reference only?

Requirements:
- 2026-12-30 17:08 "여러가지 테스트 해서 뭘로 사용할지 제안해": several tasks compared, LongGenBench 16K with thinking off recommended, choice left to the user.
- 2026-12-30 16:51 "왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지": the next test is off maths, and checks whether forgetting helps or hurts content in long output.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": X's main-task lead is not credited, and step 305's verdict is set aside.
- 2026-12-29 15:2x "당연히 그에대한 trade off도 고려해야하고": X against G weighs ending against keeping instructions on one task.
- 2026-12-26 02:41 "gradient 를 쓰지 않는다면 어떤게 문제라서…": the price fails under rounding at every write (14 vs 75) and G's write rule makes it valid (0.90–0.97).
- 2026-12-29 17:00 "더 나은 점수, 방法, 해결책을 찾는게 목표": the score changes if G does not gain content.
- 2026-12-28 08:18 "베이스라인들은 이제 결정한 세팅만": rivals under G's write rule are put to the user, not run.
- 2026-12-29 23:41 "토큰 단위는 지금 고려할게 아니라니까": units stay one state head and one KV head's K or V.
- 2026-12-28 01:15 cap as a ratio, and 01:22 ".50": the test uses .50.

Sources: [LongGenBench](https://arxiv.org/html/2409.02076v7) · [LongProc](https://arxiv.org/abs/2501.05414) · [BeyondBench](https://arxiv.org/pdf/2509.24210) · [2511.09030](https://arxiv.org/pdf/2511.09030) · [2510.15974](https://arxiv.org/html/2510.15974v1)
