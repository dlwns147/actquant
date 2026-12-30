## Next step for E-0194: read every arm at the same token count, not only the texts that ended

**1. What the user wants, and what the results show**

The user wants a better score or search that decides which state head or KV unit is lowered next (12-28 06:13, 12-29 17:00). It must be judged on long outputs beyond maths (12-30 16:51), on tasks that are quick and graded by rule (12-30 19:2x).

- **Ruled out:** gains from forgetting or from ending sooner (12-29 15:1x), using accuracy inside the score (12-28 21:44), token positions (12-29 23:41), and anything but the settled baselines (12-28 08:18).
- **What the results show:** X's lead comes from where the memory goes, not from the price. Within the memory wall, other cut orders win only 0 to 2 points (step 294 loop ended; step 293 dead). On maths and puzzles, texts that end are 95 to 100 % right in every arm.
- **The only content signal:** the interleaved counters. There X is within +2.6 points of what is reachable (step 300). The price is flat around X's KV weight (step 273: ×0.25 gives −0.15 [−1.13, 0.79]).
- **What the facts leave out:** step 306 judged KOR content only on items where both arms ended. X ended 89.4 %, so about 11 % of X's texts are dropped from that comparison. Ending is something the arm itself causes, so "uncompressed − X = −1.1 [−7.0, 4.3]" is read on a subset X selected, not across all 208 items.

**2. The cause: three explanations compete**

- **(a) Hidden content loss.** Damaged texts go on checking instead of ending, so content loss shows up as not ending. Predicts: an answer forced at the uncompressed text's own end point is worse under X than uncompressed.
- **(b) Ending only.** Rounding lowers the chance of closing the thinking (2612.29580; E-0191: weak writes lengthen texts), while content stays intact. Predicts: forced answers under X match uncompressed.
- **(c) The tasks carry no content load.** Predicts: no arm differs even when forced.

The evidence leans to (b): ended texts are equally right everywhere (step 305a: 97.1 / 97.1), and 2606.00206 finds the right answer inside up to 52 % of failed quantized reasoning texts. But (a) cannot be excluded while the comparison conditions on ending. Until it is, no score can be judged "on content" on any task where texts must end.

**3. The one test: forced answers at matched horizons on KOR-Bench logic**

- **Items:** the same 208 items as step 306 stage 2, same seeds, thinking on, cap .50.
- **Arms:** uncompressed (U), X, G, and the settled rivals N (8-bit state + PM-KVQ) and A (GGA+PW mean 5 bit + PM-KVQ, the strongest in step 214).
- **Horizon:** each item's t_u, the token count at which U's own text closed its thinking (from step 306 records). If an arm's text ends before t_u, its own answer counts.
- **The fork:** at t_u, copy the row as it is, with its KV and state at their current widths. Append `</think>` and KOR's own answer lead-in, and decode greedily for up to 64 tokens with no further cuts. This is a diagnostic only; the scoring rule "unfinished = wrong" is unchanged.
- **Grading:** KOR's rule grader. Also record the teacher-forced log-prob of the gold answer after the close, which is continuous and needs no judge.
- **Number read:** forced-answer right %, U − X, paired over all 208 items, with a bootstrap interval over items. X − N and X − A are reported beside it.
- **Cost:** one arm takes 0.3 to 0.4 card-hours, so about 2 GPU-h for five arms; under 30 minutes on gs14's 8 cards.
- **Kill / pass rule (frozen):**
  - **U − X ≥ 5 with the lower end > 0:** (a) holds. KOR carries content, and the gold log-prob at the forced close becomes the content judge. Next, run Codex's paired state/KV exchange (decided 18:53, item 4): byte-equal swaps at X's plans, judged by whether the price's predicted sign matches the measured change in gold log-prob. Its bar is frozen before the run.
  - **Upper end < 5:** content is intact at matched horizon, so KOR measures reach only. The counters stay the only content task, and X is near its ceiling there. Then ask the user the question below.
- **Forecast:** probably the second outcome, from step 305a, the −1.1 subset reading and 2606.00206. No number; it is unknown until measured.
- **Prepare now:** build the exchange runs before this result is read, so no cards sit idle (12-30 19:29).

**4. What not to do now, and which decisions were wrong**

- **Not now:**
  - More gates of published tasks: five failed, and the problem is the conditioning on ending, not the task.
  - More price or queue searches within the wall.
  - 720-line counters (its gate failed).
  - Caps under .50: the floor is .535, so a lower cap only shortens every arm's reach.
  - Forgetting arms, 9B, and PM-KVQ under fill (that one waits for the user).
- **Wrong:**
  - Step 306's frozen bar: it is read on the both-ended subset, so "no content lost under X" is not supported; it should say "not measured".
  - The 18:53 choice of LongGenBench: it failed its own gate and the user dropped it.
  - Step 305b's "most of the gain is form kept" stands.
- **Going on:** X stays the method on the main tasks, and that is right.

**5. What was asked, and the nearest work**

The question as asked assumes a content task can be found. The right question first is whether content and ending can be separated at all. Matched-horizon reading answers that on any task already gated.

The nearest work, opened: [2608.03401](https://arxiv.org/abs/2608.03401) compares paired runs at matched reasoning horizons. It reports the answer obtained when a run is stopped and the probability of the correct answer as separate measures. It has no compression, no memory cap, and nothing on state against KV. [2606.00206](https://huggingface.co/papers/2606.00206.md) quantizes weights only and does no matched-horizon forcing. ThinkBrake ([2510.00546](https://arxiv.org/pdf/2510.00546v3)) uses forced closing as a decoding method, not as a measure.

Question for the user (only after the second outcome): with KOR measuring reach only and the counters near ceiling, may a harder content task of our own design become the main content test, or should the score work stop at X?

Requirements:
- 12-30 17:08 "여러가지 테스트 해서 뭘로 사용할지 제안해": met by keeping KOR logic, read at matched horizon; the choice stays with the user.
- 12-30 19:2x "굳이? 왜 오래걸릴 만한 태스크를 쓰는거지": met with rule grading, no judge model, and 64 extra tokens per item.
- 12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": met, because the matched horizon takes ending out of the comparison.
- 12-28 21:44 "정답률을 직접 사용하는방법이잖아": met; forced accuracy and gold log-prob only judge, never enter the price.
- 12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지": met; the first outcome leads straight to a score test against X.
- 12-28 07:49 "더 낮출수 없으면 끝내야 하지않나": met; the fork is a diagnostic and the scoring rule is unchanged.
- 12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까": met; the horizon is a reading point, and the units stay state heads and KV K/V.
- 12-28 08:18 "베이스라인들은 결정한 세팅만 돌리라고": met; N and A run in settled form.
- 12-30 19:29 "GS14 는 왜 다안쓰고 있는거지?": met with all 8 cards and the exchange runs prepared before the gate is read.

Sources:
- [arXiv 2608.03401](https://arxiv.org/abs/2608.03401)
- [2606.00206](https://huggingface.co/papers/2606.00206.md)
- [2510.00546](https://arxiv.org/pdf/2510.00546v3)
- [2505.05315](https://arxiv.org/html/2505.05315v2)
- [2504.09858](https://arxiv.org/pdf/2504.09858)
- [2602.14444](https://arxiv.org/pdf/2602.14444)
- [2510.21398](https://www.arxiv.org/pdf/2510.21398)
- [EMNLP 2025.389](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.389.pdf)
