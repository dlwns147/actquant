# Which problem to work on now

## 1. What the user wants

When quotes conflict, the later one counts. The user wants two things:
- **A score and a search of our own.** They decide how KV heads and state heads are lowered one at a time as the output grows under a fixed memory (12-27 17:48, 12-28 06:13).
- **A state quantizer that still works while widths fall** (12-30). Both must hold for hybrid models in general (12-31).

What the user ruled out:
- heuristics, and accuracy used inside the score (12-28 21:44);
- ending or output length as the axis of the cause (12-26, 12-29);
- grouping units (12-27 19:33) and token positions (12-29 23:41);
- forgetting, unless it is shown to be general;
- the GGA+PW + fixed-KV arm (01-01 00:58);
- caps of .70 and .80 for now;
- a memory pool shared across texts: "나중에 확장할 일" (12-28 10:46).

The task set is fixed: maths, puzzles and KOR logic (01-01 18:03). The latest ask (01-02 02:05) is why each contribution fails: a mechanism with numbers and a test that could refute it.

## 2. Kinds of approach and what the results can say

- **Additive per-unit prices plus a greedy queue.** This covers ours, GGA, PM-KVQ, STEPQuant and MultiAlloc. It was run heavily on Qwen3.5-4B, 200 items × 2–4 draws a cell.
  - Our state-head price lost to GGA's published cost (step 383: −3.75 [−6.6, −0.9]).
  - The claim for our KV price was withdrawn (396: +1.25 [−1.4, 3.9]). It beats a random head order (397: +3.8), mostly through texts that finish.
  - Order tests ended at step 406 with intervals of about ±4.4. So order effects up to about 4 points are not excluded; the scope is too small to say "no effect".
  - The forecasts miss the dearest heads by 34–44× (r4168), and squared error does not order state codes (410e).
- **Timing: cut one unit only when memory requires it.** The content gain is shown on Qwen (+2.5 and +6.5, steps 393 and 399) and on Falcon-H1R (+4.3, step 398). This is where the content gain of "our method" comes from.
- **The lead over PM-KVQ comes from reach.** Reach means how many tokens fit before the memory wall. Inside each rival's own length limit, the gaps are +1.2 to +7.5, and only one is clear of zero (pool202). The lead is equal at measured peak only at 4K and 8K at the .50 cap (r5362, r5371). It rests on one model, with rivals ported by us.
- **State codec changes.**
  - Rounding once in 9 writes (published) removes 58–70 % of the KL. But it loses −3.0 [−6.0, 0.0] on the main tasks, all of it maths texts that end later (399d).
  - Every correction of ours failed: steps 410, 412, 417 and 418.
  - A rotation on the read axis passed on Nemotron's KL but was 2.2× worse on Qwen (r4225).
  - One value channel per head holds about half the rounding error, because the codec sets its scale per column (410f).
- **Whole-plan surrogate (AMQ style).** I found no answer-scored run of it. A score per text is dead (416), and no text effect was found (415).
- **Memory shared across texts.** This is files only (pool413b): texts cut by memory drop from 28–43 % to 0 % at the same total. It is the largest lever on file, and the user has set it aside.
- **Eviction (BreadthKV, ARKV).** Deferred by the user to the token stage.

A live search found no published per-step split of memory between KV and recurrent state beyond [2611.38968](https://arxiv.org/pdf/2611.38968).

## 3. The problem worth solving now, and its cause

**Under the present caps, menu and tasks, the score and the search have almost nothing left to win.** "Nothing lowered" is the best content any plan can reach with our starting codes.
- **At .60:** nothing lowered minus the method is −1.17 [−4.08, 1.75] (step 407).
- **At .50, counting texts that end inside the wall:** +0.83 [−1.96, 3.67]. The misses there are texts longer than the memory holds at the floor widths, not texts that the cuts made longer.
- **Counters:** the gap is +1.0 on Qwen and +0.67 [−0.46, 1.90] on Falcon.

The content that is lost sits in the starting codes instead. On counters, the uncompressed model leads the 8-bit, every-write state by +4.7 to +7 points (steps 399 and 402), and no cut order can reach that.

**Mechanism, as the records support it:**
- The damage of single units is close to additive and smaller than the noise of 200 items.
- Timing takes the content gain.
- At .50 the floor bytes per token set the reach, whatever the order.

**Rival account:** the room exists but this instrument cannot see it. The KOR cell at .50 is still open: nothing lowered leads by +2.88 [−0.24, 6.01]. But that number includes reach, because it was not computed inside the wall.

## 4. The observation that separates the two

Compute the KOR-logic part of step 407 at .50: for each item, count "nothing lowered" as right only if the text ends inside the method's own wall for that item. Then pool it with the maths and puzzle cells of step 407 at equal weight per task, as mk409 does. This uses the stored texts and walls, costs 0 GPU-h, and takes about an hour.

- **M = 3 points** (the project's bar).
- **U:** 3.67 from the present cells (upper end of step 407 at .50), and 1.75 at .60.
- **If the pooled upper end is below 3:** the score-and-order line (contribution 1) is closed on the set tasks at both caps. Only a lower floor cost per token, i.e. the state or KV code (contribution 2), can move answers.
- **If it is 3 or more, with a point estimate of 1.5 or more:** build the ceiling that is owed since 12-31 05:06. That is a queue whose every next cut is the unit with the smallest measured KL per byte on the text's own continuation (fork at each cut, the 8 cheapest candidates by price), run on KOR at .50, 208 items × 2. About 12 GPU-h. Its lead over the method ends contribution 1 if its upper end is below 3.

A whole-plan surrogate, the kind nobody here has run, falls under this same ceiling: it is closed whenever U < M.

## 5. What can run beside it, whatever the outcome

- The measured peak for the .60 cells and for 16K. Only 4K and 8K at .50 are measured.
- The step 407 ceiling on Falcon-H1R, on the main tasks, for generality.
- A test of the loud-channel cause on the main tasks: a scale per value row, at the same bytes, in the every-write code. This is the one codec cause on file (410f) that has not been repaired at answer level.

Question for the user: since sharing the memory across texts is the only measured lever that removes the wall (28–43 % of texts cut → 0 %), may it come in now, instead of later?

Requirements:
- 2027-01-02 02:05 "안되는 근본적인 원인이 뭔데?": section 3 gives the mechanism with its numbers, and section 4 gives the test that could refute it.
- 2027-01-02 02:04 "큰 기여가 아니잖아": V at 1 bit and other menu tweaks are not recommended.
- 2026-12-30 20:29 contributions 1 and 2: the test decides which of the two can still move answers.
- 2026-12-31 02:27 "다른 하이브리드…": a Falcon-H1R ceiling runs beside.
- 2026-12-27 17:48 "어떻게 점진적으로 낮추느냐가 기여": the measured-damage ceiling queue is kept for the case where room is found.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법": accuracy appears only in the verdict; the ceiling queue uses KL.
- 2026-12-26 01:41, 2026-12-29 15:1x (ending is not the axis): "ended inside the wall" is used as a count of what can be compared, not as a score.
- 2027-01-01 18:03 (task set): KOR logic is in the observation.
- 2027-01-01 17:38 (no .70/.80): only .50 and .60 are used.
- 2026-12-28 10:46 (shared pool later): asked as a question, not started.
- 2026-12-29 23:41 (no token positions): the units stay single heads.
