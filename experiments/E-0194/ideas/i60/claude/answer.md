**Recommendation.** The records show that no new score, search or state code can gain 3 points over the present method inside the setting the user fixed. The one larger loss that a method could still reach is in the state's write rule, and whether it is real is checked by one run. Whether to go on inside the fixed limits is a choice only the user can make.

**1. What the user wants**
The latest words replace the earlier ones. The user wants a fundamental gap, then a hypothesis, then a solution and a method for two contributions:
- (1) a score and search for lowering KV and state together;
- (2) a way to quantize the state while its widths fall.

Limits the user set:
- The method must hold across hybrid models.
- Any gain must come from the method inside the setting as it is: widths, caps (.50 / .60), tasks (MATH, ZebraLogic, KOR logic, counters beside). Widening the setting is ruled out (01-02 02:10), and so are V below 2 bit and token-level units (12-29).
- The score should lie outside the closeness family (KL, JSD, gradient) and be backed by related work (01-02 04:24, 15:38).
- Accuracy must not build the score (12-28), and "the text does not end" alone is heuristic (12-26).
- Nothing that turns the work is decided alone (01-02 02:13).
- Only progress on contribution 1 or 2 counts (01-02 02:12).

**2. Approaches, and what the results can say**
- **Closeness scores** (GGA Eq. 8, our stored-path price, replayed KL, a learned predictor), run at length:
  - Queue ranks between GGA's cost and ours agree at .97–.99 (step 191).
  - The predictor loop ended with nothing 3 % below X (step 294).
  - Choosing heads by our price earns +0.41 over GGA's order in answers (step 330, 100 counter texts).
  - A perfect item-by-item choice among four cut orders gains +0.75 [0.12, 1.50] (step 427). This bounds only those four orders and only finished texts.
- **Ceiling for any order, with no rival test needed.** "Nothing lowered" is the zero-damage ideal, so its gap to the method bounds what any order can gain:
  - at .60: −1.17 [−4.08, 1.75] (step 407), so the problem is closed there;
  - at .50: +0.83 [−1.96, 3.67], and +1.06 [−1.44, 3.59] over three tasks (step 422). The largest effect these could hide is about 3.6 points, so .50 is not resolved.
- **Reach.** The method's +5.5 [2.5, 8.6] over PM-KVQ at equal measured peak (step 420), and its +10 over the best fixed state (step 401), both come from texts finishing before memory runs out, not from content. The last token that fits (the "wall") is set by the lowest widths on the menu, so any rule that lowers both parts to that floor reaches the same place. Room76 finds 10–28 points of texts that do not finish inside the wall. No score can move that.
- **State write rules** (every write; once in 9 as in [PACE](https://arxiv.org/abs/2610.29545) / [LeapQuant](https://arxiv.org/pdf/2609.38166); stochastic rounding):
  - Qwen counters: once in 9 gains +3.5 [1.8, 5.3] (step 399b) and comes near the exact state (49.5 against 50.3).
  - Maths and puzzles: once in 9 loses 4.5 [0.4, 8.8] to the exact state (step 429), while every write is level with it. All of the loss is texts that end later.
  - Falcon: nothing is left over stochastic rounding (step 435, one model and one task).
- **Kinds nobody here has run:**
  - a closed-loop stability score (how fast a head's error recursion grows under the codec; step 410e saw runaways but did not price them);
  - the coverage model ([2607.12266](https://huggingface.co/papers/2607.12266.md), not opened).
  
  Both are set aside as scores: the ceiling above caps any ordering at 1.75 points (.60) and 3.67 points (.50).

**3. The problem most worth solving now**
The problem is that the two published write rules swap places by task. Every write loses content on counters; once in 9 makes maths reasoning longer.
- **Cause, as far as the results go:** at low widths, slow heads lose 47–66 % of each step's net change (step 431). Rounding less often removes most of the content loss (step 418). Retention still does not order the two rules (step 430, rule open).
- **Rival account:** the maths loss is noise. At nothing lowered, once in 9 minus every write is −3.1 [−7.5, 1.1], not shown. The batches also differ, and texts part after 118–143 tokens (r5424).

**4. The observation that separates them**
Run both write rules with nothing lowered (8-bit state with the PW queue, 4-bit KV), as two arms with an identical batch (60 slots, the same batch order, the same seeds):
- 8K maths + puzzles, 200 items × 8 draws;
- the 100 counter texts × 4 draws.

Read on each arm:
- right and ended;
- right among texts both arms end;
- text length against the exact state.

What ends each account:
- **Reversal is real:** once in 9 minus every write on maths is ≤ −3 with the upper end below 0. Then contribution 2 has a concrete target: one code that is exact-level on both tasks. Build it with Codex and Claude from the step 430/431 mechanism.
- **Noise account:** the interval lies inside ±3. Then adopt the published once-in-9 rule as the method's state code. The state-code problem closes as an engineering fix, not a contribution.

Cost: about twice the arms of step 429.
- **M** = 3 points per task.
- **U** over the deployed method (every write):
  - counters: +4.2 (exact minus every write, [1.8, 6.6], step 399b);
  - maths + puzzles: +1.4 [−2.5, 5.1];
  - KOR: about 0 (W4 alone minus nothing lowered −1.44).
  
  Pooled, U is under M. Only the counters cell exceeds it.

**5. What can run beside it, whatever the outcome**
- Add two draws to the nothing-lowered arm at .50 (step 407 cells). If the upper end falls below 3, the score problem is closed in this setting, whatever score family is tried.
- Write the literature → gap → hypothesis chain for a stability score as a statement, with the ceiling above attached. This needs no GPUs; Codex, Claude and Gemini propose blind.
- Close the method's +0.09 GiB peak gap (page pool under the present drivers).

**Question for the user:** the records put everything any score, search or state code can still gain inside the present widths, caps and tasks at under 3 points pooled, and the only larger loss is texts longer than the memory holds at the lowest widths. Should the work go on inside these limits anyway, or may one limit move: token-level KV, or a cap below .50?

Requirements:
- 2027-01-02 15:57 "관련 연구 찾아서 근본적인 gap, hypothesis, solution, method": the sections follow gap → hypothesis → deciding test, and the run tests a cause.
- 2027-01-02 04:24 "KL 말고 다른 방향": non-closeness kinds are named; set aside by the measured ceiling, not by taste.
- 2027-01-02 02:10 "방법적인 개선으로 … 확장하는 형태로 하려는 거지": nothing widens the setting; moving a limit is put to the user as a question.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상": the recommended run decides contribution 2 one way or the other.
- 2027-01-02 02:13 "너혼자 하니까": the rule is built by Codex and Claude, with Gemini proposing only (01-02 16:26).
- 2026-12-30 20:29 contributions 1–3: 1 is bounded by its ceiling; 2 is the problem chosen.
- 2026-12-31 02:27 other hybrids: the Falcon result is kept and the rule must hold there.
- 2026-12-29 15:1x ending gains are task-specific: length is only a diagnostic; the verdicts are right answers and content.
- 2027-01-01 18:03 task set: maths, puzzles, KOR logic, counters beside.
