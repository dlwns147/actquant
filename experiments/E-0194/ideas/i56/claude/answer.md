# Which problem to work on now

## 1. What the user wants
The user's latest words replace the earlier ones. The goal is fixed memory, with KV and state lowered step by step as the output grows (12-24, 12-26). The contribution is **how** that is decided: (1) the score and search, and (2) the state quantizer while widths fall (12-27, 12-30). It must hold across hybrid models (12-31).

- **Progress counts only** as the chain related work → root gap → hypothesis → solution → method (01-02 15:57). Measurements count only as tests of that chain.
- **Ruled out:**
  - widening the setting: widths, caps or tasks (01-02 02:10);
  - scores built on accuracy (G-89, 12-28 21:44);
  - "does not end" as the axis or the credited gain (12-26, 12-29);
  - token level and shared pools for now (12-27, 12-28);
  - caps .70 and .80 for now (01-01);
  - forced ends with no stated criterion (12-26);
  - deciding alone (01-02).
- **Doubted:** that closeness scores (KL, JSD, gradient) are the only family (01-02 04:0x).

## 2. Kinds of approach, and what their results can say
- **Closeness prices (GGA Eq. 8, our stored-path price, KL/JSD).**
  - They were run widely on Qwen3.5-4B and Nemotron.
  - Our price beats GGA's head cost in KL by 10–24 % (r4252).
  - It never shows in answers: on Nemotron ZebraLogic the uncompressed model minus ours is 2.0 [−8.8, 12.7]. That test is too small: anything under about 10 points is invisible there.
  - KL also ranks the state's write schedule the wrong way. Rounding the state once every 9 writes gives lower KL than rounding at every write (.42), yet 6.75 points fewer right answers, and this repeats on new seeds.
- **A learned predictor plus direct search (AMQ-style, step 294).** It was judged by KL, so the same limit applies. The loop ended.
- **Per-text scores (415, 416).** Dead by forecast. Their power was low: a perfect chooser could have found at most 6.5 / 3.8 points.
- **Non-closeness, label-free scores.**
  - Log-prob of each plan on its own text (423) failed exactly where KL fails.
  - Agreement between two draws of the same item (425) met its bar, pooled +7.1 [4.8, 9.4]. But it mostly measures whether both draws end.
  - At a common deadline (426) the plans tie on right answers (0.0), so that verdict is parked.
- **State codec repairs (417, 418, 431).**
  - Slow heads lose 47–66 % of their net update at 4–2 bit.
  - Stochastic rounding halves that loss but nearly triples the read error.
  - An ideal FP32 carry would fix it, but it was never built.
- **Never run here, and set aside:**
  - learned online precision policies such as [arXiv 2604.04722](https://arxiv.org/pdf/2604.04722): their reward is accuracy, which G-89 excludes;
  - attention-mass token scores ([ARKV](https://arxiv.org/pdf/2603.08727)) and precision-versus-count trades ([BreadthKV](https://arxiv.org/pdf/2610.05685)): token level is deferred (12-27, 12-29);
  - low-rank state: widens the menu (01-02).

## 3. The problem, its cause, and the rival account
**Problem.** No score or state codec beats the baselines in answers. The records give one account of why: at the set caps, plans on the same menu differ almost only in whether a text reaches its end before memory runs out.

**The wall is the same for every order.** When every unit is at its floor width, the text stops (user rule, 12-28). So the stopping point depends only on the floor bytes, not on the order of cuts. The method's lead over PM-KVQ (+5.53 [2.52, 8.62] at equal measured peak, step 420) comes from using the state's bytes. In the user's words, the rivals use the memory badly (12-28).

**Inside the wall there is almost nothing left to win:**

| Comparison (right answers, points) | Result |
|---|---|
| W4 alone − method, texts ending inside the wall (422) | +1.78 [−1.17, 4.72] |
| Perfect per-item choice among four cut orders (427) | +0.75 (held out: +0.12) |
| Same choice on KOR logic (428) | at most 0.0 |
| State kept at 8 bit − method (432) | −2.50 [−5.50, 0.50]; KOR −0.48 |
| KV never cut − method (433) | −1.25 [−5.0, 2.5] |

**Consequences, with the 3-point bar as M:**
- For a better state codec at the same bits, U ≤ 0.5 on maths and puzzles, which is below M. It is closed under these conditions.
- A closeness score has at most about 1.8 points to win. That is why a 24 % lower KL shows up nowhere.

**Rival account.** Content damage does exist, but the texts that live longest under cuts are exactly the ones the wall stops. They are therefore missing from every "texts that end" ceiling. Only the common-deadline test (426) looks at them. Its one direct comparison, nothing lowered against the method, was not matched: 60 against 100 slots, and the texts differ before the first cut. It gave +3.5 [−2.5, 9.5] at 8K and −4.0 [−11.5, 4.0] at 16K. U is therefore not resolved.

## 4. The one observation to make next
**A matched content ceiling at the wall.** On the items the original model answers in 8–16K tokens (the length grouping the user asked for), at cap .50:

- **Arms.**
  - "Nothing lowered" (8-bit state with its write queue, 4-bit KV, above the cap).
  - The method.
  - GGA's order and our head order, if the matched prefixes allow.
- **Matching.** Same 100 slots and seeds. Every token up to the method's first cut must be identical; check this as in step 414.
- **Deadline.** At the method's own wall token, the thinking is closed and the answer is forced in every arm. The criterion is where the cap leaves no bytes at floor width, not a point of our choosing. It is a diagnostic only; the main score stays natural answers grouped by the original's length.
- **Readouts.**
  - Right answers at that deadline.
  - Agreement between the two draws, from the same files.
- **Size.** 158 items × 2 draws at 8K, plus the 16K class, as in step 426. The nothing-lowered arm goes on a card with room above the cap.

**What ends each approach (M = 3 points; U = the upper end of this matched gap):**
- If nothing lowered − method has its upper end below 3:
  - closeness scores, order search, and any content repair of the state are all closed in this setting;
  - the only route left is moving the wall through the state's floor bytes. The ceiling for that is in step 424: 1.42 MB buys 1.84–2.22 points, almost all at 4K.
- If it is at least 3: the stored-path price goes against GGA's cost in answers on exactly these items.
- Agreement as a score: it survives only if it orders right answers at the deadline (rank order on the four arms). Otherwise it is an ending proxy, and the user ruled ending out.

Settle the design with Codex and Claude, each proposing apart, before building (01-02 02:13).

**Question for the user:** if the matched gap is under 3 points, should the score contest move to where cuts start early (the counters task, already in the set), or is the claim utilization at equal peak?

## 5. What can run beside it
- **Wall arithmetic (files only):** floor bytes per arm, converted to wall tokens, for the method and all three baselines.
- **Queue cost:** the write queue is 1.6 of the 7 MB state. Cost a cheaper queue as a reach ceiling.
- **Related-work search** on non-closeness, label-free quality signals (self-consistency, memory-time), with links, feeding the next round.
- **Same ceiling on Nemotron ZebraLogic**, with enough items to narrow the ±10-point interval.

Requirements:
- 2027-01-02 15:57 "관련 연구 찾아서 근본적인 gap, hypothesis, solution, method…" (keep finding, from related work, the root gap, hypothesis, solution and method): met, because the one test decides whether any gap is left for a method.
- 2027-01-02 15:40 "근본적인 원인이나 해결책을 찾는 방향이 아니잖아" (this is not a search for the root cause or the solution): met. The cause of why scores don't order answers is named (the wall, no content room), and the agreement score outside the closeness family is scored in the same run.
- 2027-01-02 02:10 "v 내리는 거 하지마셈… 확장하는 형태로 하려는 거지" (don't lower V… why make it a widening): no width, cap or task is widened; the counters fallback is already in the set.
- 2026-12-30 20:29 "1. kv, state dynamic optimal mixed precision 을 위한… score 및 탐색 방법 2. …양자화 방법" (1. a score and search for dynamic KV + state mixed precision; 2. a quantization method): both are judged by their ceilings, U against M.
- 2026-12-26 01:41 "너무 출력을 길게 한다에 집중이 된 해결방법인데" (the solution focuses too much on long outputs): ending is removed by the deadline; agreement counts only if it orders content.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐" (is cutting off with no criterion meaningful?): the deadline is the cap's wall, and it is a diagnostic only.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아" (that method uses accuracy directly): no score uses accuracy; accuracy-reward policies are set aside.
- 2026-12-25 12:58 / 2026-12-26 18:33 (split items by the original's own length): the test uses the 8–16K class.
- 2026-12-28 10:46 "나중에 확장할 일" (a later extension): the shared pool stays out.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아" (working alone keeps leading you astray): the design goes to Codex and Claude first.
