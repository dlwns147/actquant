I've finished reading and am writing the answer. **Short version:** don't run J. Closeness scoring has nothing left to win in answers here, and by the records no step on contributions 1 or 2 inside the present setting can earn 3 points.

## 1. What the user wants, and what the results show

**What the user wants.** A better score and search for lowering KV and state together during generation (contribution 1), and a better state quantizer for falling widths (contribution 2). It must be derived, not hand-tuned, and hold for hybrid models in general. Only progress on those two counts (01-02 02:12).

**What they ruled out.**
- Widening the setting: V below 2 bit, new caps, token position (01-02 02:10).
- Crediting allocation with texts that end sooner, unless that holds across long-output tasks (12-29).
- Scores built from accuracy (12-28 21:44).
- Working alone: every turn is settled with the other models first (01-02 02:13).

**What the results establish.**
- At equal measured peak, the method leads PM-KVQ on a mean-5-bit GGA+PW state by +5.53 [1.72, 9.52]. That lead comes from texts that end within memory (reach), and the user counts it as rivals using memory badly.
- At .60 memory, no allocation has room: W4 alone minus the method is −1.3 [−4.3, 1.6] (r5288).
- At .50, inside the method's own memory wall: nothing lowered minus method +1.06 [−1.44, 3.59], W4 alone minus method +1.78 [−1.17, 4.72] (step 422). The misses are texts longer than memory holds (step 407).

**What the researcher's facts leave out.** Step 423's failed pair is an ending pair, not a content pair. Once-in-9 is 7.25 points worse, but among texts both arms ended it is +0.68 [−0.3, 1.8]. Across all five pairs, the net right answers among pairs where both ended inside the same limit are −3, +1, 0, −2, +2 out of 124–194. The GGA-order reversal also weakens with new draws: +2.2 [−1.0, 5.4].

## 2. The cause of what stands in the way

There are two competing explanations:
- **(a) The objective is wrong** (decision of 01-02 02:22). This predicts plans differing in content that closeness ranks wrongly.
- **(b) Closeness measures content correctly, but in this setting plans barely differ in content.** The answer gaps come from reach and from when texts end. This predicts small both-ended differences everywhere, and D right wherever content really differs.

(b) fits every number. D passes all three counter pairs, where content does differ (+2.0 to +3.55 lines). It "fails" only where the gap is endings. D sits level with given-text KL because both measure the same thing. Published work points the same way: 2606.00206 finds that KL's effect on length sits at a few high-entropy "wait / but" tokens, separate from content.

## 3. What follows, and the one test first

**J: not now.** J judges answer identity, which only matters for texts that end. Its ceiling U is the both-ended content difference, which is at most about 1.6 points on the pairs on file, below M = 3.

**No score lever reaches 3 points.** At .60 the ceiling is 1.6. At .50 every unit is already at its lowest width, so the order of cuts cannot move the wall.

**No state-code lever reaches 3 points either.** The wall moves only with the bytes of the lowest setting. Even deleting all 2,112 B of queue and scales per 2-bit head for free (1.62 MB, about 352 tokens of 2-bit KV) would buy only about 1.6 points:

| Length | Points per token (from .60 − .50 gains over 10 % memory) | Points for 352 tokens |
|---|---|---|
| 4K | 9.2 / 1,178 | 2.7 |
| 8K | 8.1 / 1,949 | 1.5 |
| 16K | 5.1 / 3,490 | 0.5 |
| Mean | | 1.6 |

That is below M = 3, so this lever is closed even at zero cost.

The only content loss of 3 or more on file is coding the 8-bit state at every write: 3.5 [1.8, 5.3] counter lines. The published once-in-9 rule already recovers it (49.5 against 46.0). Anything of ours beyond that has a ceiling of 0.70 (decision of 01-01 11:47). So no ONE step earns 3 points.

**The test to run first** (files only, 0 GPU-h) measures U for every closeness score at once:
- **Arms:** every plan pair with answers on file at .50 and .60 (the five pairs in step 423, the counter pairs, Og–Of at 4K and 8K).
- **Measure:** the difference in right answers counted only within the shorter arm's wall, as step 407 did. Don't use "both ended", because that set is selected.
- **Output:** per pair 95 % intervals and a pooled value.
- **Kills the current course:** any pair, or the pool, with an upper end of 3 or more. That pair is where J runs next, on exactly those texts.
- **If every upper end is below 3:** closeness scoring for answers ends. D is kept as the content meter for contribution 2, and the user gets the question below.

**Owed list.**
- Nothing on it needs to come before this test.
- 97 (full-distribution reverse KL for Of–Og) and 96 (regeneration against LoopKV / KVSteer) have lost their reason: the failure is explained by endings, and D did not pass.
- 93 (the plain published arm as the simplest rival) stays, before any new score goes to answers.
- 49 is covered by step 409's integer-program rows, except at .70 and .80, which are on hold.

## 4. What is not to be done now

- **J, a replay program, or any new closeness form.** Their ceiling is below M.
- **Queue or scale shrinking.** Its ceiling is 1.6 even at zero cost.
- **Shrinking the exact window** (about 4.1 points if the window were entirely free). It is KIVI's setting, and changing it widens the setting.
- **More order or period variants.** Steps 415, 416, 418 and 419 and rule371 are on file.

**Decision that was wrong:** 01-02 02:22, "the root cause is the objective". It read an ending gap as a content failure, against the user's own rule that endings are not credited. The step 423 verdict should be re-read as: D passes on content and does not apply to endings.

## 5. The question asked, and the user's choice

"Does score work by closeness end here?" For answers in this setting, yes. But the reason is not that closeness is wrong; plans differ by less than 3 points in content.

Nearest published work on file:
- **2611.28318 and LoopDelta:** a divergence-proxy gain, no accuracy gain. Neither separates endings from content.
- **PM-KVQ on GGA+PW @5:** the strongest rival on file, and it is in the comparison.
- **2604.13440:** reports KL ranking layers well for SSM hybrids on perplexity. That is consistent with (b).

Question for the user: since the records cap any better score or state code at under 3 answer points inside the widths, caps and tasks you fixed, should progress on contributions 1 and 2 be judged by content kept at equal memory (counters, D), where plans do differ?

Sources: [2606.00206](https://arxiv.org/abs/2606.00206), [2604.13440](https://arxiv.org/pdf/2604.13440), [2611.30835](https://arxiv.org/pdf/2611.30835), [2504.04823](https://arxiv.org/html/2504.04823v2)

Requirements:
- 2027-01-02 02:10 "ㄴㄴ v 내리는 거 하지마셈 … 확장하는 형태로 하려는 거지": no widening is proposed (window and V below 2 bit set aside); the open choice is put as a criterion question.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임": the reach lead is not called progress; the ceilings are given for contributions 1 and 2 only.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": the test proposed is files only and goes to the other models before anything is built.
- 2026-12-29 15:2x "망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨" (with 12-26 "출력을 끝내지 못한다 자체로 … 휴리스틱"): ending gaps are kept apart from content, which reverses the step 423 verdict.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아": no score is built from accuracy; answers only judge.
- 2026-12-26 18:4x "JSD나 다른 방법에 대해서도 고려하고 있나?": closeness scores are judged by their measured ceiling, and D is kept as the content meter.
- 2026-12-30 20:29 contributions 1–3: every lever is bounded by U against M = 3 for contribution 1 or 2.
