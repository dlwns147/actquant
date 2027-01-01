**1. What the user wants, and what the results say**

The user wants a better method, not a claim: at fixed memory, KV and state fall as the text grows, with a state quantization method of our own and validity across hybrids. Ruled out: ending or length as the axis of cause or score, hand-added forgetting, forced ends, mixes of published parts as the claim, and rival rows in any form but the settled ones.

Established (Qwen counters, nothing lowered, plain code, r5190):
- Coding the 8-bit state at every write gives 46.0; once in 9 gives 49.5; nothing coded gives 50.2.
- The write rule is worth +3.50 [1.77, 5.27], and +1.98 on lines both wrote. What is left after it is +0.70 [-1.41, 2.77], not shown.
- The rule's KL gain shrinks as width falls: once in 9 / every write is .062 at 4 bit, .263 at 3, .671 at 2 (r3857); Nemotron .21 at 8 bit to .89 at 2 (r4120).

What the facts leave out or join wrongly:
- The "later endings" (r3913, r3918) come from another code: write correction, 2-bit dither, prompt state coded every 128 tokens, old prices. Once in 9 was never run on the main tasks in the plain code.
- Prices are not the cause there: fill with the old prices differs from G by 0.8.
- No exact-state row exists on the puzzles, so "later" has no reference.
- On counters once in 9 writes more lines (88.6 against 82.1); it is not slower there.
- Falcon (r5186) has once in 9 in all arms, Qwen's rivals do not: the two tables are different comparisons.

**2. Cause: three explanations**

- **A, fidelity.** Rounding at every write also erases old content, and that shortens puzzle reasoning; once in 9 gives back the original's memory and its length. Predicts end tokens: exact ≥ once in 9 > every write, already at 8 bit.
- **B, bundle.** Write constants fitted under every write, plus dither (heads over 1.5 × the exact norm 37 > 183), slow the heads under fill. Predicts that plain once in 9 ends like every write.
- **C, fold artifact.** The fold itself does harm. Predicts once in 9 ends later than exact.

A is the best supported, but not separated from B. For A: no looping tails, right among both-ended 97 / 97, and the user's own record that a more exact state does not finish more (8 bit with faster forgetting beat plain 8 bit; 16 bit worse than 8).

**3. What follows, and the first test**

Once in 9 is a published remedy (PACE, LeapQuant, ReplaySSM) that works here at equal bytes by filling GGA+PW's own queue. It becomes the base, not the claim.

Ceiling of any further state code on counter content:
- Beyond once in 9: U = 0.70 lines (50.2 - 49.5, r5190), under M = 1.9 (the bar of decided.md). Longer or adaptive periods and new roundings are closed there.
- From cuts: all cuts together cost +0.48 [-0.74, 1.66] (decided.md, 12-31 14:20), also under M.
- For the write rule itself: U = 4.21 (50.2 - 46.0), L = 1.77, point 3.5.
- On the main tasks U is unknown; the test below measures it.

**The test.** Qwen, the 8K class, 200 items × 2 seeds, X's seeds, plain code (no write correction, no dither, repaired prompt), one slot count in all arms, natural endings. The 8,192 mark is the class's own target length; the 7,168 mark is the one r3913 used.

| Arm | State | KV | Lowering |
|---|---|---|---|
| E | exact | exact | none |
| W1 | 8 bit, every write | 4 bit | none |
| W9 | 8 bit, once in 9 | 4 bit | none |
| Og1 | every write | method | .50 |
| Og9 | once in 9 | method | .50 |

Read, paired and by puzzles / maths: share ended by 7,168 and by 8,192, end token, right among both-ended.

- **Kill:** W9's puzzles ended by 8,192 fall below E's with the interval under 0 (C). Once in 9 then leaves the method, and the fold is taken apart by slips against position in the 9-cycle.
- **A** (E ≤ W9 < W1 in share ended): the later endings are the original's. Once in 9 is our state code in every arm of ours. The loss at .50 is reach, which belongs to the queue (contribution 1), not to the code.
- **B** (W9 within 3 points of W1): the old loss was the bundle. Og9 - Og1 ≥ 3 with the interval above 0 adopts it outright.

E - W1 on these rows is the missing U.

What can be ours in contribution 2 after A or B is at the wall, not in rounding. At 2 bit, queue and scales are 2,112 of 7,488 B a head, and there the queue earns least (.67, .89). Releasing slots as width falls was only half tested: V ran under every write, Q gave +4.0 [-1.5, 9.5]. One stronger test, after the one above.

**4. Not now**

- New roundings (always-nearest was right in 11 of 11 cells), new head prices, longer periods.
- Anything aimed at making puzzles end sooner.
- More Falcon seeds.

Decisions that were wrong or have lost their reason:
- 01-01 02:07, withdrawing once in 9 in answers on r3913 / r3918 / r4075: those were the old bundle, all in endings; r5190 removed the reason.
- 12-30, the frozen verdict "the codec line gives no answers": same.

Owed:
- Before the test: 81 (one slot count).
- Before any equal-memory claim: 2 (measured peak) and 34.
- Lost their reason: 22, 25, 30 (our head price is retired).

**5. The question asked, and published work**

"Without the later endings" assumes they are a fault of the code. The right first question is whether they are the exact state's own endings; and the user does not judge by ending.

- **Nearest published:** PACE (arXiv page opened). It rounds once every few tokens from a buffer and keeps slow heads at 8 bit. It has no width that changes during decoding and nothing on text length. LeapQuant and ReplaySSM are the same idea, per near.md.
- **Strongest method on file:** PM-KVQ on a GGA+PW state is in the comparison, but only with every-write coding. A periodic published state code is not a rival row.

Question for the user: may PM-KVQ be measured once more on the published periodic state code (once in 9, same bytes), as a second row beside its published form?

Requirements:
- 2026-12-30 20:29 ("2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"): the test decides whether once in 9 is the state code; what is ours is sought at the 2-bit floor.
- 2026-12-26 01:41 ("답을 길게 하냐 여부만 가지고 결정해도 되는거냐고"): endings are read against the exact state, not used as the verdict.
- 2026-12-29 15:1x ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고"): every-write's earlier endings are not credited.
- 2026-12-26 22:37 ("기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임"): natural endings only, inside the class set by the original's length.
- 2026-12-26 20:31 ("단순히 받아들이는게 아니라 … 우리의 기여점을 확실하게"): once in 9 is told as a published base.
- 2026-12-28 08:18 ("이제 결정한 세팅만 돌리라고 베이스라인들은") and 2026-12-31 20:35 ("이건 뭐에 맞춰서 하는게 맞지?"): rivals stay as settled; the extra row is asked, not run.
- 2026-12-29 17:00 ("더 나은 점수, 방법, 해결책을 찾는게 목표"): the test changes the method's code and is judged against Og.
- 2026-12-31 02:27 ("하이브리드 모델들에 일반적으로 통용되는 방법"): the write rule already holds in KL on Nemotron and Falcon; answers there follow the Qwen outcome.
- 2026-12-23 ("배분을 바꿔가면서 시험하는 건 필요할떄만"): no arm changes the allocation.

Sources:
- [PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States](https://arxiv.org/abs/2610.29545)
- [LeapQuant](https://arxiv.org/pdf/2609.38166)
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/pdf/2611.38968)
- [Low-Bit Recurrent States in Hybrid Language Models](https://arxiv.org/pdf/2609.30950)
- [When Dynamic Scaling Fails](https://arxiv.org/pdf/2610.15139)
- [Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/pdf/2611.01864)
- [DAMP](https://arxiv.org/pdf/2608.27513)
- [LinQuant](https://arxiv.org/pdf/2610.39418)
- [SinkState](https://arxiv.org/pdf/2611.14246)
