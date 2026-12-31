1. **What the user wants, what they ruled out, and what the results show**

The user wants three things (12-30): a better score and search for lowering KV and state together as the output grows; a state quantization method made for widths that fall; and a method that holds on hybrid models in general, tested on small hybrids from other families (12-31). They ruled out several things:
- scores built from accuracy or from "the text does not end";
- added forgetting, unless it proves useful on long outputs in general;
- grouping, token positions and eviction;
- reshuffling plans for its own sake.

They also said that our lead over published rivals is not our contribution, because those rivals use the memory badly (12-28).

The results establish two things. Lowering late, with one queue over state and KV, cuts KL to about 0.1–0.5 of PM-KVQ on every hybrid tried. Rounding once in 9 writes holds on all four models. The head score (the stored-path price, SP) does better than GGA's head cost in KL on Qwen (0.76 at 4K, 0.90 at 8K) and on Nemotron (0.78–0.89). It does not on Tiny-R (1.10). On Falcon-H1R-7B the result is void (r4323).

They leave one thing unexplained: no answer result supports the head choice anywhere. The fact sheet leaves out three points from the records:
- Finished texts are 95–100 % right in every arm, so the losses are texts cut off by full memory.
- At equal reach, a better choice of cuts can win only about 0–2 points (the "ROOM" fact).
- KL has already ordered plans the wrong way for answers (KL 35.4 against 21.2, answers 84.4 against 77.0).

2. **The cause of what stands in the way**

There are three competing explanations:
- **(a) Wrong settings.** Head choice does move answers, but the settings tried had no room (Nemotron: U 39.2 against J 37.3; large puzzles: uncompressed 3.9 %). This predicts a gap in proportion to the KL gap wherever there is room.
- **(b) The effect is too small.** At equal state bytes and an identical schedule, a 10–30 % KL change on errors that already cost little content moves answers by under a point. This predicts G−W ≈ (W/G − 1) × the content loss.
- **(c) KL is the wrong proxy.** KL on given texts does not track answer damage, so the sign may even flip.

(b) is best supported, with (c) as a standing risk. Every forecast of V, T and the write correction overstated the answer gain, and the room analysis already caps cut choice at about 2 points.

3. **What follows, and the one test to run first**

Arithmetic for the Qwen counters test (W against G), from r4072 and r4252:
- G loses 3.8 points of content on lines both arms wrote.
- W/G KL is 1.11 at 8K, and the counters run to about 12K tokens.
- So G−W ≈ 0.11–0.32 × 3.8 ≈ 0.4–1.2 points.
- The bar is M = 1.5, and the paired interval is about ±1.

U < M, so that test cannot decide on file. It closes the head-order lever in answers on Qwen counters, not the problem.

**The one test:** re-take the Falcon-H1R-7B prices on the repaired forward pass (emb327.py, ×5.657), then run the real-queue KL.
- **Setting:** the same 8 unseen texts as r4284, at 8K and cap 0.50. Every arm uses the same schedule, KV cuts, state bytes and codec (fold once in 9, 8 FP8 slots).
- **Arms:** SP, G2 (GGA's head cost), J (the old price), and a measured-price arm M*. M* is the ideal version (owed 28/29): single-cut KL measured per freed byte, at 2 and 4 bit only, so it stays under 3 GPU-h.
- **Before it:** check that every price pass on Falcon-H1 now goes through input_ids or carries the embedding multiplier (5.657). The given-plan KL measured from token ids (hy322n) stands.

How to read it:
- **Kill:** if the upper end of SP/G2 is ≥ 0.90, the head score holds on 2 of 4 hybrids and is not a general method. Then contribution (1) rests on the state/KV split through one queue, not on head order. Write it so, and give no answer runs to head order.
- **If SP/G2 ≤ 0.90 and M*/SP ≥ 0.95:** the head price is at its ceiling. It carries to 3 of 4 hybrids. The open question is then where answers can show it: one answer run on H1R puzzles with arms uncompressed, SP, G2 and PM-KVQ on a 4-bit GGA+PW state, all at equal reach. Room is computed first: content loss of G2 × (G2/SP − 1) must be ≥ 1.5.
- **If M*/SP < 0.90:** the price still leaves room. Find which heads, on the 0–4 layers of H1R, before any answers.

This is a test of whether the score generalises, not of a gain. Its M is 0.90 (the bar used on Nemotron). U from file is 0.76–0.90 on Qwen and Nemotron.

4. **What not to do now**

- **Don't run W against G on the Qwen counters now** (second half of owed 31). By the arithmetic above, its reason is gone.
- **Don't run answers on H1R before its KL holds.** The 07:13 decision that sent H1R answers on plans from the faulty pass was the wrong one. Its outputs (r4317–r4322) are rightly unread.
- **Don't credit SP as ours yet.** Owed 22 comes first. The QBitDelta preprint already propagates each width's reconstruction error to later queries for each GatedDeltaNet head, at a fixed allocation. Our difference has to be shown: our price replays the codec's own recursion, and we run one dynamic queue with KV.
- **Not before this test:**
  - owed 12/13: physical slot reuse and measured peak;
  - owed 1/8: rivals under the fill write rule.

  Each is still needed before any equal-memory or answer claim.
- **Owed 25:** taken over by M*.

5. **What is asked in particular**

Re-take the H1R prices and read the queues, but keep answers on H1R behind the room computation. Drop the Qwen counters test.

A sharper question would be: where can a choice at equal bytes move answers at all? On file the answer is "within about 2 points". So contributions (1) and (2) gain most from moving the wall itself, which nothing here proposes beyond what the records list. At 2 bit, 2,112 of a head's 7,488 B are write queue and scales.

Nearest published work:
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1): static, GatedDeltaNet only, no KV; measured in KL plus RACE accuracy.
- The strongest method on file for the goal, PM-KVQ on a GGA+PW state, is in our comparison.
- No FisherQuant (2612.33476) could be found on the web; only its one-shot form, tested here, is on record.

One question for the user: since answers are limited mainly by reach, may the next method work act on the bytes of the lowest setting (queue and scale overhead), rather than on the order of cuts?

Requirements:
- 2026-12-31 02:27 "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해…" — the test decides whether the head score generalises, on a fourth family.
- 2026-12-30 20:29 "1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법…" — the score is tested against its measured ideal (M*).
- 2026-12-28 15:50 "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" — the lead over rivals is not credited; only SP against G2 at equal bytes.
- 2026-12-18 20:5x "정답률 자체를 쓰면 벤치마크에 너무 종속적" — prices come from KL only; answers are the verdict.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐" — no forced endings; arms have equal reach.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고…" — no length- or ending-based axis.
- 2026-12-26 20:31 "기존의 방법을 받아들일거면… 다른부분에서 우리의 기여점을 확실하게" — QBitDelta is read before SP is claimed.
- 2026-12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만" — W against G is dropped because it cannot decide anything.

Sources:
- [QBitDelta (Research Square)](https://www.researchsquare.com/article/rs-12098009/v1)
- [2610.39931 GGA+PW](https://arxiv.org/pdf/2610.39931)
- [2609.30950](https://arxiv.org/pdf/2609.30950)
