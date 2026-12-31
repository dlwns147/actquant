**Recommendation: the head order and the price are no longer where answers can be won. Next, run one cheap control in our own engine that splits the +2.74 "starting codes" loss and measures the cut prize at cap .70.**

**1. What the user wants, and what the results leave open**

- **What they want.** A better score and search, and a state quantizer for widths that fall during generation, under one memory cap. The method should hold across hybrid models.
- **What they ruled out.** Leads that come only from rivals using memory badly (12-28 15:50). Heuristics, forced endings, token positions, and starting above 8-bit state or 4-bit KV.
- **What the results establish.** Our single-cut prices match measured damage: state rank .996, KV rank .997 (r4356, r4383). Head choice gave no answer gain on Qwen counters (r4334: +0.41 [-0.50, 1.32]). In r4392, all of our queue's cuts together cost +0.48 [-0.74, 1.66] lines, under the frozen 1.9 bar.
- **What they leave unexplained.**
  - The +2.74 [0.10, 5.53] "starting codes" figure compares a vLLM row (BF16 state, one sample) with our engine. On 100 other texts the same difference was +1.0.
  - The KL split on Qwen at 8K blames the cuts (.76 of the KL) and the starting codes only .26. The answers say the reverse. Either KL misweights the cuts, or the 2.74 is not codec loss.

**2. The cause, and the explanations that compete**

There is a structural reason the cut prize is small at .50. The all-2-bit floor is .535 of full memory, so at .50 every queue ends in the same configuration: everything at its lowest width. The score only decides the order of cuts between the first cut (about 1,700 new tokens) and the wall. That is why every head-score test at .50 has tied in answers.

Three explanations compete for the starting gap:

- **(a) Engine and sampling, not the codes.** Predicts that an uncut row in our own engine with FP32 state lands near 59.0.
- **(b) The 4-bit KV codec.** Predicts the loss appears with KV at 4 bit and an exact state.
- **(c) The 8-bit state codec under fill.** Predicts the loss appears with the state at 8 bit and exact KV.

(a) is the best supported: the lower end of the interval is 0.10, and the other text set gave only +1.0. Note also that the vLLM "uncompressed" row stores the state in BF16, which 2611.12127 and 2612.29580 show is lossy in its own right.

**3. The one test**

Use the same 100 Qwen3.5-4B counter texts, seeds and common-window rule as r4392, with no cap on the arms that have no cuts. New arms:

| Arm | KV | State | Cap |
|---|---|---|---|
| E | exact BF16 | FP32 | none |
| B | 4 bit (KIVI g128, random signs × Hadamard, newest 128 exact) | FP32 | none |
| C | exact BF16 | 8 bit + 8-write FP8 queue under fill | none |
| U2 | a second vLLM uncompressed sample (this measures the sampling floor) | | |
| G70 | our queue as it stands | | .70 |

- **Reused from file:** D (nothing cut, 59.0), G at .50 (58.6), U1 (vLLM, 61.8).
- **Cost:** about 0.35 GPU-h per arm, so 1.75 GPU-h in total.
- **What to report:** right lines and fresh errors per line, plus tokens, log-probs and entropy.

**M and U:**
- M = 1.9 lines, the frozen bar of r4392.
- U for the score and search at .50 = 1.66, the upper end of the all-cuts cost in r4392. Since 1.66 < 1.9, that lever is closed on this setting; the problem is not.
- U for the starting codes: unknown. Arm E measures it.
- U for reach: about 2 lines (r4392: the 5.90 total over all 720 lines, of which about 2 is reach).

**What each outcome leads to:**

1. **E − D < 1.0, upper end < 1.9** (and U1 − U2 just as wide). The starting codes are not a lever. What is left is reach, which depends only on the bytes of the lowest setting. Next: measure the true peak, with freed queue slots physically reused (owed 2, 12, 13). Then a state quantizer with fewer bytes at the floor: today the 2,112 B queue is 28 % of a 2-bit head.
2. **E − D ≥ 1.9, lower end > 0.** B and C decide which codec carries it.
   - If C: the gap is a state quantizer at the top width, which is contribution 2.
   - If B: the gap is the 4-bit KV codec, and the menu forbids starting higher.
3. **G70 against D.**
   - Cost ≥ 1.9 with lower end > 0: the score lever is open at .70, where the end plan is a real choice. Score tests move there, forked from one shared text (owed 33).
   - Upper end < 1.9: the score is closed on counters at the settled caps. That goes to the user.

**4. What not to do now, and what was wrong before**

- **Not now:**
  - More answer runs comparing our price (SP) against GGA's cost in the same queue (G2) at .50 (owed 25, 30, and 33 at .50).
  - The 22 seeds a side that H1R puzzles would need.
  - A per-head rotation basis.
  - Path-integrated prices (the line has ended).
- **Owed items that have lost their reason:** 5, 8 and 19.
- **Owed items that keep their reason but do not come before this test:**
  - 22 (QBitDelta, FisherQuant) comes before calling the price ours.
  - 1 (rivals under fill) comes before claiming any lead over them.
  - 2, 12 and 13 come before any gain from reach.
- **Wrong:**
  - The 13:18 branch "neither → lower the floor bytes" skipped over a starting gap that rests on a row from another engine.
  - Testing our own score only at .50, where every queue ends in the same place. That cap suits contests against rivals, not tests of our score.

**5. What was asked: where a better method can still win**

- **Score and search:** not at .50. Possibly at .70, which this test decides.
- **State quantizer:** in two places only. Its top-width fidelity (arm C) and its floor bytes (reach).

The nearest published work is 2612.07603 ("Run Exact, Rest Compressed"). It measures resting-state loss at INT8 (−0.6 points), not at a falling width under a cap. The strongest method on file, PM-KVQ on a GGA+PW state, is already in our comparison. The joint uniform grid of 2611.38968 is also in it. A live search found nothing nearer.

If B carries the loss, one question goes to the user: "May the KV start above 4 bit while the memory is not yet full?"

**Requirements:**
- 2026-12-30 20:29 "1. kv, state … score 및 탐색 방법 2. … 양자화 방법": G70 tests the score lever; C and the floor bytes test the quantizer.
- 2026-12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": every outcome names the method change it leads to.
- 2026-12-28 15:50 "기존 방법들이 utilization 을 잘못하는 거임": no lead over rivals is counted.
- 2026-12-27 03:23 "4에서 하면 되지 않나" / 12-27 02:4x "8비트 pw를 상한으로": the arms stay within these; starting higher is only a question to the user.
- 2026-12-28 06:2x / 12-29 17:0x (settled caps .50 to .80): .70 is used, no new ratio.
- 2026-12-23 "generated tokens, logits 등 … 참고": tokens, log-probs and entropy are reported.
- 2026-12-26 22:3x (no forced endings): only the natural common window is scored.
- 2026-12-28 07:49 "더 낮출수 없으면 끝내야": kept in G70.
- 2026-12-29 23:41 (no token positions): none are used.
- 2026-12-31 02:27 (other hybrids): this is a Qwen result; it carries to H1R only after it passes.

Sources: [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968); [SGLang hybrid models](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)
