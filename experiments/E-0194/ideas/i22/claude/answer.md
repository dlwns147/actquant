## E-0194, round i22: what to do next

**1. What the user wants, and what the results show**

- **What they want:** at a fixed memory, KV and state are lowered step by step as the output grows, chosen by one label-free score and one search (12-27 17:48; 12-30 20:29). It must hold for hybrid models in general (12-31 02:27).
- **What they ruled out:**
  - Heuristics, including scores built on "the text does not end" (12-26, 12-28).
  - Token positions and head groups (12-27, 12-29).
  - Forced endings (12-26 22:3x).
  - Credit for a lead that only comes from rivals using memory badly (12-28 15:50).
- **What the results establish:**
  - Pricing the error the store really holds (SP) fixes the price's level on Nemotron (95 % of heads within a factor of 2) and on Tiny-R (.72–1.57 at 6–3 bit).
  - Choosing heads by SP beats GGA's cost on KL: Qwen 4K 1.32, 8K 1.11; Nemotron .78–.89.
  - State and KV damage add within 3 %, and the common exchange rate is the best of ×4, ×1/4 and ×1.
- **What they do not establish:**
  - Any answer gain from the score. On Nemotron the uncompressed model leaves no room: 39.2 against 37.3 on ordinary puzzles, 3.9 % right on large ones.
  - On Qwen at .50, a better choice of cuts can win only 0–2 points (facts, ROOM).
- **What the facts leave out:**
  - On H1R, SP overshoots even at 8 bit: measured / forecast .10–.83, where errors are tiny (.001–.011 nats a token, `diag323_h1r7.txt`).
  - At 2 bit SP forecasts 38–65 nats a token against .25–.58 measured.
  - The overshoot is not confined to large errors.

**2. Why the state price is too high on Falcon-H1R-7B**

On file the reading is "real errors are past the quadratic range". That reading predicts KL / al² levels off at the forecast as al shrinks. It does not: KL / al² is 118 → 1,010 → 4,510 → 14,800 at al = 1 → .03. At al = .03 measured KL is 19× above SP's forecast and 5× above the one-shot forecast, and it still grows about in step with al. There is no quadratic range anywhere in the measured span, so plain saturation is refuted by its own test.

Three explanations compete:
- **(A) The softmax saturates at a few positions where the logit shift is huge.** Per token, the shift Δz_t is large where the gradient spikes: 3 folds hold .82–.90 of the forecast on counters, and layers 0–4 hold 65–98 %. Where al·|Δz_t| ≫ 1, a token's KL grows about linearly with al, not with al². The sum is then linear in al, and a quadratic fitted near zero overshoots at al = 1.
  - Predicts: exact softmax KL on the linearized logit shift matches the measured level and the al-curve.
  - Fits that Tiny-R, with smaller shifts, has no gap, and that counters are worst (1e-5).
- **(B) The network itself is nonlinear between layers 0–4 and the logits.** The logit shift is not linear in the error, so (A)'s forecast also fails, and a gradient retaken at the lowered state would match.
- **(C) The al run does not test the stored path.** Rescaled states leave their grid, so the real error does not scale with al.
  - Predicts: KL is quadratic in the logged ‖d‖, not in al.

(A) is best supported: it alone explains the linear al-curve, the counter extremes and the Tiny-R contrast at once.

**3. The one change of the score, and the first test**

**The change (SPs):** keep SP's stored-path replay exactly as it is. Stop squaring the log-prob gradient. Instead:
- Push the stored-path error d_t to the logits by one forward-mode JVP (torch.func.jvp, FP32), which gives Δz_t.
- Price the head as D = Σ_t KL(softmax(z_t) ‖ softmax(z_t + Δz_t)), summed over tokens.

Properties:
- It has no new constant.
- On small errors it equals SP: the second-order term of the KL is the same Fisher that SP estimates with 8 draws. So Nemotron, Tiny-R and Qwen should not move. If they do, that kills SPs too.
- KV units are priced the same way.

**The first test (CPU-light, about 2 GPU-h on 48 GB cards):**
- **Data:** the 8 H1R texts with measured whole-state KL, plus kor|96 for the al-scan. Log ‖d‖ in the al runs as well, to settle (C).
- **Arms:** SP, SPs, measured. Same files on Tiny-R and on 4 Nemotron texts.
- **What kills it (any one):**
  - H1R measured / SPs outside [.5, 2] on 4 or more of 8 texts at 4 bit.
  - SPs's al-curve ratio KL(.03) / KL(1) not within a factor of 2 of the measured .114.
  - SPs / SP outside [.8, 1.25] on Tiny-R or Nemotron.

**What follows each outcome:**
- **SPs passes:** rerun the H1R real queue (owed item 8) with SPs. M = queue KL ≤ .90 of SP's, the bar used before. U is unknown, and the queue is what measures it. Today the state is priced at 7.5 nats a token against KV at .0001–.0034, so the queue barely lowers the state on H1R (nearly every unit ends at its lowest width only because memory is full), and the split there is likely far off.
- **SPs fails with the network nonlinear (B):** the next change is a secant price, one forward pass with the cut applied. It costs more, so measure that cost first.
- **(C) holds:** the al reading is void. Re-test the price against measured single cuts on H1R.

**Where to judge answers next:** Falcon-H1R-7B on ZebraLogic, cap 16,384, .50. The uncompressed model gets 70.6 % right, 90.6 % among the texts it ends, with a median of 9,823 tokens.
- Room is likely there, but not shown: run uncompressed against P4 on 100 puzzles first, and continue only if the gap is ≥ 3 points.
- Report items in classes by the original model's own length.
- Do this only after SPs passes; answers judged on a queue with a broken level test nothing.
- The packed engine has to be ported to Falcon-H1's Mamba-plus-attention-in-every-layer design. That cost is not yet known; measure it before committing.
- Qwen at .50 is not the place: U ≈ 2 < M = 3 ends the head-order lever there.

**4. What not to do now**

- More answer runs on Nemotron (closed).
- The rotated basis as a general part: Qwen 2.2× worse, Tiny-R 10–25× worse.
- Clipping the price per position by hand: a hand rule.
- Folds squared apart (owed 27): that addresses summing, not level, and on Nemotron single cuts it ties SP.
- More hybrids: granite and Falcon-H1-3B failed the gate.

Earlier decisions that were wrong or have lost their reason:
- The r4275 "saturation" reading should be withdrawn as a cause.
- Owed items 5, 8 and 19 lost their reason when the format was retired for content (step 318).
- Owed item 26 lost its reason when the Nemotron setting was closed.
- Owed items 1, 2, 12 and 13 (measured peak) come before any equal-memory claim, not before this KL test.
- Owed item 22 (read FisherQuant and QBitDelta whole) comes before SPs is called ours.

**5. Published work**

- The nearest is [KL Lens (2604.13440)](https://arxiv.org/pdf/2604.13440). It measures forward-only KL one layer at a time on SSM-Transformer hybrids, but for weights. It has no recurrent-state error over time and no byte queue.
- [FIT](https://arxiv.org/pdf/2210.08502), [MGVQ](https://arxiv.org/pdf/2605.24019) and [NVIDIA AutoQuantize](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-1979/announcements/autoquantize.html) all assume the quadratic Fisher. AutoQuantize's KL option is about 50× slower (14 h against 16 min), which is the cost SPs avoids by linearizing only up to the logits.
- The strongest rival on file, PM-KVQ on GGA+PW, is in the comparison.

**A question only the user can answer:** may answers be judged on Falcon-H1R-7B even though it narrowly failed the frozen gate (78 % end, against 85 % required)?

Requirements:
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": SPs equals SP where SP already works and is tested on three families.
- 2026-12-26 02:44 "근본적이고 수학적인 모델링": the change comes from the softmax's exact KL, with no new constant.
- 2026-12-28 05:15 / 12-26 "출력을 끝내지 못한다 자체로 … 휴리스틱": the score uses no ending signal.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법잖아": the price has no labels; answers are the verdict only.
- 2026-12-29 23:41 "토큰 단위는 지금 고려할게 아니라니까": the units stay single heads; tokens are only summed over.
- 2026-12-25 12:58 and 2026-12-26 18:33 (split by the original model's length): the answer classes are set by the uncompressed model's own length.
- 2026-12-26 22:3x "강제로 끊는게 의미가 있냐": no forced endings.
- 2026-12-28 15:50 "기존 방법들이 utilization 을 잘못하는 거임": the bars are against SP and GGA's cost, not only the weak rivals.
- 2026-12-31 05:06 "왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지": answered by naming the cause and the one change.
