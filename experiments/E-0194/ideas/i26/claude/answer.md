# E-0194: what comes next for the 8-bit state store and the cuts

## 1. What the user wants, and what the results show

**What the user wants.** At one fixed memory cap, KV and recurrent state are lowered step by step as the text grows. The user names three contributions:
- a score and search of our own;
- a state quantizer that works while widths fall;
- other points that set this work apart.

The method must hold on hybrids in general. The rules: an 8-bit state with PW is the ceiling; KV starts at 4 bit; units are single heads; no token positions, no hand heuristics, no forced endings, no allocation swaps without a causal reason. The user's latest word (12-31 17:2x) asks for the root cause of K mean subtraction and its fix.

**What the results establish.**
- **The cut prices are at their ceiling.** A queue ordered by measured KL is level with ours (.980, .999; r4386), and the KV prices are right (r4383). Head choice moves no Qwen answers (W−G +0.41; r4334).
- **On Falcon-H1R-7B the matrix code is the part that matters.** The starting codes carry .708 of the queue's KL (r4398), the 8-bit state alone carries .948 of that (r4419), and the matrix code carries .994 of it (r4440).
- **On Qwen the loss splits in two.** The starting codes cost 1.69 [0.18, 3.12] lines of 100 and the cuts cost 1.72 [0.93, 2.49] (r4432).

**What the facts leave out.** "The error hardly shrinks with bits" was read from the cuts, but the queue only cuts cheap heads, so bit width and which heads are cut are confounded. Whole-state runs on file do show the error shrinking with bits, just more slowly than rounding noise would:
- Nemotron, 8/6/4 bit, fold once in 9 writes: .0032 / .0176 / .101 (results.jsonl:526).
- Tiny-R: .0006 / .0027 / .0117 (results.jsonl:529).
- H1R, 4→3 bit: ×2.2 per bit (r4316).

That is a factor of about 4.5–5.7 per 2 bits, where rounding noise would give 16. So KL grows roughly like Δ^1.2 (Δ = the rounding step), not Δ². At 8 bit the store has about 8–13× more KL than Δ² scaling from 4 bit would predict. Folding once in 9 writes helps about as much as independent noise would at 8 bit (.142 ≈ 1/9), but much less at low bits (.58–.86; results.jsonl:543).

## 2. Cause: three explanations compete

- **(N) Independent re-rounding noise**, piling up in heads whose memory decays slowly. Predicts KL ∝ Δ² × the number of re-roundings.
- **(C) Coherent bias of nearest rounding.** Writes smaller than half a step are lost, the same sign keeps returning, and slow heads keep it. Predicts KL roughly ∝ Δ, and that zero-mean noise of the same size does far less harm.
- **(S) Not the codec at all:** either a harness fault (as with the embedding multiplier) or the model reacting nonlinearly to any error of that size. Predicts that adding bits barely helps.

I hold **(C)** most likely. It is the only one that fits the Δ^1.2 slope on three Mamba-2 hybrids, the error growing along the text (×27.5 from the first to the last 1,000 tokens), and fold periods that stop helping at low bits. Two further points support it:
- Qwen's delta rule recomputes its erase from the stored state. That partly re-asks what was lost, which fits stochastic rounding hurting there (.32 against .076 at 3 bit).
- Nemotron 3 Super's report says nearest-rounding bias "accumulates coherently" in the Mamba cache, and ships FP16 with stochastic rounding for it.

## 3. The one test

**Setup.** Falcon-H1R-7B and Nemotron-3-Nano-4B, on the 8 given texts of steps 341/345, with the whole state held at one width and never cut. Writes are exact, KV is exact, and the fold is once in 9 writes. The codec is hyb322c `codec()` unchanged: row scale √mean|x|, column amax, one least-squares refit.

**Arms:**
- **A:** 8 bit, nearest rounding (the reference).
- **B:** 10 bit (qm = 511), nothing else changed.
- **C:** a Gaussian twin. At each fold, the codec's error is replaced by an independent draw with the same per-head variance.
- **D:** stochastic rounding at 8 bit, `floor(y+U)`, same scales.

Qwen3.5-4B runs arms A, C and D only after the state half of the step-355 gate passes. Cost is about 6 GPU-h.

**What each outcome means:**

| Account | B/A | C/A | D/A |
|---|---|---|---|
| (N) noise | [1/32, 1/8] | [.5, 2] | ≥ 1 |
| (C) coherent bias | ≥ .15 | ≤ .3 | ≤ .5 |
| (S) not the codec | ≥ .5 | — | — |

**After each outcome:**
- **(C) holds.** Stochastic rounding at the fold becomes the baseline codec in every arm, rivals included. It is published, so it is not claimed as ours. What would be ours is a rule derived from the recurrence: unbiased folds where the transition does not read the stored state (Mamba-2), nearest rounding where the delta rule re-requests what was lost. Qwen D/A ≥ 1 is the test of that rule. Then re-take the stored-path price under that codec, and check whether Qwen's 1.72-line cut cost shrinks.
- **(N) holds.** Within the 8-bit ceiling, the only same-byte lever is fewer re-roundings on the heads that hold the KL: a fold period per head, priced in the one queue. PACE uses one period for all heads. A 10-bit start for a few heads is the user's call.
- **(S) holds.** First check that the identity codec through the ring reproduces .034, then measure the model's response at that error size. No quantizer work until then.

**M and U** (M = the smallest gain that would change a choice; U = the most a fix could return, from results on file):
- M = 1.5 lines on Qwen, and KL ≤ .70 on the hybrids.
- U on Qwen = 1.69 (r4432), but its lower end is .18, so it is not resolved.
- U on Falcon ≈ .708 × .948 ≈ .67 of the queue's KL; in answers it is unknown. For an unknown U, `gap.md` asks for this smallest deciding test before any method is built.

## 4. What not to do now

- **More head-order, price or whole-plan predictor work.** It is at its ceiling.
- **Falcon answer runs.** A 3-point difference needs about 22 seeds per arm (r4377).
- **More work on the format of the waiting writes.** Step 345 closed it.
- **Owed 25 (marginal cuts measured from the already lowered store)** comes second, and only on Qwen.

**Owed items:**
- **Must come before any common-cause claim:** owed 34 (same reference on both models), which this design meets by keeping KV exact.
- **Run beside it, not before:** owed 39 (the user ordered it) and owed 41.
- **Not needed for the cause:** owed 36's nx/rs arms.

**Which earlier readings were wrong:**
- Reading "does not shrink with bits" from the cuts.
- Carrying "stochastic rounding and dither failed" from Qwen's 3-bit GDN result over to Mamba-2. It was never tested there, and stochastic rounding is the strongest deployed practice, yet it is missing from our comparison.

## 5. Against published work, and the user's latest question

**Published work.** 2612.29580 and 2611.12127 show the stall only at 16 bit. 2611.01864 shows the coherent reinforcement of nearest-rounding errors under teacher forcing. 2610.15709 (BDR) repairs lost writes. None measures how the error of a low-bit, periodically folded store scales with bits, or contrasts the delta rule with pure decay. That contrast is our open part.

**K mean subtraction.** Here is my reading of r4451. The K channel means push q·K scores up to about 1.2×10⁵, where BF16 numbers are 512 apart. Subtracting the mean shifts every score of a query by the same constant, so softmax is exactly unchanged and only the size of the numbers shrinks. FP32 scores fix the cause itself. Owed 41 confirms this on Qwen2.5.

Requirements:
- 2026-12-31 17:2x "그니까 왜 K 평균 빼기를 해야하는 근본적인 원인과 그에 대한 해결책을 제안해야지": cause and fix stated above; owed 41 runs beside the test.
- 2026-12-31 02:27 "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해…": two Mamba-2 hybrids plus Qwen GDN, with a prediction for each family.
- 2026-12-30 20:29 "…2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법…": each outcome leads to a state quantizer, or ends that line.
- 2026-12-27 02:4x "8비트 pw를 상한으로 두고 하라 했잖아": the 10-bit arm is diagnostic only; going above 8 bit is left to the user.
- 2026-12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만하고…근본적인 원인을 파악해": the test runs at a fixed plan, and only the codec varies.
- 2026-12-26 02:44 "어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함": each account predicts different numbers.
- 2026-12-26 20:31 "어떤 기존의 방법을 받아들일거면 단순히 받아들이는게 아니라…": stochastic rounding is a baseline; the claim is the rule derived from the recurrence.
- 2026-12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표": every branch ends in a tested change.
- 2026-12-31 16:23 "왜 계속 원본이랑 다르게 구현된게 많지?…": Qwen arms wait for the step-355 state gate; the identity-ring control comes first under (S).

Sources:
- [Nemotron 3 Super (arXiv:2604.12374)](https://arxiv.org/pdf/2604.12374)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv:2611.01864)](https://arxiv.org/pdf/2611.01864)
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/pdf/2611.12127)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/pdf/2609.38169)
- [ReplaySSM (arXiv:2610.13778)](https://arxiv.org/pdf/2610.13778)
