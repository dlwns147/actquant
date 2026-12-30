## Recommendation: replace the error term in the head price, then test it against a measured-damage ceiling

### 1. What the user wants, and what the results leave open

The user wants a score and a search for lowering the state and the KV cache together, head by head, as the output grows under a fixed memory. It must come from a mathematical model of the error. It must not come from "the text does not end", from right/wrong labels, from token positions or from groups (12-26, 12-28, 12-29, 12-27). It must hold across hybrid families (12-31 02:27). Beating the gradient is not itself the goal (12-26 03:20). Still, the gradient has to be shown failing, and the new score has to repair exactly that failure (12-26 02:41).

What the results establish:
- The queue is what matters: shuffled heads are 42 to 332 times worse.
- State and KV damage add (interaction within 3 %, r4095).
- Our head score is equal to GGA's (G2/J 0.99 to 1.05). Its rank against measured single cuts is 0.73 (GGA 0.70), against a ceiling of 0.98.
- On both Mamba-2 hybrids the price is 5 to 14 times too high at 3 and 4 bit (r4127, r4131).

Left out of the facts sheet:
- On Qwen, under fold, the same price came within 0.90 to 0.97 of measured whole-state KL at 6/4/3 bit. With rounding at every write it was 5 times off (r3877).
- About 80 other queue orders on Qwen gained at most 1 %.
- The room in answers within the wall is 0 to 2 points.

So it is still unknown whether a better head score can move answers at all.

### 2. The cause

There are four competing explanations:
- **(a) Wrong error object.** Both GGA's cost and ours price the codec error of exact-state snapshots (open loop). The deployed state is re-rounded from a state already near the grid, so old error is mostly not made again. *Predicts:* pricing the actual stored error trajectory reorders heads and fixes the level.
- **(b) Independence.** We sum the squares of each fold's effect instead of squaring their sum. *Predicts:* fixing this corrects the open-loop level (6 of 8 heads within a factor of 1.6). But it moves the level *up*, while the deployed loss is *below* the open loop.
- **(c) Saturation.** First order fails for large errors. *Predicts:* the error grows only with error size. It explains two of the eight heads, not the cheap ones.
- **(d) BF16 floor.** A measurement artifact for cheap heads. *Predicts:* it vanishes in FP32 (that repeat is running).

The best supported is (a). The closed-loop/open-loop ratio spans about 0.0003 to 0.75 across the eight heads (fact 4b). This head-specific factor is absent from both scores, so they agree with each other and both miss it. It also explains why the price fit on Qwen under fold (fewer re-roundings) and failed under every-write rounding. One limit: the closed loop is measured on one FP32 text so far.

### 3. What follows from it

**Closed-loop coherent price (CL), per head h, width w and basis b:**
1. Capture once, from the exact model on calibration text, each recurrent layer's per-token inputs (gates, k, v, q).
2. For a single cut, these inputs are unaffected, because they come from earlier layers. Replay head h alone with the deployed codec (fold, 8 FP8 writes + one matrix rounding in 9). Record e_t = S_t(stored) − S_t(exact), and the readout error r_t = e_t q_t. This replay is exact, not an approximation. It is cheap: 128×128 per step, no model forward.
3. Reuse J's backward draws (labels drawn from the model) to get g_t = ∂(Σ_τ log p(y_τ))/∂o_{h,t}. Then CL = ½ E_y[(Σ_t ⟨g_t, r_t⟩)²], with the sum taken *before* squaring.
4. Divide by freed bytes and feed the same greedy queue. KV pricing is unchanged (an entry is rounded once, so squares and sums agree).

The gradient is the published base. Our part is that the error is the measured stored-state trajectory, summed coherently. No constant is fitted.

**The one test (Nemotron-3-Nano-4B and Falcon-H1-Tiny-R-0.6B, then Qwen3.5-4B):**

Stage 1 (offline, from existing single 2-bit cuts):
- Spearman rank of CL, J and G2 against measured KL on held-out text halves.
- *Kill:* CL ≤ 0.80 on both Mamba-2 models (a bar set before output: a quarter of the 0.25 gap to the 0.98 ceiling), or the median |log(measured/forecast)| outside a factor of 2 (decided 02:40).
- *Free basis check:* CL must predict the sign of the rotated/plain ratio on whole states: above 1 on Qwen at 4 and 3 bit, below 1 on Nemotron.

Stage 2, ceiling first:
- Real gradual queues at 0.50 and 0.60, 8 unseen texts, with prices J, G2, CL and *measured* single-cut KL (the ceiling).
- Time one single-cut forward first. If the full measured table exceeds 3 GPU-h, do Tiny-R alone.
- *Kill for the whole head-score line:* ceiling/J ≥ 0.95 at both caps, which is within a text's repeat noise of 5 to 7 %.

Forecast: CL's rank rises (direction from fact 4b); the size is unknown. Whether there is room is unknown: measure the ceiling first.

After each outcome:
- Stage 1 passes and the ceiling shows room → CL in the queue, then answers on Nemotron ZebraLogic.
- Ceiling shows no room → the answer to the user is that the order of cuts has no room. Score work moves to the action set (kept key rows already passed 0.87 at N4 0.50, r3741).
- CL fails while (d) or (c) holds → second-order term on the dear heads only.

### 4. What not to do now

- No more queue orders, learned predictors, KV-price rescalings (flat over a factor of 16), period laws, dither or write-correction variants.
- No rotation as one global setting: its sign is opposite on Qwen and Nemotron.

Decisions that were wrong or have lost their reason:
- Taking GGA's open-loop, fold-independent error into J.
- Reading r3877's 0.90 to 0.97 as "price validated". It held only because fold removes most of the re-rounding.

The owed items:
- Owed 20/21 (the rs322 rank, the FP32 floor) come *before* stage 1.
- Owed 1, 2, 5, 8, 12, 13 and 19 have lost their reason: slots were retired for content (r4072), and the KV price is flat.

### 5. The particular question

**Why is our head score no better than GGA's?** They price the same wrong error, and differ only in weights.

**Should the price choose the basis per head?** Yes, once CL passes. CL replays the codec in each basis, so (head, width, basis) becomes one more menu entry. Rotation is published (LinQuant, LoReS). Any rotated arm reports its added Hadamard operations and measured tok/s.

**Nemotron answers now:** run J, PM-KVQ on GGA+PW and the static split now on Slurm (about 0.9 GPU-h an arm). They will not change, and the user asked for baselines to be done at once.

**Nearest published work:**
- [STEPQuant](https://arxiv.org/pdf/2609.38169) allocates by error size × lifetime. From its abstract, the lifetime comes from the recurrence and the state distribution; I could not read the PDF, so whether it uses the stored state is not checked.
- [2611.01864](https://arxiv.org/pdf/2611.01864) shows positive cross terms between steps, but as analysis, not as a price.
- [2611.38968](https://arxiv.org/pdf/2611.38968) adds an error-feedback buffer.
- None of the three prices the measured stored-error trajectory per head.

Other sources found: [2610.15139](https://arxiv.org/pdf/2610.15139), [2608.27513](https://arxiv.org/pdf/2608.27513), [2609.39185](https://arxiv.org/pdf/2609.39185), [2609.30950](https://arxiv.org/pdf/2609.30950), [2610.39418](https://arxiv.org/pdf/2610.39418), [2609.38166](https://arxiv.org/pdf/2609.38166).

**Question for the user:** if the measured-damage ceiling shows that the order of cuts cannot gain, may the score's contribution be judged in KL on given text, with answers only for the action set?

Requirements:
- 2026-12-26 02:44 "어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함": met by CL, derived from the stored-error recurrence, with no symptom score.
- 2026-12-26 02:41 "gradient 를 쓰지 않는다면 어떤 게 문제라서…": met; the gradient stays, its error term fails (open loop, independent folds), and CL repairs exactly that.
- 2026-12-26 03:20 "기울기 점수 자체를 이긴다가 목표가 아니라…": met; the ceiling decides whether any score matters.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아": met; labels are drawn from the model, never right/wrong.
- 2026-12-29 23:41 / 2026-12-27 19:33 (no token positions / no grouping): met; one head, one KV head's K or V.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": met; Mamba-2 first, then GatedDeltaNet, and the basis check spans both.
- 2026-12-31 05:06 "왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?": answered in section 2.
- 2026-12-26 20:31 (a published base needs our own extension): met; the gradient is theirs, the closed-loop coherent error is ours.
- 2026-12-28 06:10 / 2026-12-31 05:05 (baselines now; Slurm to the full): met by section 5 (Nemotron baseline arms now on Slurm).
