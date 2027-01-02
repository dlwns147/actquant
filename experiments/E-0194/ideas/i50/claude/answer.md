**1. What the user wants.** The method is a principled score and search that decide which state head or KV head (K or V) is lowered next, and to how many bits, as the output grows under a fixed memory (12-27 17:48, 12-28 06:13). It also needs a state quantizer built for widths that fall during generation (12-30). It must hold for hybrid models in general (12-31). Their latest words ask for a score outside the KL / JSD / gradient family, decided together with the other models (01-02 04:0x, 04:24). The user has ruled out:
- scores built on whether the text ends, or on accuracy (12-26, 12-28 21:44, 12-29);
- widening the setting: V at 1 bit, token positions, memory shared across texts (12-28 10:46, 12-29 23:41, 01-02 02:10);
- heuristics and groupings (12-27 19:33);
- reporting baseline rows or memory-peak rows as progress (01-02 02:12).

**2. Approaches and what their scope can say.**
- **Closeness scores** (KL, JSD, gradient, read error; their own family). Run many times. They repeatedly put state codecs in the wrong order against answers:
  - coding the state once in 9 writes instead of every write: KL 0.38–0.42 of every-write, yet answers −4.5 [−8.8, −0.4] (r5422) and −6.75 [−12.0, −1.5] (r5424);
  - quad rounding against nearest rounding at 2 bit (E-0190 r6);
  - the W5S plan had the lowest KL and still lost (E-0190 r50);
  - on own text (D, step 423), the score fails exactly where KL fails;
  - on Falcon, our head order beat GGA's on KL but lost on answers, −0.92 (r5197).
- **Order and search within the current menu.** This is nearly closed by its ceilings:
  - a perfect item-by-item choice among four orders gains +0.75 [0.12, 1.50] (r5166);
  - at the .60 cap, nothing lowered minus the method is −1.17, upper end 1.75 (r5268);
  - at .50, W4 alone minus the method inside the method's own wall is +1.78 [−1.17, 4.72] (step 422).
- **Learned predictor** (the user's 12-30 idea). Run only with KL as its target (step 294). An answer-target predictor is set aside because accuracy must not define the cost (12-28 21:44).
- **Agreement between two draws, no labels** (steps 425/426). The bar was met, but almost all of the signal is whether the texts end. Parked.
- **Never run: a signed-drift (first-moment) score.** It asks whether the codec shrinks or grows each head's state and writes along themselves, rather than how large the error is. The records point at it:
  - exact state plus HX1017's per-head write gain reproduces +12.75 of the 13.5-point plan gap (E-0191 r48);
  - accumulated state shrinks 2.1 points more under BDR, and BDR texts run much longer (E-0190 r20);
  - stochastic rounding, which is unbiased, beats nearest rounding by +1.60 [0.18, 2.93] on Falcon (r5240);
  - numerical analysis makes the same point: same-sign rounding errors build up and stall a recurrence, zero-mean ones do not ([2207.03837](https://arxiv.org/pdf/2207.03837), [2408.03069](https://arxiv.org/pdf/2408.03069)).

**3. The problem most worth solving.** Today's yardstick for the state codec is a closeness score, and it picks the wrong codec on decisions worth 3–7 points. The score's real leverage is the choice of codec and width, not the order of cuts, where the ceiling above leaves under the 3-point bar.

- **Candidate cause:** in the recurrence S_t = a·S_{t−1} + write, a steady per-step bias b builds up coherently, to about b/(1−a). Zero-mean error only reaches a variance of about σ²/(1−a²). Squared-error and KL measures mix the two and are dominated by σ.
- **Rival account:** the misorderings come only through the closing channel (the 22 heads found in this investigation), so they are about ending, not a general property of the codec.

**4. The deciding observation.** It reads stored text only and runs no generation.

- **Setup:** for each arm on file, replay the same 8 texts of 7,500 tokens under the real .50 cuts (the harness of steps 410/417). The KV stays exact. The state is coded by the arm.
- **Per head h, over tokens after 1,024:**
  - b_h = mean of ⟨S̃_t − S_t, S_t⟩ / |S_t|² (signed drift);
  - σ²_h = the variance of the same quantity;
  - a_h = the head's mean gate value.
- **Two scores per arm:**
  - Φ = Σ_h b_h² / (1−a_h)² (signed drift);
  - Ψ = Σ_h σ²_h / (1−a_h²) (closeness control).
- **Pairs scored**, all with answer intervals off 0:
  1. every write against once in 9, maths;
  2. the same pair on counters, where the sign reverses (+1.76, +3.71);
  3. quad against nearest at 2 bit;
  4. HX1017 against W5S;
  5. HX1017 against DB7;
  6. stochastic against nearest rounding, Falcon;
  7. rolling code against every write (−17.4);
  8. GGA order against our order, Falcon.
- **What ends each line:**
  - Φ orders at least 6 of the 7 pairs other than pair 2, and gets at least 3 of the 4 that KL gets wrong (1, 3, 4, 8): build Φ as the price for each head and width in the queue, and as the codec selector.
  - If Φ's call on pair 1 only ever repeats across tasks, so it also says every write wins on counters and misorders pair 2, the rival account stands: Φ is a closing-channel score and is dropped.
  - Φ misorders 2 or more of KL's failures: the signed-drift account is refuted.
- **Cost and stakes:**
  - Cost: about 4–8 GPU-h on gs14, an estimate I have not checked; the E-0191 state records may cut it.
  - M = 3 points.
  - U for the codec choice: the start codes cost +3.88 [1.57, 6.44] on Falcon (r5239), and the misordering KL causes is 4.5–6.75 on Qwen. So U is above M.
  - U for the order of cuts is at most about 1.8 (upper end 4.7) at .50 and under 1.75 at .60, below or near M. A new order score alone cannot pay there.

**5. Beside it, whatever the outcome.**
- Run the same Φ/Ψ script on Falcon-H1R and Nemotron, for generality.
- Bring the page pool into every driver, so each arm's peak is measured.
- Write M = 3 and the ceilings above into the charter, so later score rounds start from them.

One choice is yours: since no order score can gain 3 points at .60 and at most about 2 at .50, do you accept judging the score by how it chooses codecs and widths, on Qwen and the other hybrids, rather than by the order of cuts?

Requirements:
- 2027-01-02 04:0x / 04:24 "KL 말고 다른 방향으로 가능한지…": Φ is a signed first-moment quantity of the state, not a divergence of outputs. Ψ is kept as the closeness control.
- 2026-12-27 17:48 "어떻게 점진적으로 낮추느냐가 이 연구의 기여": Φ prices each head and width for the queue if it passes.
- 2026-12-30 20:29 contributions 1 and 2: one score serves both the search and the state codec choice.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로": the Falcon pairs are in the test, and Nemotron runs beside it.
- 2026-12-28 21:44 / 2026-12-29 15:1x (no accuracy, no ending as the score): answers only judge. Pair 2 tests and rejects an ending-only account.
- 2027-01-02 02:10 "확장하는 형태로 하지마": same menu, caps and tasks; no V at 1 bit, no token positions, no shared memory.
- 2027-01-02 02:12 "진행이 잇지 않는 이상…": M/U shows the order-of-cuts line cannot pay, so it is not offered as progress.
- 2027-01-02 02:13 "너혼자 하니까": this is input for the joint decision with the other models, not a decision.
- 2026-12-27 02:4x "8비트 pw를 상한": every arm keeps an 8-bit + PW ceiling.
- 2027-01-02 07:37 (no 3 GB reads on the login node): the replay and statistics run as a job, not on the login node.
