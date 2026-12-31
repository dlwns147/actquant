# E-0194: what to do next

## 1. What the user wants and what the results show

**What the user wants, in their latest words.** Under a fixed memory limit, the KV cache and the recurrent state are lowered step by step as the output grows. The user expects three contributions (12-30): a score and search of our own, a quantization method for the state at changing widths, and the points that set this goal apart from other work. The method must hold for hybrid models in general (12-31). The aim is a better method, not a claim (12-29).

**What the user ruled out:**
- Heuristics, and scores built on "the text does not end."
- Crediting allocation with gains that come from forgetting or ending sooner.
- Grouping, token positions, and added forgetting.
- Measuring baselines beyond the settled ones.
- Accuracy used inside the score.
- A lead that comes only from rivals using memory badly (12-28 15:50).

**What the results establish:**
- **X leads by reach, not by content.** At N4 .50, inside each rival's own length limit, X is not shown better: −5.8 [−13.0, 1.5] against the GGA+PW 5-bit form and −2.5 against the 6-bit form. At N4 .60 it has no lead over the 5-bit form (−2.0 [−8.9, 4.9]). Texts that end are 95–100 % right in every arm.
- **The head score has no answer lever left.** Head choice is retired as an answer lever (step 330). The stored-path price is already as good as measured single-head prices (M2/SP .980). The KV price is right (rank ≥ .99), and state and KV damage add up.
- **On Falcon-H1R, the cause is in the starting state code.** The 8-bit starting codes carry .71 of the queue's KL. The cause is build-up of the one-sided error of nearest rounding: stochastic rounding (SR) leaves .031 of it (step 360). In the real queue, SR halves the KL (.534 [.482, .591]).

**What the fact sheet leaves out:**
- **Nemotron prefers nearest rounding at 4 and 3 bit:** SR/nearest is 2.24 at 4 bit and 1.23 at 3 bit. Its step-360 check was not readable (B/E8 .866).
- **Qwen3.5-4B, the main model, has no SR-versus-nearest grid under folding.**
- **Rotation flips sign by model:** it is better on Nemotron and 2.2× worse on Qwen.
- **Folding once in 9 writes (G) lost reach to X** on the main tasks (−6.2).
- **2-bit across the whole state breaks Tiny-R** (7.3 nats a token).

**Left unexplained:** why the better rounding flips with model and width, and whether any KL gain reaches answers.

## 2. The cause of what stands in the way

The live lever is the state code, which is contribution 2. Three accounts compete for why SR wins on Falcon-H1R and loses on Nemotron at 4 and 3 bit:

- **H1: bias against variance, per head.**
  - Treat the stored error as e_{k+1} = a·e_k + ρ_k. Here ρ_k is a fold's rounding error, φ is the lag-1 correlation of successive fold errors, and a is the head's error decay over one fold.
  - The accumulated energy is σ²/(1−a²) · (1+aφ)/(1−aφ). SR sets φ to about 0 but raises σ².
  - So SR wins exactly when σ_SR²/σ_N² < (1+aφ)/(1−aφ). Slow heads with correlated errors favour SR; fast or decorrelated heads favour nearest.
  - This predicts a sign for every (head, width) pair, with no constant to tune.
- **H2: scale feedback.** SR noise inflates the dynamic row scale, which coarsens the grid (2610.15139). This predicts that SR with an oracle scale beats nearest on Nemotron.
- **H3: harness noise on Nemotron.** This predicts that duplicate runs differ as much as the two roundings do.

H3 is unlikely, because 2.24 is far above repeat noise of about 5–7 %. My best-supported account is H1: Nemotron folds land near their grid (closed loop .00–.28 of open), which is the decorrelated case. The test below has to decide between H1 and H2.

## 3. The one test to run first

**Setup.**
- Models: Qwen3.5-4B, Nemotron-3-Nano-4B, Falcon-H1R-7B.
- Whole state at one width, for each of 8 / 6 / 4 / 3 / 2 bit. Fold once in 9 writes, KV exact.
- KL to the exact state on given texts. The rule's constants come from 8 texts (set 1); it is judged on 8 new texts (set 2).

**Arms:**
- **A:** nearest rounding.
- **B:** SR everywhere.
- **C:** the H1 rule per (head, width), using quantities measured from set 1:
  - a = median over folds of ‖propagated e‖ / ‖e‖, using exact transitions;
  - φ and σ_SR²/σ_N² from the same replay.
- **D:** SR with the oracle (exact-state) row scale. This is a diagnostic for H2.
- **E:** 2611.12127's decay-band SR mask, with as many SR heads as C uses (owed 45).
- **F:** A again in another batch composition, as the noise floor (owed 46).

**What kills it:**
- **The rule's direction:** C's predicted sign must match the measured B/A direction in at least 12 of the cells whose interval excludes 1. Otherwise H1 is dead.
- **The rule's gain:** C / min(A, B) must be ≤ .90 with its interval below 1 on Nemotron at 4 and 3 bit, and ≤ 1.02 everywhere else. It must also be C/E ≤ .90 on at least one model, or the published mask is enough.
- **H2:** if D/A ≤ .90 on Nemotron at 4 and 3 bit while B/A > 1, the cause is the scale. The fix is then the scale rule, and H1 has to be derived again with scale noise in it.
- **F's spread must be under half of any gap that is read.**

**After each outcome:**
- **Pass:** C goes into the codec, and the stored-path price replays the chosen rounding. Then run real gradual queues on all three models at .50. Then answers on Qwen main tasks at 4K and 8K .50, 400 rows, reading right %, ended %, and paired length of ended texts. The RNG is a counter-based hash, and its added operations and tok/s are reported (G-97).
- **H2:** derive the scale rule and run the same grid again.
- **Neither:** the rounding choice is closed as a lever. The work moves to the bytes of the lowest setting, which is the wall that stops 32–40 % of texts.

**M and U.** M is KL × .90.
- **Falcon-H1R:** U ≈ .03 of the state's KL (step 360, SR .031 above floor). This is below M, so the rule can only tie there.
- **Nemotron:** U ≤ .99, since fresh coding leaves .013 (step 360, Nemotron). It is provisional because that check was not readable.
- **Qwen:** unknown; arms A and B measure it.
- **Answers:** these can move only through reach. U is unknown and is measured by the paired ended-length step.
- **Qwen counters:** the state's whole returnable share is about 1 line (+0.60 state alone, plus about .2 of the cuts' 1.72). That is under the 1.5 bar, so counters are closed for this lever.

## 4. What not to do now

- **Head-order and price work.** Owed 25, 30 and 33 have lost their reason now that head choice is retired as an answer lever.
- **Falcon-H1R puzzle answers on one seed.** A 3-point difference needs about 22 seeds a side.
- **Re-tests of measures already failed or retired:** the bits/slots format, dither at 3 bit (−7.0), write-correction tables, and rotation for all heads.
- **Presenting uniform SR as ours.** It is published.

The decision "stochastic everywhere kept" (21:15) was wrong. It was judged on Falcon-H1R, where uniform SR is already at its ceiling, so a per-head choice could not show there. Nemotron contradicts it, against the user's demand for generality.

**Order of the owed items:**
- **Into this test:** owed 45, 46 and 48 (φ is 48's cross term).
- **Before the stored-path price is called ours:** owed 22.
- **Before any equal-memory claim:** owed 1, 2, 12 and 13.
- **Continues independently, as the user ordered at 20:35:** owed 43, 49 and 50 (rebuilding the rivals as published).

## 5. The question asked, and the right one

The question as asked is about HX1017. It is answered only as far as "which heads lose old content," and the work has since moved on. The right question now is when the state's stored rounding error builds up, per head and per width, across families of hybrid models.

**What the nearest published work lacks:**
- **2611.12127** uses an SR decay-band mask in bf16 only. It says the effect is "spread across heads" on Nemotron-3 and Qwen3.5-9B, and it gives no criterion.
- **2611.01864** uses SR against error accumulation, with no choice between SR and nearest.
- **2609.39185** finds deterministic dither beats SR, again with no criterion.

None of them covers 2–8 bit with folds, or cases where nearest wins. The strongest method on file, PM-KVQ on a GGA+PW state, is in our comparison.

**For the user:** E-0194's original question (why HX1017 is best) is answered only as "which heads lose old content," and the work has moved to the state code. May it be reported to you as answered, or should it stay open?

Requirements:
- 2026-12-31 02:27 "다른 하이브리드 아키텍쳐 작은 모델도…": met by three model families in the test, and the rule must hold on all of them.
- 2026-12-30 20:29 "…2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": met by a rounding chosen per (head, width) as widths fall.
- 2026-12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법…": met by kill bars against the best uniform rounding and the published mask.
- 2026-12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": met by not counting the reach lead, and by working on the code.
- 2026-12-26 02:44 "근본적이고 수학적인 모델링": met by the rule, which is derived from the error recursion with no tuned constant.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건…": met because no forgetting or ending enters the rule; length is read only as a verdict.
- 2026-12-28 05:15 "휴리스틱하지 않나?": met because the closing token is not a criterion.
- 2026-12-21 / G-97 "하드웨어 친화적이어야 됨": met by a counter-hash RNG, with its added operations and tok/s reported.
- 2026-12-27 02:4x "8비트 pw를 상한으로": met, since 8 bit is the top width in the grid.
- 2026-12-31 20:35 "2611.38968의 상태 코드… PM-KVQ의 층별 민감도와 정수계획…": met by letting owed 49 and 50 continue untouched.
- 2026-12-24 04:05 "니혼자 닫은거임": met by putting the closing of E-0194 to the user as a question.

Sources:
- [arXiv 2611.12127](https://arxiv.org/abs/2611.12127)
- [arXiv 2611.01864](https://arxiv.org/abs/2611.01864)
- [arXiv 2610.15139](https://arxiv.org/pdf/2610.15139)
- [arXiv 2609.39185](https://arxiv.org/pdf/2609.39185)
- [ReplaySSM 2610.13778](https://arxiv.org/pdf/2610.13778)
