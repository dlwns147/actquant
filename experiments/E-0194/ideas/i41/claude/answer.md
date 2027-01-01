**Which problem to work on now (Qwen3.5-4B, W4 fixed, with Falcon-H1R-7B as the second model family)**

**1. What the user wants and what they ruled out**
- **The goal (set 12-24, restated 12-26):** at a fixed memory, lower the state and the KV cache step by step as the output grows.
- **The contributions they want (12-30):** (1) a score and search of our own; (2) a quantization method for the state under dynamic mixed precision; (3) whatever else sets the goal apart. The method should hold for hybrids in general (12-31). The aim is a method measured to be better, not a claim to a contribution (12-29).
- **Ruled out:**
  - Hand heuristics, and ending-based scores.
  - Forgetting, unless its amount is derived and its gain holds on long-output tasks in general, with its costs weighed.
  - Accuracy inside the cost.
  - Grouped units.
  - Token-level units (set aside as the next stage).
  - Memory shared across texts (a later extension).
  - Rewording the claim as "the smallest memory with the same accuracy as W4 alone" (doubted 01-01 23:50).
  - Any more runs of GGA+PW state with a fixed KV split.
- **Last words (01-01):** "is there a gap in the score?", and run the root-cause-and-solution process on contributions 1 and 2.

**2. Kinds of approach, and what they can still say**
- **A price per unit plus a greedy queue** (GGA Eq. 8, our stored-path price, PM-KVQ's sensitivity with its integer program, decay-based prices). Run at 4K–16K, caps .50 and .60, 200 items × 2–4 draws, on Qwen and Falcon (Nemotron: KL only).
  - Our head price is retired: it lost to GGA's head cost by −3.75 [−6.6, −0.9] (step 383).
  - Our KV order was withdrawn: +1.25 [−1.4, 3.9] against PM-KVQ's plain layer order (step 396).
  - KL gains of 12–38 % did not become answers (steps 330, 398c).
- **A learned whole-plan predictor (AMQ-style):** it failed on KL at N4/N8 .50 (steps 294, 301). Answers were never tested.
- **When to cut:** cutting KV one unit at a time, only when needed, is shown on both families: +2.7 on Qwen counters (step 399), +4.3 on Falcon (step 398). This is the real part of the lead.
- **Fixed schedules and fixed grids** (PM-KVQ, 2611.38968): at .50 they lose by reach (how far a text can run before memory is full); at .60 they are level with the method.
- **Codec changes at equal bits:**
  - Writing the state once in 9 writes: +3.50 [1.77, 5.27] on counters, −3.0 [−6.0, 0.0] on the main tasks (texts end later).
  - Stochastic rounding: +1.6 on Falcon, open; killed on Qwen (KL only).
  - Rotation: helps on Nemotron, 2–6 × worse on Qwen and Tiny-R.
  - Error-feedback corrections: dropped (step 410).
  - Extra column-scale fits: KL .79 [.61, 1.04], 8 texts (step 412). It could have shown about 40 % less KL; it says nothing about answers.
- **Not run, and set aside:**
  - Token-level eviction or precision (BreadthKV, ARKV, Downshift): deferred by the user.
  - Low-rank state (SPARE, FastRebase): the closest basis change, rotation, reversed sign between models.
  - Memory shared across texts: tested offline only (below).

**Is there a gap in the score? The measured ceiling says almost none.** "Nothing lowered" against the method is the most any ordering could gain:
- At .60: −1.17 [−4.08, 1.75] on maths + puzzles, −0.48 [−2.64, 1.68] on KOR, under the bar of 3 (step 407, step 409). It is closed.
- At .50, counting answers that end inside each text's memory limit: +0.83 [−1.96, 3.67]. Counters: +1.02 [−0.23, 2.25]. Falcon: +0.67 [−0.46, 1.90]. Only KOR at .50 is open: +2.88 [−0.24, 6.01].
- The misses at .50 are texts longer than memory holds even with everything at 2 bit. No order within the present units and widths reaches them.

**3. The problem most worth solving now: the state code's own loss before anything is lowered (contribution 2)**
- **Size:**
  - Qwen counters: nothing coded minus the 8-bit state coded at every write +4.21 [1.77, 6.58]. The write rule alone carries +3.50; +0.70 is left after it.
  - Falcon: exact state minus coded state +3.13 [1.00, 5.66].
  - Main tasks: +0.42 [−2.67, 3.50].
- **Cause supported:** rounding the state again at every write.
- **Rival account:** the same rounding acts as extra forgetting. It erases counter values but shortens maths texts, which is why writing once in 9 traded the main tasks (maths −6.0) for counters.
- **Second rival:** one loud value channel per head holds .51–.55 of the rounding error, because the scale is set per column (step 410f).

**4. The observation that separates them**
- **(a) Given text, cheap (the size of step 410):**
  - **Texts and settings:** the 8 Qwen texts of 7,500 tokens plus 8 Falcon-H1R texts; nothing lowered, KV exact.
  - **Codecs:** the every-write codec and the once-in-9 codec.
  - **Per head, per 512-token window, split the accumulated error E = Ŝ − S into:**
    - the shrink along the state, β = ⟨E, S⟩ / ‖S‖²;
    - the loud-channel share of what is left;
    - the rest.
  - **Numbers that end each account:**
    - The forgetting account ends if β differs between the two codecs by less than 0.5 % of ‖S‖ per window on both models.
    - The loud-channel account ends if once-in-9 leaves that channel's share of the error unchanged (within ±.05) while still helping on counters.
- **(b) Answers, if forgetting survives (a):**
  - **Arm:** once-in-9 plus a per-head decay factor (1 + β̄_h). β̄_h is fixed from calibration texts only, so nothing is tuned by hand or on accuracy.
  - **Cells:** the cells of step 399d plus KOR, 4K and 8K, and counters.
  - **It is adopted** if counters stay at least +1.9 over every-write AND main tasks pooled lose no more than 1.5.
  - **It is retired** if the main tasks stay near −3.
- **M and U:** M = 1.9 lines right on counters and 1.5 points on the main tasks. U ≈ 4.2 (Qwen) and 3.1 (Falcon) on counters, and 3.5 on the main tasks. So the room for this work sits on counters, not on the main set.

**5. Can run beside it, whatever the outcome**
- Run the BF16 model with the current prompt form in vLLM on step 408's items and draws. It will show whether the largest loss on record, which is not yet assigned, comes from W4 or from the prompt form. That loss is 10–28 points in the share of texts that end inside the .50 memory limit (room76).
- Run two more draws of KOR at .50: the only cell where a score still has room.
- Finish the measured peak (r5321).

**Question for you:** with the present units, the score has at most about 1–3 points of measured room left. Memory shared across texts would remove most of the .50 memory limit (texts cut by memory fall from 28–43 % to 0 %, offline, pool413b), and token-level units could move it too. Do you want to lift the deferral on either?

Requirements:
- 2027-01-01 17:38 "점수 부분에서 gap 이 없나?": answered with the measured ceiling: closed at .60; at .50 small except KOR.
- 2027-01-01 18:59 "근본적인 원인 해결책에 대흔 프로세스": the cause, two rivals and a deciding test for contribution 2.
- 2027-01-01 23:50 "W4만 적용한 모델과 정답률이 같은 가장 작은 메모리 <- 뭔소리지?": not used as a claim.
- 2026-12-30 20:29 the three contributions: contribution 1 is shown to have no room at the present units; contribution 2 is chosen.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로": Falcon-H1R-7B is in every part of the test.
- 2026-12-29 15:2x "망각이 긴 출력 태스크에서 의미가 있으면" / "trade off도": the decay arm is judged on counters and on maths, puzzles and KOR together.
- 2026-12-28 07:54 "휴리스틱하지 않고": β is fixed from calibration texts, not tuned.
- 2026-12-18 20:5x "정답률 자체를 쓰면 벤치마크에 너무 종속적": no accuracy enters β.
- 2027-01-01 18:03 the task set includes KOR logic: it is in every cell.
- 2026-12-27 02:4x 8-bit ceiling on the state: kept.
- 2026-12-19 23:3x "하드웨어 친화적": both codecs use the same bytes; the added operations are reported.
- 2026-12-29 23:41 token units not now: set aside; asked only as a question.
- 2026-12-28 10:46 "나중에 확장할 일": the shared pool is put as a question, not run.
- 2027-01-01 00:58 "GGA+PW + KV 고정 배분 는 재지 마셈": not measured.
