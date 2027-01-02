**1. What the user wants**

The user's latest words set the aim. It is a better score and search for lowering KV and state together as the output grows (contribution 1), and a better way to quantize the state while its widths fall (contribution 2). It must hold for hybrid models in general (12-30, 12-31), and only progress on those two counts as progress (01-02 02:12). The user ruled out the following:
- scores built on accuracy or on "does not end" (12-26, 12-28 21:44);
- heuristics and groupings;
- token-level units (12-29);
- widening the setting, such as V below 2 bit or new caps (01-02 02:10);
- work the lead does alone (01-02 02:13).

On 01-02 the user doubted that KL, JSD and gradient are different approaches and asked for a score "아예 다른 방향" (in a different direction altogether), outside that closeness family (04:0x, 04:24).

**2. Kinds of approach and what the records can say**

- **Closeness prices** (GGA Eq. 8 gradient, measured KL, prices fitted from random joint cuts, refits, length weighting, per-text prices). Many were run on 16–80 texts against KL.
  - A fitted price beat the gradient only at 2–6 MB and lost at 8 MB and at the real end state (−23 %, step 236b). Steps 240b and 243 are dead.
  - A direct search over 38 queues found at best .972 [.914, 1.019] of X's KL (step 294).
  - No price differs by text (steps 415, 416).
- **Order ceilings on answers.** This is what actually bounds contribution 1.
  - A perfect item-by-item choice among four saved orders gains +0.75 [0.12, 1.50] points on finished content (step 427).
  - Inside the method's own wall at .50, W4 alone minus the method is +1.78 [−1.17, 4.72] over three tasks (step 422).
  - What 1.4 MB more memory buys in reach is about 2 points (step 424).
  - So any reorder of this menu can gain at most about 1.8 points of content (upper end 4.7). The ceiling is worked out from W4 alone, not estimated.
- **Label-free scores outside closeness.** Agreement between two draws met its bar (+7.1 [4.8, 9.4], step 425), but nearly all of it was whether both draws end. At a common deadline it gave 0.0 (step 426, parked). In effect it falls back onto ending, which the user rejected.
- **State codec under falling widths.**
  - In slow heads, every write loses .150 / .472 / .620 / .660 of a step's net change at 6 / 4 / 3 / 2 bit (step 431).
  - Published stochastic rounding halves that loss but raises read error 1.7–2.9×.
  - An ideal FP32 carry of the remainder leaves read error at .018–.051 of the plain code at 2–4 bit.
  - "Once in 9 writes" (PACE-like) loses answers, and this repeated: −6.75 [−12.0, −1.5] (r5424).
  - Limits: fixed widths, stored-state error only, no answers. In the method's real 8K plan, slow heads stay at 8 bit until about token 6,656.
- **Not run here.**
  - The observability-Gramian allocation ([2609.30950](https://arxiv.org/pdf/2609.30950)) and DAMP's decay-aware allocation ([2608.27513](https://arxiv.org/pdf/2608.27513)): decay-based, not output closeness. They are set aside because they are only another order, and the step 422 / 427 ceilings bound every order on this menu.
  - Finite-size or shadowing adjoints and rare-event scores from the survey: set aside. The first has no decision evidence, and the second needs a benchmark-defined failure (G-89).
  - A learned whole-plan predictor (user, 12-30): tried only with a KL target (step 294), so it stays inside the closeness family.

**3. The problem worth solving now**

The lead over PM-KVQ at equal measured peak is +5.53 [2.52, 8.62] (step 420), and it comes from reach: texts that end before the memory wall. At .50, 28–43 % of texts are still cut by the wall (pool413b). A score only reorders the bytes, and its measured room is small. What is left is how much each stored byte keeps.

- **Supported cause:** at low widths the state rounding suppresses the net update of slow heads ("net update suppressed", step 430). That loses what was written and keeps what should be forgotten, and stalls of this kind are published to lengthen reasoning ([2611.12127](https://arxiv.org/pdf/2611.12127), 2612.29580).
- **Rival account:** in the real falling plan, slow heads reach low widths so late that stalls cost few answers. The 1.78-point content ceiling fits this, and it would mean contribution 2 is bounded as tightly as contribution 1.

A score that follows from the supported cause would also answer the user's 01-02 question. The price of lowering head h to width b would be the share of its net update lost at that width. That comes from update size relative to grid step on calibration text, a fact about the state's dynamics, not about output closeness.

**4. The deciding observation**

Use the method's own run: Qwen3.5-4B, 8K and 16K, cap .50, 200 items × 2 draws, with maths, puzzles and KOR logic. Tokens up to the first state cut must be identical across arms.
- **Arm C (oracle):** at every state write of a head below 8 bit, keep the rounding remainder in FP32 and add it back before the next rounding. Its bytes are not charged.
- **Arm X:** the method unchanged.
- **Readouts:**
  - right answers and texts cut by the wall;
  - tokens to `</think>`;
  - the lost-update share per head (step 430's ω) along the real schedule.
- **Cheap first half (files only, minutes):** the same comparison on step 431's 24 texts under the real falling cuts. This removes that step's fixed-width limit.
- **Second architecture:** the same files-only readout on Nemotron-Nano-9B-v2, whose harness already exists, because the user asked for generality.
- **Cost:** two answer arms the size of one step-414 cell, on gs14 and Slurm.
- **M = 3 points**, the bar the records use.
- **U:** content of at most +1.78 [upper 4.72] (step 422) plus reach that nothing on file bounds. So U is unknown, and this oracle is its cheapest measurement.

What each outcome means:
- **C − X ≥ 3 points:** contribution 2 is open. Build a byte-feasible carry, for example a low-bit remainder held in the PW queue's bytes, then cost its tok/s against the plain codec (G-97). Test the lost-update score against the method's price at equal measured peak.
- **C − X < 3 points,** with ω showing the stalls are present but late: both score and codec are closed in this setting. Going on with reorders would be wasted.

**5. Beside it**

- Lost-update statistics per head and width for Falcon-H1 and Nemotron (files only).
- A packed-kernel cost estimate for a remainder carry.
- A blind proposal round on the non-closeness score with both other models reading the same ceilings (steps 422, 424, 427), as the user asked.
- None of these widens the setting.

**Question for the user:** if both ceilings come out under 3 points, will you accept a report that this setting leaves no room for a better method, instead of widening it?

Sources: [2609.30950](https://arxiv.org/pdf/2609.30950), [2608.27513](https://arxiv.org/pdf/2608.27513), [2611.12127](https://arxiv.org/pdf/2611.12127), [2610.39931](https://arxiv.org/pdf/2610.39931), [2611.38968](https://arxiv.org/pdf/2611.38968), [2609.39185](https://arxiv.org/pdf/2609.39185)

Requirements:
- 2026-12-30 "1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법" ("1. an effective, efficient score and search method for dynamic optimal KV + state mixed precision; 2. an effective quantization method for dynamic optimal state mixed precision"): the observation tests the codec fix (2) and derives score (1) from it.
- 2026-12-31 "하이브리드 모델들에 일반적으로 통용되는 방법" ("a method that holds for hybrid models in general"): the Nemotron files-only arm.
- 2027-01-02 02:10 "성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로" ("the room for a gain has to come from a methodological improvement, so why widen the setting?"): no new widths, caps or units; same menu and caps.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임" ("unless there is progress on the contributions I named, it is the same as no progress"): only contributions 1 and 2 are measured.
- 2027-01-02 04:24 "KL 말고 다른 방향으로 가능한지" ("whether another direction besides KL is possible"): the lost-update share is a state-dynamics score, not output closeness. The agreement score and the decay/Gramian scores are weighed in section 2.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아" ("you keep going off track because you do it alone"): the blind round with the other models comes before building.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score … 휴리스틱" ("building a score from failing to finish the output is itself heuristic"): the score is not built on ending; ending is read only as an outcome.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아" ("that is a method that uses accuracy directly"): accuracy is only the verdict.
- 2027-01-01 18:03 (KOR logic in every main comparison): included.
- 2026-12-27 02:4x (8 bit + PW is the state ceiling): arm C changes only widths below 8 bit.
