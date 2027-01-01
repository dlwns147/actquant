**1. What the user wants**

The latest words (2 Jan 2027) set the frame:
- The work counts only if it advances contribution 1 (the score and search) or contribution 2 (state quantization while widths fall).
- The gain must come from a better method inside the present setting. That means KV widths 2/3/4, the state's ceiling of 8 bits plus the write queue, the caps at .50 and .60 of memory with nothing lowered, and maths, puzzles and KOR-Bench logic.
- The user now asks for a score outside the "closeness" family (KL, JSD, gradient), which they see as one family.

Ruled out or doubted:
- widening the setting (V below 2 bits, one memory pool shared by many texts);
- scores built on the accuracy number itself (28 Dec);
- ending or forgetting as the basis of a score (26 and 29 Dec);
- forced cut-offs at a place of our choosing (26 Dec);
- grouping units;
- decisions taken by one model alone.

**2. Kinds of approach and what their runs can say**

- **Closeness prices (the current method Og, GGA, PM-KVQ sensitivity).** Og beats a random head order by +3.81 (step 397). It is not shown better than PM-KVQ's plain layer order (+1.25 [-1.4, 3.9], step 396). On Falcon, our head score loses to GGA's order by −0.92 (step 398c). The measure of divergence on each plan's own text fails exactly where KL fails (step 423).
- **Search structure: order, delay, choice of units.** Cutting one unit at a time only when memory is needed is shown (+2.5 to +4.6 on both model families). Which units are cut and how deep adds nothing (−0.16, step 399). The order tests ended level (step 406). A per-text score is dead (step 416). Step 415 was too small: its upper end fell under 3 in only 12–23 % of shuffles, so it could have missed a text effect of up to 6.5 points.
- **Self-agreement of two draws (the only non-closeness score run so far).**
  - Step 425 met its bar (+7.1), but it measures whether both draws end, which the user rejects as a basis.
  - Step 426 parked (0.0 right, interval ±4–5). With 158 items × 2 draws it could have missed up to about 5 points. It also forced answers at a common deadline, which the user ruled out as a measure.
- **Never run as a score:**
  - stability or loop gain of each head under quantization (finite-size growth rate, small-gain condition; survey of 19 Dec);
  - a recall-margin score (associative memory);
  - a weight- and decay-only score needing no calibration.
- **A learned predictor of whole plans (AMQ style).** Its target would be accuracy, which is excluded, or closeness, which is the same family. Set aside for that reason.

**3. The problem worth solving now**

Every score only reorders the same widths. The floor of the menu sets how many tokens fit, so no order can change that reach. The room for any score, of any family, is therefore what is lost inside the memory wall:
- **.60:** nothing lowered minus the method is −1.17 [−4.08, 1.75] (step 407). The upper end is under the bar of 3, so this is closed.
- **Falcon counters:** +0.67, upper end 1.90, against a bar of 1.9 (step 400). Closed.
- **Qwen, .50, three tasks:** +1.06 [−1.44, 3.59] (ceil422.txt). Not resolved, because the upper end is above 3.

Most of what is lost at .50 is reach: 28–43 % of texts are longer than the memory holds (pool413b). The largest loss in content is elsewhere, in the starting codes: Qwen counters +7.07 (step 399), Falcon +4.72 with a state share of +3.13 (steps 400, 402). That is contribution 2.

The rival account is that "nothing lowered" is not a true ceiling, because compression can change lengths. On maths, the plan HX1017 with the RSR write rule beat the exact state by +10.2 (E-0190 r52). That gain comes through ending, which the user will not credit.

**4. The one deciding observation**

Measure the ceiling properly at .50 before any non-closeness score is built.

- **Arms:** "nothing lowered" (8-bit state with the queue, 4-bit KV, no cap) against Og.
- **Setup:**
  - 100 slots in both arms (step 426z found them unmatched, 60 against 100);
  - the same prompt files;
  - tokens checked equal up to Og's first cut;
  - maths and puzzles at 4K, 8K and 16K, plus KOR logic;
  - two new draws per item on top of the two on file, so four draws;
  - all three tasks weighted equally.
- **Score:** right answers among texts that end inside Og's own wall, by the ceil422.py rule frozen beforehand.
- **M = 3 points.** U is now 3.59.
- **If the upper end falls below 3, no score can earn a main-table point over these widths.** The search for a better score is then closed under the user's setting. The work moves to contribution 2 and to the score's cost.
- **If the point estimate is 3 or more, there is room.** The first non-closeness score to build is the loop-gain price per head and width. It is the one family that predicts the known failures of KL: it would say why once-in-9 writes lose answers at lower KL, and why the BDR rounding rule ran longer at lower read error.
- **Cost:** the GPU-hours of step 420 are not in the files read. The size is about one step-420 run for two arms.

**5. What can run beside it, whatever the outcome**

- Compute the loop-gain price offline from stored state histories (no GPU). Check whether it orders the three pairs that closeness got wrong: every write against once in 9, HX against BDR, quad rounding against nearest.
- Time the price computation for Og against a zero-calibration score. This is the "efficient" half of contribution 1.
- Split the starting-code loss on Qwen's main tasks, where step 408 is still open (+0.75 [−2.50, 4.00]).

Codex and Claude should see this recommendation before anything is built.

Question for you: if the ceiling closes, should contribution 1 be judged on equal accuracy at lower cost and across hybrid models, with the main effort moving to contribution 2?

Requirements:
- 2027-01-02 04:24 "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐": the non-closeness families are listed with what was run, and one test decides whether any of them has room. It goes to the other models before building.
- 2027-01-02 04:0x "아예 다른 방향은 잘 안되나?": answered. Only self-agreement was run, and it was parked. Loop gain is the candidate if room exists.
- 2027-01-02 02:10 "방법적인 개선으로 해야지 왜 확장하는 형태로": a shared memory pool and V below 2 bits are set aside, and the ceiling is measured inside the fixed setting.
- 2027-01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임": the test decides contribution 1's room directly and is not a side row.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": the recommendation goes to Codex and Claude first.
- 2026-12-30 20:29 (the three contributions): the recommendation is framed as contribution 1 versus contribution 2.
- 2026-12-31 02:27 (hybrid models in general): the Falcon ceiling is used beside Qwen's.
- 2027-01-01 18:03 (KOR in every main comparison): KOR is included in the test.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아": the accuracy-trained predictor is set aside, and accuracy serves only as the verdict.
- 2026-12-29 15:1x (ending and forgetting are not credited): the ceiling counts only texts inside the wall, and the rival that runs through length is named.
- 2026-12-26 22:3x (forced end has no criterion): step 426's forced deadline is not used as evidence.
- 2026-12-28 10:46 (shared pool is a later extension): the shared-pool result (pool413b) is not proposed.
