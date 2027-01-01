# Which problem this investigation should work on now

## 1. What the user wants
The final goal is fixed: at a fixed memory, lower KV and state step by step as the output grows (12-24, 12-26). The contribution is **how** that is decided: one score and one search over single state heads and single KV heads (12-27 17:48, 12-28 06:13). It also includes a state quantizer that works while widths fall (12-30), and it should hold for hybrid models in general (12-31).

Ruled out:
- token positions and grouping of units (12-27, 12-29)
- forced ends (12-26)
- heuristics, including the end-of-thinking criterion (12-28)
- accuracy used as the score (12-28 21:44)
- gains that come from widening the setting, such as V below 2 bits (01-02 02:10)

Only a step forward in the score or the state quantizer counts as progress (01-02 02:12). The latest doubt is whether scores are only gradient, KL or closeness, and whether there is "아예 다른 방향" (a completely different direction) (01-02 03:54 and 04:0x).

## 2. Kinds of approach and what ran
- **Output-closeness scores.** This covers the GGA Eq. 8 gradient, our first-order price, KL/JSD on given texts, late KL, D on the plan's own text, and a learned predictor of KL. These are one family, because the second order of KL is the squared gradient effect.
  - Our head price lost to GGA's cost: −3.75 [−6.6, −0.9] (step 383); on Falcon −0.92 (398c).
  - KL on given texts orders plans against the answers (387). D fails (423). The predictor loop found nothing 3 % better (294).
- **Error-size scores** (read error, accumulated |error|², error along the query). They misorder known codecs: E-0190 r6, and step 410e (1.36–1.47× the KL with less error).
- **Scores from free-running behaviour.** This is the only kind that is not closeness.
  - The exit-rate selector picked HX1017 at +14 over DB7 (E-0169), but on one model with static plans.
  - Agreement between two draws met its bar at +7.1 [4.8, 9.4] (425). Almost all of that is whether both draws end, i.e. reach. It also used verdict items, which is not allowed for a score (rule G-89).
- **Timing rule.** Lowering one unit at a time, only when needed, is shown on both model families: +2.7 on Qwen, +4.3 on Falcon (399, 398). It carries the whole lead: +5.5 [2.5, 8.6] over PM-KVQ @5 at equal measured peak (420).
- **Per-text adaptivity is dead:** 415 and 416.
- **Never run here:**
  - path-averaged or finite-error prices (SaturQ; survey 2026-12-19)
  - rank or capacity scores ([SPARE](https://arxiv.org/pdf/2611.07552), [rank-based state reduction](https://iclr.cc/virtual/2026/10022425))
  - task-aware rate–distortion

  A web check found no published bit-allocation score for recurrent state that is neither gradient nor KL ([STEPQuant](https://arxiv.org/pdf/2609.38169), [GGA+PW](https://arxiv.org/pdf/2610.39931)).

**Scope that is too small for the conclusion:**
- Step 375 (Falcon fork, +0.5) needs about 10 draws an item to see 3 points.
- Step 415 had little power: its upper end fell below 3 in only 12–23 % of shuffles.
- Step 423h has intervals of ±0.7–1.0 around effects of about 6–9.

**Largest effect any score could show at the present menu (ideal = nothing lowered):**
- At .60: −1.17 [−4.08, 1.75] (407). Closed, because the upper end is below 3.
- At .50, inside the wall: +0.83 [−1.96, 3.67] (407), and W4-alone minus the method +1.78 [−1.17, 4.72] (422).

So **U ≤ about 4.7 points and the point estimate is 1–2.** Beyond the wall, the lost reach (W4-alone minus method, +6.0 [2.8, 9.1]) is bytes per token. No score buys that back. Dropping the write queue would buy at most about 2.2 points (424).

## 3. The problem most worth solving now
A new score now has little room left. Every close result at .50 comes from reach, not content:
- Texts that ended by 10,000 tokens were level, and the gap formed after that (383).
- The misses are texts longer than memory holds (407).

Where content loss *is* measured, it sits in the **starting state codec**, before anything is lowered:
- Qwen counters: uncompressed minus nothing lowered +7.07 [4.44, 9.69].
- Writing the state once in 9 writes instead of every write: +3.50 [1.77, 5.27] in content (399b).
- Falcon: an exact state adds +3.13 [1.00, 5.66] (402).

That is contribution 2. But on maths and puzzles the same codec cost is not shown (+0.42 [−2.67, 3.50], step 408). And writing once in 9 lengthens maths texts, −3.0 [−6.0, 0.0] (399d). Nothing of ours at the same cadence repairs it (410, 412, 417, 418).

**Rival account:** both ceilings are still open at the top (3.7–4.7 and 3.5–4.0). A score that is not closeness could still find about 3 points inside the wall, and the codec might matter only on counting-type tasks.

## 4. The one observation that separates them
Use the three set tasks (maths, ZebraLogic, KOR logic), cap .50, lengths 4K, 8K and 16K, and the same items and draws in every arm. Use four times the draws of step 407 on its items, so the half-width of the intervals falls from about 2.9 to about 1.5. Run four arms on one engine:
- **(a)** the method Og
- **(b)** nothing lowered (8-bit state written every time, KV 4, above the cap)
- **(c)** as (b) with an exact FP32 state
- **(d)** as (b) with the state written once in 9 writes

Read both differences on texts that end inside the method's own wall, and at the target length:
- **Score ceiling = (b) − (a).** M = 3. If its upper end is below 3, every score over this menu is closed at .50 and .60, gradient and non-gradient alike. Contribution 1 then stands as the on-demand joint queue with the published head cost, told as such. If the lower end is above 0 and the point is ≥ 3, the behaviour score is built on non-benchmark prompts and tested against Og.
- **Codec ceiling = (c) − (b).** M = 3. Today's U is 4.0 from step 408 (another engine, so it is not exact). If it reaches M, the state quantizer gets the work, and (d) − (b) shows whether the published cadence takes it. If it stays below 3, contribution 2 has no room on these tasks.

**Cost:** about four times the GPU-h of step 407's cells. This is an estimate, because step 407 records no GPU-h. The work is main-task generation on the present engine, with (c) run on the card type step 402 used.

Kinds never run (rank or capacity, path-averaged, rate–distortion) do not need arms of their own. Reordering units cannot beat the ideal in (b), so (b) − (a) bounds them all.

## 5. What can be prepared beside it, whatever the outcome
- Move the two-draw agreement score (425) to non-benchmark prompts, as files only.
- Split, from saved texts, why writing once in 9 lengthens maths (399d).
- Keep the engine side line (peak parity, grouped cuts) running.

**Question for the user:** if both ceilings come out below 3 points, will you accept that this setting leaves no room for a better score or codec and that the contribution is the joint on-demand queue as measured, given that widening the setting is ruled out?

Requirements:
- 2026-12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여" (how they are lowered together is this study's contribution): the ceiling (b) − (a) measures the room that decision rule has.
- 2026-12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점" (our contribution is a criterion for deciding how to lower state and KV): tested against the ideal, not against our own variants.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아" (that method uses accuracy directly): the agreement score moves to non-benchmark prompts, and accuracy is the verdict only.
- 2026-12-30 20:29 the three contributions: arms (b) − (a) cover score + search, (c) and (d) cover the state quantizer.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는" (works across hybrid models in general): the codec finding rests on Qwen and Falcon (399, 402); the ceiling run is Qwen only and is said so.
- 2027-01-01 18:03 tasks set (maths + puzzles + KOR logic): all three in every arm.
- 2027-01-02 02:10 "확장하는 형태로 하려는 거지" (why are you trying to widen it?): no menu or cap change. The widening question goes to the user only if both ceilings fail.
- 2027-01-02 02:12 "진행이 잇지 않는 이상 진행이 없는 거나 마찬가지" (without progress there, there is effectively no progress): the observation decides which contribution can move at all.
- 2027-01-02 02:13 "너혼자 하니까" (because you do it alone): this is input, and the researcher and co-authors decide.
- 2027-01-02 04:0x "아예 다른 방향은 잘 안되나?" (does a completely different direction not work?): the non-closeness kinds are listed with what ran, and bounded by (b) − (a).
