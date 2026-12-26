# Research review 1226-0345 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-26 03:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1226-0345 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Continue steps 103 and 104, adding a matched-order joint test in which identical prefixes release state first or KV first under the same cap and converge to the same final widths. Predict the preferred order prospectively and measure how long its consequences last.
- why: The missing evidence is whether a common score chooses the right memory to narrow as generation grows. The two memories retain conversion errors differently, and repeated failures of fixed-text and noise-free explanations to transfer make another broad proxy ranking insufficient by itself.
- evidence: CHARTER.md §1.1; E-0193 plan.md step 2 and log.md r24, r27: corrected conversion recovers 11.6 of 14.9 points; E-0194 log.md r1105, r1107, r1118, r1149, r1153: retention reproduces the law gap, fixed-text thinking correlation .50, compensated allocation +5.5 [3.4, 7.6] enforced, deployed 56-head intervention -0.8 [-2.2, 0.6]; process/derivations/joint1/draft1.md D1-D7; price103.py default horizon 1024.
- test: On common deployment prefixes near the computed 99 MB boundary and smaller step 103 exchanges, compare corrected state-first and KV-first paths before and after identical final widths. Freeze G, I, S and history-free predictions, score paired choices over short and longer suffixes, then check natural and common-deadline correctness on a small paired continuation pilot. Measure conversion scratch before any peak-memory claim.; cost: Existing step 104 plus planned step 103; initial additional estimate 4-8 GPU-hours for paired forward replay and continuation pilot, revised after smoke timing.
- decide: If matched paths converge quickly and short- and long-horizon choices agree, use independent memory costs with a shared byte price and irreversible KV constraints. If history persists or choices reverse, derive lifetime and conversion costs. If KL predicts the exchange but answers reverse, prioritize signed outcome weighting after the critic gate.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Make the first test of the joint score predict which memory to narrow first when the budget fills.** Continue steps 103 and 104, but include a comparison in which both policies start with the same memories, finish with the same widths, and differ in the order in which they surrender precision.

This is the most useful next six hours because it tests the decision the user actually needs to make. It also provides a way to discover whether a sophisticated dynamic score is worth developing.

The strongest research hypothesis I see is that **the value of a byte depends on how long the error introduced by releasing it will remain consequential**. Recurrent-state errors can fade through subsequent updates. Errors introduced by converting stored KV entries can persist through all subsequent reads. A common score should price those different futures. The project's new derivation has reached this idea independently (`process/derivations/joint1/draft1.md`, D1–D7). The next opportunity is to test its distinguishing prediction.

#### What changed in six hours

The last review's two directions were both taken at 21:49. They produced useful evidence, including a decisive negative result.

| Question | Finding | Consequence |
|---|---|---|
| Does the systematic rounding effect replicate? | On 746 fresh items, the residual-free laws reproduce 20.9 points of the real plans' 22.1-point natural advantage. Under an enforced end, the laws reproduce 9.5 points on hard maths against 11.0 in deployment. | The systematic effect deserves a place in the model. |
| Which component carries it? | Replacing DB7's retention of old content recovers 24.4 points naturally and 10.8 under the deadline. Replacing its update contributes −1.9 and +1.8 respectively. The compensated comparison gives the same conclusion. | The earlier emphasis on weak updates alone was insufficient. |
| Can that explanation directly price widths? | The frozen two-sided mismatch score ranks H0r below D0c despite 76.3 versus 68.9 accuracy. It also predicts F16 last when F16 recovers 78% of the natural gap. | Reject this function. The proposed plan from it was correctly withheld. |
| Does the head-level explanation survive deployment? | Adding DB7's retention loss in the 56 protected heads to real HX1017 changes natural accuracy by +1.9 [−0.8, 4.4] and enforced accuracy by −0.8 [−2.2, 0.6]. | The large repair seen in residual-free laws cannot establish the deployed value of those heads. |
| Does an independently constructed allocation improve answers? | At 7 MB with compensation on both sides, A2u beats DB7v by 8.2 [5.5, 11.0] naturally and 5.5 [3.4, 7.6] under the deadline. On hard maths the latter advantage is 13.0 [7.0, 19.0]. | There is credible evidence that the allocation criterion matters beyond compensation and stopping. |

Sources are `experiments/E-0194/log.md`, step 94 at 21:50, r1105, r1107, r1095, r1123, r1111, r1133, r1144, r1153 and r1149.

The last finding is the strongest recent progress toward an allocation method. Its limits matter. A2u retains a constraint on the published gradient cost, uses one seed, and still trails the hand-built HC by 8.1 points naturally and 1.6 under the deadline on those items. It establishes a better choice within this codec and comparison. The full published methods and the unbiased-rounding rival remain untested under the required conditions.

The previous review also asked whether the apparent reasoning advantage survived a common deadline. It does on hard maths, but the interpretation has narrowed. In the blind reading of eleven difficult pairs, six contained enough information to answer under both plans, three only under the successful one, and none in the reverse direction (`E-0194/log.md`, 02:08). Forced correctness still includes the ability to deliver a solution. Step 101 is a useful pending check.

**The goal remains unmet.** The user has explicitly returned the work to dynamic joint allocation, most recently at 02:57 and 03:20. The criterion is better long-generation accuracy at equal measured peak memory against both the best feasible static plan and progressive KV with fixed state (`CHARTER.md`, §1.1).

#### What the preceding three days tell us

Three findings change the priority now.

**December 23–24 brought the first evidence that the available gain depends on the decision being made.** The systematic update corrections differed substantially by width map. DB7's correction largely removed its update bias, while HX1017's overshot it (`E-0192/log.md`, December 23 23:55, r2–r3). On the joint side, the 99 MB calculation and experiments then showed that progressive KV alone recovered most of the apparent static deficit. Static KV2 with 7 MB state scored 84.2, forward progressive KV scored 89.1, and unrestricted KV3 scored 89.9 (`RESEARCH.md`, E-0193 step 1).

That 0.8-point difference is a warning about the available gain from further optimizing KV order in this setting. It is also an uncertain estimate. The original conversion inflated stored values by approximately 15%. Correcting the gain recovered 11.6 [4.3, 19.1] of 14.9 points lost on 121 forked texts (`E-0193/log.md`, December 24 04:20, r27). The original layer-order advantage consequently cannot be credited to sensitivity without retesting the corrected conversion.

**December 24–25 showed that precision has a signed effect on the endpoint.** On the early portion of the 99 MB path, FP16 state gained 4.8 points of finished correct ZebraLogic answers before 9,728 tokens while losing 11.4 on MATH (`RESEARCH.md`, review 1224-0345). On 88 maths items across three seeds, the natural FP16-state deficit of 13.6 points disappeared under an enforced end (`E-0193/log.md`, r24). The subsequent state work explained how a plan that discards some old content can improve completion. It also found genuine differences on difficult problems.

**December 25–26 showed why the earlier proxies keep failing.** F1's residual-free law predicted better completion than HX1017, but deployment reversed the order (`RESEARCH.md`, step 66). Step 96 measured a finite perturbation directly on fixed texts and still obtained only .67 rank correlation for answer structure and .50 for the thinking measure. F16 had the largest loss increase, 113 nats, despite improving completion (`E-0194/log.md`, r1118). Step 98 now adds a second failure of transfer from the residual-free explanation to the deployed codec.

These results justify ending the search for another hand-selected group of heads. The 03:31 withdrawal of the additional state-only comparisons follows the user's direction and frees resources for a more consequential question.

#### Where progress has been slow

The principal bottleneck is **the distance between the intervention being tested and the allocation decision it is supposed to justify**.

The project has generated substantial experimental evidence and several genuinely different ideas. It has also repeatedly discovered that a convincing explanation of one contrast does not select the better plan in the next contrast. The 16 and 56 heads are an especially clear example. Their distinct roles replicate in residual-free puzzle experiments, yet the presumed value of the 56 does not reproduce in deployment.

This pattern can recur with the new score. Step 103's planned comparison of G, I, S and eventually V is a much better design than another state-only investigation. The distinction between interactions within a write and across writes is particularly valuable. The adjoint now agrees within 1% with single-write finite differences, and the CPU test passes across window partitions (`E-0194/log.md`, r1155, 03:36).

But three different questions remain.

1. Can the score predict the deployed perturbation over a fixed window?
2. Can it choose which currently feasible memory exchange causes less damage?
3. Does that choice improve answers under the actual remaining generation length?

A strong result on the first question can coexist with failure on the latter two. The previous three days give unusually direct reasons to expect this possibility.

There is also an important distinction between **having timestamps and pricing future consequences**. `code/price103.py` currently describes a default horizon of 1,024 tokens, with switches at 2,048, 4,096 and 6,144. This is a legitimate diagnostic of propagation. It establishes the dynamic interpretation in `plan.md` N2 only to the extent that the omitted future cannot reverse the choice. For example, a converted key whose important reads occur 2,000 tokens later can look cheap in that window. The same truncation may be adequate for many recurrent heads.

Step 104 will help estimate the state side of this uncertainty. At the latest available entry, r1159 had restarted after a saving error in r1158. There is no recorded carry-over verdict yet.

#### The decisive comparison

I would retain the existing step 103 panel and add a small, deliberately constructed subset before selecting the score.

#### 1. Make the competing policies meet again

Use the recorded 99 MB path as the first development case. Both policies begin with FP16 state and KV3 on identical prefixes. At the first memory boundary, approximately 9,728 cached tokens in the existing calculation, fork them.

| Policy | First release | Subsequent release |
|---|---|---|
| State first | Convert state to the compensated 7 MB plan, preserving KV3 | Lower KV with the corrected conversion |
| KV first | Lower sufficient KV to preserve FP16 state | Convert state to the same compensated 7 MB plan |

Choose the second switch so both paths have **the same final widths and codec** at the same token count. Match the cap throughout, allow the actual release sizes to differ, and compute the feasible switch points from the stored layout. Both arms should use the same KV conversion and block order.

Run this as a diagnostic on a small set of common prefixes first. `E-0193/plan.md`, step 2, already identifies 202 eligible records, including extra maths seeds. The old conversion check r11 failed on an indexing error and that branch was held. Reuse the records with the validated conversion path from step 104, checking the actual state precision and dither phase.

The 99 MB figure is currently an accounting target. `E-0193/plan.md` explicitly says that some old layouts require shared pools, streamed conversion or extra scratch. A quality experiment can proceed with computed bytes. A claim of fixed-memory superiority must wait for measured peaks including conversion and temporary storage.

#### 2. Predict the difference before reading it

For each pair, use the actual conversion errors and subsequent writes to compare the predicted cumulative damage of the two paths. Include G, I and S as already planned. Evaluate the simplest rival that discards history and uses only the current widths.

Measure the difference in separate intervals:

- Between the first and second switches.
- Immediately after both paths reach the same widths.
- Through the remaining available suffix, including a reading beyond 1,024 tokens.

The last two readings are particularly informative. Once the widths agree, a model depending only on current widths predicts no further difference on matched fixed input. A remaining difference measures the influence of the earlier allocation and conversion history. Record the state and KV read errors separately to locate it.

Use the existing three shorter switch positions for additional matched exchanges. For the score, retain the frozen rank threshold and report **how often it chooses the better policy in these paired exchanges**, with uncertainty clustered by text. A broad panel can achieve high correlation by separating obviously good and bad plans while choosing the wrong memory in the close comparisons that determine the policy.

#### 3. Make the result change the method

- **If the difference vanishes quickly after convergence and the short-window score chooses the same exchanges as the longer measurement**, simplify the optimizer. Use a time-dependent byte price with separate state and KV costs, subject to irreversible KV narrowing. There is little justification yet for a large history-dependent optimization.
- **If the difference survives or the preferred exchange reverses as the horizon grows**, prioritize a model of the remaining lifetime of each error and charge conversion explicitly. Derive the score for the measured persistence before choosing the optimizer.
- **If the score predicts fixed-text damage but the preferred choice reverses in free generation**, move the research effort to the outcome weight. The signed value-change approach from qtopics becomes the main candidate if its critic passes its independent gate. Further refinement of squared-error aggregation would have limited value in that case.

For the last check, use the same paired prefixes in free generation and report natural correctness, common-deadline correctness, and completion separately by task. The records have already been used for development. They can reject a proposed mechanism cheaply, but independent items and more seeds will be needed for a positive claim.

#### Comparison with the alternatives

**Continuing the current course unchanged** has real merit. Steps 103 and 104 use the deployed codec, explicitly separate competing explanations, and share the adjoint. The risk is spending another cycle establishing a good predictor of forward KL without discovering whether it selects a useful dynamic exchange. Adding the matched-order test preserves the implementation work and makes a negative result much more informative.

**The strongest unmeasured alternative is a simple policy that uses two independent allocation rules with one shared byte price.** The project's latest literature review reports small joint interactions in a published static grid (`E-0194/log.md`, prior k22, 02:48). Even if the static interaction is small, converting memories at different times could create an important dynamic interaction. The cheapest observation that would move me toward the simpler policy is whether the two histories above become indistinguishable after convergence and whether separate marginal costs predict the exchange correctly. If so, an elaborate joint interaction model has little evidence behind it.

The external baseline also deserves careful treatment. [PM-KVQ](https://arxiv.org/abs/2505.18610) combines progressive lowering with sensitivity-based block allocation. The project's original bulk conversion and fixed layer orders do not exhaust that alternative. The sister project's `E-0573/plan.md`, amendment 2, independently identifies outward distortion from re-rounding stored values and is testing corrected lowering. Use those findings when available. Its 32K generation, penalty, codec and state settings differ from the current project, as `joint1/draft1.md` records. Transferring its rule is sensible. Transferring its accuracy result would leave the central comparison unresolved.

**The signed value-weighted score is the strongest alternative outcome model.** It offers an explanation for beneficial forgetting that a nonnegative distortion measure cannot express. Its weakest assumption is the reliable estimation of value changes along generation. The sister project's critic gate is still pending. The cheapest useful observation here is whether its signed predictions distinguish helpful and harmful deployed interventions already on file, followed by unseen exchanges. I would prepare that evaluation alongside the joint panel without making progress depend on the critic.

#### Expected progress by the next review

The most valuable deliverable would be a measured answer to whether the order of surrendering precision has a lasting effect, together with the first prospective predictions of that order from a common score. Even a clean negative result would narrow the mathematical problem considerably.

The immediate cost should be modest relative to another benchmark sweep. Step 104 is already underway. The step 102 smoke took 288 seconds for two texts with a shorter 64-write window (`E-0194/log.md`, r1156). I would budget an initial 4–8 GPU-hours for paired forward replay and a small common-prefix continuation pilot, in addition to the planned adjoint work, then revise from measured throughput. The full cost of the new adjoint panel is uncertain. Run the forward comparison first if that panel is slow.

I found no demonstrated invalidity in the currently running step 104. Its interpretation must remain limited to the tested state conversion, fixed texts and horizons. In particular, a null late difference there would still leave KV history and earlier transient damage open.

## D2 (direction)
- next: Beside price103, run the closed-loop ladder at a budget that fills at 2K-4K tokens: E (no limit), St (best static for the last token), Lz-S (lazy, state narrowed first, then KV oldest-first), Lz-K (lazy, KV first); freeze room = E - best lazy and exchange = Lz-S - Lz-K before output, and make the exchange sign a gate of step 103 beside forward KL. Let step 104 finish.
- why: Three days went into about 2 points of room at 7 MB, found only at 01:27; the new dynamic joint goal is starting the same way, with a score engine before the room is known. Lazy narrowing is published (PM-KVQ) and its gradient allocation adds up to 0.84 %, so a score's contribution is only principled order minus trivial order, unmeasured. Step 103 passes on fixed-text KL, which steps 96 and 98 show does not order closed-loop outcomes.
- evidence: E-0194 log.md 01:27 (floor 5.75 MB, 1.25 MB allocated = 187 tokens of 3-bit KV); plan.md step 100 (exact 93.8 vs 91.6-92.1); r1118 step 96 Spearman .67 / .50; r1144, r1153 step 98 +1.9 [-0.8, 4.4], -0.8 [-2.2, 0.6]; r1149 step 99 +5.5 [3.4, 7.6]; draft1.md D5 (exact state free to 9.7K at 99 MB), V gate not run; plan.md 'Choosing the score' N1-N5; arXiv 2505.18610
- test: 634 development items, seed 1, enforced end: E, St, Lz-S, Lz-K at one budget; first rung if KV cannot be narrowed in generation: exact state to s then HC against HC from token 0, the closed-loop twin of step 104; cost: 6-10 GPU-h for four arms (about 1.5 each, from r1144 / r1149); 3 GPU-h for the state rung; engine work for the mid-text KV switch unknown
- decide: if best lazy is within 2 points of E with the interval including 0 then there is no room for a score at that budget: lower the budget or lengthen outputs before more score work, and if none appears the result is that lazy narrowing suffices; otherwise, if Lz-S and Lz-K differ by >= 3 with the interval off 0, each of G, I, S, V must predict that sign and two or three further orders before they are run, a score that passes KL and misses the sign is dropped, and the label-free value proxy is bought next

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1226-0345

#### Recommendation

**Before price103 is finished, measure in closed loop how much room a joint dynamic score has over a trivial "narrow only when full" policy, at a budget where memory fills early.** Use the same arms as the closed-loop target of step 103, beside forward KL. Let step 104 finish; it is valid and needed.

Why this, now:

1. **The last three days were spent at an operating point with almost no room, and this was found only at 01:27.**
   - At 7 MB only 1.25 MB is actually allocated, because all heads at 2 bits already cost 5.75 MB (`log.md` 01:27).
   - Under one enforced end, about 2 points separate the exact state from any good plan: 93.8 against 91.6 to 92.1 (`plan.md`, step 100).
   - About 100 steps of head attribution were run inside those 2 points plus a stopping effect.
   - The new goal (user 02:42 to 03:20: one score for KV and state, dynamic, fixed memory) is about to start the same way. A score engine (price103) is being built before anyone has measured what the score could win.

2. **In the dynamic setting most of the gain may come free from laziness, not from the score.**
   - On file: at 99 MB the exact state is free until about 9.7K tokens, and 3-bit KV fits to 12.5K beside 7 MB (`draft1.md`, D5).
   - 4-bit and 3-bit KV lose nothing measured (`log.md` 02:42).
   - Any policy that keeps everything exact until memory is full therefore beats every static plan. That gain is already published: PM-KVQ shrinks 16 → 8 → 4 → 2 only once the budget is used.
   - PM-KVQ's own gradient-based block allocation adds "up to 0.84 %" on top of the progressive shrinking ([PM-KVQ](https://arxiv.org/html/2505.18610v1), opened).
   - So the contribution of a score is only the difference between a principled order of narrowing and a trivial one. Nobody has measured that difference here.

3. **Step 103's pass rule cannot show N5 as written.**
   - Its target is forward KL on fixed texts, Spearman ≥ .7 (`plan.md`, "Choosing the score").
   - The project's own records say fixed-text loss does not order closed-loop outcomes:
     - step 96: Spearman .67 and .50, and the harmless loss of the 16 heads priced highest (r1118);
     - step 98: what the noise-free arms said about the 56 heads did not carry to the deployed codec (r1144, r1153);
     - 12-22: Q9 halved window KL and lost accuracy.
   - With "the simplest of G, I, S, V that passes" as the default, the published gradient G may pass on KL and be adopted while still wrong for answers.
   - V, the only candidate aimed at N5, waits on the sister project's value gate, which has not run (`draft1.md`).

#### The test

**The ladder.** Closed loop, enforced end, one seed, development items. Choose the budget M so that the exact state plus 3-bit KV fills at about 2K to 4K tokens. My estimate is about 40 to 55 MB; compute it from the byte ledger, not from my arithmetic.

| Arm | Policy |
|---|---|
| E | No limit: exact state, 3-bit KV |
| St | Best static plan sized for the last token |
| Lz-S | Lazy, state first: at fill, state → HX1017 + compensation; then KV oldest-first 3 → 2 as needed |
| Lz-K | Lazy, KV first: state kept exact as long as possible, KV narrowed first |

Freeze these readings before any output:

- **Dynamic gain** = best lazy − St. I expect it to be large; it is the known result.
- **Room for any score** = E − best lazy.
- **Exchange signal** = Lz-S − Lz-K. This is the KV ↔ state trade that N1 exists for.

**A cheaper first rung if the generator cannot narrow KV mid-text.**
- Run the state half only: exact state to token s, then HC, against HC from the first token, in generation under the enforced end.
- This is the closed-loop twin of step 104.
- It uses the map switch that steps 53 and 61 already ran in generation, so little new code is needed.
- I did not check that the switch still runs on the current driver.

**Cost.** About 1.5 GPU-h per arm on 634 items (from r1144, r1149), so 6 to 10 GPU-h for four arms, and 3 for the state half.

**What each outcome changes.**

- **Best lazy within 2 points of E, interval including 0:** there is no room for a score at that budget. Lower M or lengthen the outputs until there is room. If none appears down to the codec floor, the honest result is "lazy narrowing with any sane order suffices", and the mathematical model's job becomes explaining why.
- **Lz-S and Lz-K differ by 3 points or more, interval off 0:** the exchange is real. Each candidate (G, I, S, V) must then predict the sign of that difference, and of two or three further orders, before they are run. This becomes step 103's gate beside KL.
- **A score passes KL and gets the closed-loop sign wrong:** it is dropped whatever its Spearman.

#### Against continuing, and the strongest alternative

**Continuing as planned (price103 → panel on forward KL → rule).**
- The engine is sound: r1155 put the adjoint within 1 % of finite differences, and test102 passed.
- It should go on. The change is that the ladder is built beside it and read first, and that no score is chosen on KL alone.

**Strongest alternative nobody has measured: a label-free value V from the project's own forced-end machinery.**
- This is my hypothesis, not on file.
- Define V(prefix) as the chance that the exact model, forced to answer at that prefix, gives the answer it eventually gives on its own. It needs no gold answers, so it stays inside the charter (accuracy as verdict only).
- The enforced-end runs cost 0.4 to 0.9 GPU-h each.
- Cheapest observation: on about 32 held-out non-benchmark maths texts, force the answer at 8 prefixes each. If agreement rises steeply over few tokens, delta_t is concentrated and V is usable as the adjoint's weight. If it is flat or noisy, V is not worth buying here; wait for the sister project's gate.
- Buy it only after the ladder shows room.

**Owed but not urgent:** stochastic rounding in all heads. The record's substitute, DB7 + quad dither at 41.3 against 52.2, covers 2-bit heads only (`log.md` 21:4x entry, line 1821). It matters for a state-only claim, which the user has now set aside.

#### Progress

**Six hours (21:45 to 03:40).** About 55 runs, steps 92 to 104.

- **Step 92 (r1105, r1107):** HX1017's retention alone carries the lead: share 1.11 natural, +10.9 of 11.7 under the deadline. The update part carries nothing: −.09 and +1.9 [−1.4, 5.2]. The two parts are additive: interaction −1.1 [−4.9, 2.5].
- **Step 93 (r1095, r1123):** the law is confirmed on never-used items (ratio .95 natural). The clean part is hard maths: +9.5 [3.5, 15.5] against deployed +11.0.
- **Step 95 (r1111, r1133):** the same holds with the update compensated: .91 and .93.
- **Step 94:** the frozen two-sided function I proposed last time ordered K56 and F16 the wrong way round. It is refuted (`log.md` 22:39).
- **Step 96 (r1118):** fixed-text loss under a finite wipe is dropped as a score.
- **Step 98 (r1144, r1153):** the 56 "kept" heads are harmless to lose in the deployed codec. Only the forgetting of the 22 heads transfers (+15.9 of 21.8).
- **Step 99 (r1149):** the first independent-item win of the project's own accuracy-free map over the published cost at equal bytes and equal compensation. Enforced end +5.5 [3.4, 7.6]; hard maths +13.0 [7.0, 19.0]. HC stays 1.6 above.
- **01:27 to 03:26:** the user reset the goal five times in two hours: not length-centred; joint KV + state; from a mathematical model; dynamic; fit the goal, not beat the gradient.
- **Model and tooling:** `draft1.md` and its Codex corrections are a real start on the model. The adjoint is verified (r1155).

**Three days.**
- 12-22: local fidelity fails as an objective.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answers.
- 12-25: the cause is the mean law, then retention of old content, and the deadline separates stopping from solving.
- 12-26: a map built from measured loss of old content beats the gradient map on fresh items, and state-only work at 7 MB is found to have about 2 points of room.

**What the last direction established.**
- Established: which part of the law (retention), in both readings, as D2 asked. Also that D1's per-head function fails.
- Left open: which omission of the gradient is at fault, now folded into step 103.
- Never run: the L7 plan and stochastic rounding.
- Pending: step 100 at 6.0 MB, step 101, step 97m, step 104 (r1159).

**Root cause of the stall.** It is not speed or lack of ideas. The work measured mechanisms before measuring room.
- `gap.md` asks for a part to be replaced by its ideal version first, to see how much returns.
- That was done for the cause (step 91) but not for the opportunity.
- The first "how much could any allocation win" number came at step 100, after the user's complaint.
- A second sign of the same habit: results from noise-free arms were treated as facts about the deployed codec until step 98 undid them.
- The ladder is the same correction applied to the new goal on its first day.

#### Uncertainties

- I do not know whether the generator can narrow KV mid-text here; the log says only that price103's KV codec is exchangeable. If it cannot, the state half runs first and the KV half depends on the sister project.
- The budget at which memory fills at 2K to 4K is my arithmetic from D5, not the ledger.
- 2-bit KV here is KIVI g128 against KVarN in the sister project; `draft1.md` already lists this mismatch.
- Step 99 is one seed and includes a guard that uses the published damage.
- All mechanism results are noise-free laws on one seed.
- I read `log.md` from 22:39, `plan.md` from step 99, `draft1.md`, the goal card, `gap.md` and `last.md`. I opened no score tables and nothing in qtopics, and ran nothing.

Sources:
- [PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs](https://arxiv.org/html/2505.18610v1)


## The researcher's choice
{"review": "process/review/1226-0345", "time": "2026-12-26 03:48", "chosen": "both", "why": "D2: measure the room first, at a budget that fills early (7 MB work ran three days inside 2 points); D1: state first against KV first is the decision the score must make, with equal final widths. One construction serves both. The generator can already narrow KV mid-text (E-0193), D2's open point. Forward replay goes now; the accuracy ladder needs the user's word because the user's hold of 12-24 on dynamic / joint accuracy arms is not lifted in words.", "test": "step 105: M that fills at about 3K tokens and holds all-2-bit KV + 7 MB state at 8,192; replay: state first against KV first on fixed texts, KL between the switches, just after they meet, and to the end; ladder E / St / Lz-S / Lz-K after the user's yes"}
