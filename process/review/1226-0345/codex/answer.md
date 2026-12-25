## Recommendation

**Make the first test of the joint score predict which memory to narrow first when the budget fills.** Continue steps 103 and 104, but include a comparison in which both policies start with the same memories, finish with the same widths, and differ in the order in which they surrender precision.

This is the most useful next six hours because it tests the decision the user actually needs to make. It also provides a way to discover whether a sophisticated dynamic score is worth developing.

The strongest research hypothesis I see is that **the value of a byte depends on how long the error introduced by releasing it will remain consequential**. Recurrent-state errors can fade through subsequent updates. Errors introduced by converting stored KV entries can persist through all subsequent reads. A common score should price those different futures. The project's new derivation has reached this idea independently (`process/derivations/joint1/draft1.md`, D1–D7). The next opportunity is to test its distinguishing prediction.

## What changed in six hours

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

## What the preceding three days tell us

Three findings change the priority now.

**December 23–24 brought the first evidence that the available gain depends on the decision being made.** The systematic update corrections differed substantially by width map. DB7's correction largely removed its update bias, while HX1017's overshot it (`E-0192/log.md`, December 23 23:55, r2–r3). On the joint side, the 99 MB calculation and experiments then showed that progressive KV alone recovered most of the apparent static deficit. Static KV2 with 7 MB state scored 84.2, forward progressive KV scored 89.1, and unrestricted KV3 scored 89.9 (`RESEARCH.md`, E-0193 step 1).

That 0.8-point difference is a warning about the available gain from further optimizing KV order in this setting. It is also an uncertain estimate. The original conversion inflated stored values by approximately 15%. Correcting the gain recovered 11.6 [4.3, 19.1] of 14.9 points lost on 121 forked texts (`E-0193/log.md`, December 24 04:20, r27). The original layer-order advantage consequently cannot be credited to sensitivity without retesting the corrected conversion.

**December 24–25 showed that precision has a signed effect on the endpoint.** On the early portion of the 99 MB path, FP16 state gained 4.8 points of finished correct ZebraLogic answers before 9,728 tokens while losing 11.4 on MATH (`RESEARCH.md`, review 1224-0345). On 88 maths items across three seeds, the natural FP16-state deficit of 13.6 points disappeared under an enforced end (`E-0193/log.md`, r24). The subsequent state work explained how a plan that discards some old content can improve completion. It also found genuine differences on difficult problems.

**December 25–26 showed why the earlier proxies keep failing.** F1's residual-free law predicted better completion than HX1017, but deployment reversed the order (`RESEARCH.md`, step 66). Step 96 measured a finite perturbation directly on fixed texts and still obtained only .67 rank correlation for answer structure and .50 for the thinking measure. F16 had the largest loss increase, 113 nats, despite improving completion (`E-0194/log.md`, r1118). Step 98 now adds a second failure of transfer from the residual-free explanation to the deployed codec.

These results justify ending the search for another hand-selected group of heads. The 03:31 withdrawal of the additional state-only comparisons follows the user's direction and frees resources for a more consequential question.

## Where progress has been slow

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

## The decisive comparison

I would retain the existing step 103 panel and add a small, deliberately constructed subset before selecting the score.

### 1. Make the competing policies meet again

Use the recorded 99 MB path as the first development case. Both policies begin with FP16 state and KV3 on identical prefixes. At the first memory boundary, approximately 9,728 cached tokens in the existing calculation, fork them.

| Policy | First release | Subsequent release |
|---|---|---|
| State first | Convert state to the compensated 7 MB plan, preserving KV3 | Lower KV with the corrected conversion |
| KV first | Lower sufficient KV to preserve FP16 state | Convert state to the same compensated 7 MB plan |

Choose the second switch so both paths have **the same final widths and codec** at the same token count. Match the cap throughout, allow the actual release sizes to differ, and compute the feasible switch points from the stored layout. Both arms should use the same KV conversion and block order.

Run this as a diagnostic on a small set of common prefixes first. `E-0193/plan.md`, step 2, already identifies 202 eligible records, including extra maths seeds. The old conversion check r11 failed on an indexing error and that branch was held. Reuse the records with the validated conversion path from step 104, checking the actual state precision and dither phase.

The 99 MB figure is currently an accounting target. `E-0193/plan.md` explicitly says that some old layouts require shared pools, streamed conversion or extra scratch. A quality experiment can proceed with computed bytes. A claim of fixed-memory superiority must wait for measured peaks including conversion and temporary storage.

### 2. Predict the difference before reading it

For each pair, use the actual conversion errors and subsequent writes to compare the predicted cumulative damage of the two paths. Include G, I and S as already planned. Evaluate the simplest rival that discards history and uses only the current widths.

Measure the difference in separate intervals:

- Between the first and second switches.
- Immediately after both paths reach the same widths.
- Through the remaining available suffix, including a reading beyond 1,024 tokens.

The last two readings are particularly informative. Once the widths agree, a model depending only on current widths predicts no further difference on matched fixed input. A remaining difference measures the influence of the earlier allocation and conversion history. Record the state and KV read errors separately to locate it.

Use the existing three shorter switch positions for additional matched exchanges. For the score, retain the frozen rank threshold and report **how often it chooses the better policy in these paired exchanges**, with uncertainty clustered by text. A broad panel can achieve high correlation by separating obviously good and bad plans while choosing the wrong memory in the close comparisons that determine the policy.

### 3. Make the result change the method

- **If the difference vanishes quickly after convergence and the short-window score chooses the same exchanges as the longer measurement**, simplify the optimizer. Use a time-dependent byte price with separate state and KV costs, subject to irreversible KV narrowing. There is little justification yet for a large history-dependent optimization.
- **If the difference survives or the preferred exchange reverses as the horizon grows**, prioritize a model of the remaining lifetime of each error and charge conversion explicitly. Derive the score for the measured persistence before choosing the optimizer.
- **If the score predicts fixed-text damage but the preferred choice reverses in free generation**, move the research effort to the outcome weight. The signed value-change approach from qtopics becomes the main candidate if its critic passes its independent gate. Further refinement of squared-error aggregation would have limited value in that case.

For the last check, use the same paired prefixes in free generation and report natural correctness, common-deadline correctness, and completion separately by task. The records have already been used for development. They can reject a proposed mechanism cheaply, but independent items and more seeds will be needed for a positive claim.

## Comparison with the alternatives

**Continuing the current course unchanged** has real merit. Steps 103 and 104 use the deployed codec, explicitly separate competing explanations, and share the adjoint. The risk is spending another cycle establishing a good predictor of forward KL without discovering whether it selects a useful dynamic exchange. Adding the matched-order test preserves the implementation work and makes a negative result much more informative.

**The strongest unmeasured alternative is a simple policy that uses two independent allocation rules with one shared byte price.** The project's latest literature review reports small joint interactions in a published static grid (`E-0194/log.md`, prior k22, 02:48). Even if the static interaction is small, converting memories at different times could create an important dynamic interaction. The cheapest observation that would move me toward the simpler policy is whether the two histories above become indistinguishable after convergence and whether separate marginal costs predict the exchange correctly. If so, an elaborate joint interaction model has little evidence behind it.

The external baseline also deserves careful treatment. [PM-KVQ](https://arxiv.org/abs/2505.18610) combines progressive lowering with sensitivity-based block allocation. The project's original bulk conversion and fixed layer orders do not exhaust that alternative. The sister project's `E-0573/plan.md`, amendment 2, independently identifies outward distortion from re-rounding stored values and is testing corrected lowering. Use those findings when available. Its 32K generation, penalty, codec and state settings differ from the current project, as `joint1/draft1.md` records. Transferring its rule is sensible. Transferring its accuracy result would leave the central comparison unresolved.

**The signed value-weighted score is the strongest alternative outcome model.** It offers an explanation for beneficial forgetting that a nonnegative distortion measure cannot express. Its weakest assumption is the reliable estimation of value changes along generation. The sister project's critic gate is still pending. The cheapest useful observation here is whether its signed predictions distinguish helpful and harmful deployed interventions already on file, followed by unseen exchanges. I would prepare that evaluation alongside the joint panel without making progress depend on the critic.

## Expected progress by the next review

The most valuable deliverable would be a measured answer to whether the order of surrendering precision has a lasting effect, together with the first prospective predictions of that order from a common score. Even a clean negative result would narrow the mathematical problem considerably.

The immediate cost should be modest relative to another benchmark sweep. Step 104 is already underway. The step 102 smoke took 288 seconds for two texts with a shorter 64-write window (`E-0194/log.md`, r1156). I would budget an initial 4–8 GPU-hours for paired forward replay and a small common-prefix continuation pilot, in addition to the planned adjoint work, then revise from measured throughput. The full cost of the new adjoint panel is uncertain. Run the forward comparison first if that panel is slow.

I found no demonstrated invalidity in the currently running step 104. Its interpretation must remain limited to the tested state conversion, fixed texts and horizons. In particular, a null late difference there would still leave KV history and earlier transient damage open.

```review
direction: {next: "Continue steps 103 and 104, adding a matched-order joint test in which identical prefixes release state first or KV first under the same cap and converge to the same final widths. Predict the preferred order prospectively and measure how long its consequences last.", why: "The missing evidence is whether a common score chooses the right memory to narrow as generation grows. The two memories retain conversion errors differently, and repeated failures of fixed-text and noise-free explanations to transfer make another broad proxy ranking insufficient by itself.", evidence: "CHARTER.md §1.1; E-0193 plan.md step 2 and log.md r24, r27: corrected conversion recovers 11.6 of 14.9 points; E-0194 log.md r1105, r1107, r1118, r1149, r1153: retention reproduces the law gap, fixed-text thinking correlation .50, compensated allocation +5.5 [3.4, 7.6] enforced, deployed 56-head intervention -0.8 [-2.2, 0.6]; process/derivations/joint1/draft1.md D1-D7; price103.py default horizon 1024.", test: "On common deployment prefixes near the computed 99 MB boundary and smaller step 103 exchanges, compare corrected state-first and KV-first paths before and after identical final widths. Freeze G, I, S and history-free predictions, score paired choices over short and longer suffixes, then check natural and common-deadline correctness on a small paired continuation pilot. Measure conversion scratch before any peak-memory claim.", cost: "Existing step 104 plus planned step 103; initial additional estimate 4-8 GPU-hours for paired forward replay and continuation pilot, revised after smoke timing.", decide: "If matched paths converge quickly and short- and long-horizon choices agree, use independent memory costs with a shared byte price and irreversible KV constraints. If history persists or choices reverse, derive lifetime and conversion costs. If KL predicts the exchange but answers reverse, prioritize signed outcome weighting after the critic gate."}
blockers: []
```